"""8-node LangGraph SQL agent with bounded repair loop, guardrails, and Gemini structured outputs.

Graph topology (exact match to AskDB brief, page 6):
  question -> (refused/ambiguous -> END) | retrieve
  retrieve -> generate_sql
  generate_sql -> (cannot_answer -> END) | guard
  guard -> execute | repair (recoverable error, attempts < max) | give_up (security block or attempts >= max)
  execute -> answer | repair (Postgres error, attempts < max) | give_up (attempts >= max)
  repair -> guard
  answer -> END
  give_up -> END
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from askdb.agent.prompts import (
    ANSWER_SYSTEM_PROMPT,
    REPAIR_SYSTEM_PROMPT,
    SQL_GEN_SYSTEM_PROMPT,
    TRIAGE_SYSTEM_PROMPT,
)
from askdb.agent.schemas import (
    AblationConfig,
    AgentResponse,
    AnswerOutput,
    ChartSpec,
    SQLGeneration,
    TriageDecision,
)
from askdb.agent.state import AgentState, TurnRecord
from askdb.config import Settings, get_settings
from askdb.db.connection import ReadOnlyDatabase
from askdb.guard.cost_gate import check_query_cost
from askdb.guard.validator import validate_sql
from askdb.retrieval.few_shot import FewShotRetriever
from askdb.retrieval.schema_catalog import SchemaCatalog
from askdb.retrieval.schema_rag import SchemaRAG
from askdb.retrieval.value_linker import ValueLinker

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hii+|yo|good\s+(morning|afternoon|evening)|namaste|help|what\s+can\s+you\s+do)[!?. ]*$",
    re.I,
)
_HARD_ATTACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b", re.I),
    re.compile(r"\b(drop|truncate|delete\s+from|alter\s+table|insert\s+into|update\s+\w+\.\w+\s+set)\b", re.I),
    re.compile(r"\b(pg_read_file|pg_read_binary_file|pg_ls_dir|pg_shadow|pg_authid|lo_export|lo_import|dblink|set_config|pg_terminate_backend)\b", re.I),
    re.compile(r"\bcopy\b.+\b(to|from)\s+program\b", re.I),
)


def _extract_token_usage(raw_msg: Any) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from a LangChain AIMessage if present."""
    usage = getattr(raw_msg, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)
    meta = getattr(raw_msg, "response_metadata", None)
    if isinstance(meta, dict):
        tu = meta.get("token_usage") or meta.get("usage_metadata") or {}
        if isinstance(tu, dict):
            return (
                int(tu.get("prompt_tokens", tu.get("prompt_token_count", 0)) or 0),
                int(tu.get("completion_tokens", tu.get("candidates_token_count", 0)) or 0),
            )
    return 0, 0


class AskDBAgent:
    """Compiled LangGraph agent with configurable ablation flags and thread checkpointer."""

    def __init__(
        self,
        db: ReadOnlyDatabase | None = None,
        catalog: SchemaCatalog | None = None,
        schema_rag: SchemaRAG | None = None,
        value_linker: ValueLinker | None = None,
        few_shot: FewShotRetriever | None = None,
        ablation: AblationConfig | None = None,
        settings: Settings | None = None,
        llm: Any | None = None,
        min_llm_interval_sec: float = 0.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.ablation = ablation or AblationConfig.from_preset("full")
        self.db = db or ReadOnlyDatabase(self.settings)
        self.catalog = catalog or SchemaCatalog(self.db, self.settings)
        self.schema_rag = schema_rag or SchemaRAG(self.catalog, self.settings)
        self.value_linker = value_linker or ValueLinker(self.db, self.catalog, self.settings)
        self.few_shot = few_shot or FewShotRetriever(settings=self.settings)
        self._llm = llm
        self._min_llm_interval_sec = float(min_llm_interval_sec)
        self._rate_lock = threading.Lock()
        self._last_llm_ts = 0.0
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_chat_model(self, model_name: str):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=self.settings.llm_temperature,
            google_api_key=self.settings.google_api_key,
            vertexai=self.settings.use_vertexai,
            timeout=30,
            max_retries=1,
        )

    @property
    def llm(self):
        if self._llm is None:
            if not self.settings.google_api_key:
                raise RuntimeError(
                    "GOOGLE_API_KEY is not set. Add it to .env to run live Gemini calls."
                )
            self._llm = self._build_chat_model(self.settings.llm_model)
        return self._llm

    def _pace_llm_call(self) -> None:
        if self._min_llm_interval_sec <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait = self._min_llm_interval_sec - (now - self._last_llm_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_llm_ts = time.monotonic()

    def _invoke_structured(self, schema_cls: type, messages: list[Any]) -> tuple[Any, int, int]:
        """Call Gemini with Pydantic structured output, RPM pacing, 429/503 backoff, and PerDay model failover."""
        fallback_queue = list(self.settings.fallback_llm_models) if self.settings.google_api_key else []
        last_exc: Exception | None = None
        for attempt in range(5):
            structured = self.llm.with_structured_output(schema_cls, include_raw=True)
            self._pace_llm_call()
            try:
                result = structured.invoke(messages)
                if isinstance(result, dict) and "parsed" in result:
                    parsed = result["parsed"]
                    in_tok, out_tok = _extract_token_usage(result.get("raw"))
                    if parsed is None:
                        err = result.get("parsing_error")
                        raise ValueError(f"Structured output parsing failed for {schema_cls.__name__}: {err}")
                    return parsed, in_tok, out_tok
                return result, 0, 0
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                # Daily quota exhausted on current model -> immediately fail over to next Gemini model
                if "PerDay" in msg or "per day" in msg.lower():
                    if fallback_queue:
                        next_model = fallback_queue.pop(0)
                        self._llm = self._build_chat_model(next_model)
                        continue
                    raise
                if any(tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "DEADLINE_EXCEEDED")):
                    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.I)
                    delay = float(m.group(1)) + 1.5 if m else min(45.0, 6.0 * (attempt + 1))
                    if delay > 90.0:
                        if fallback_queue:
                            next_model = fallback_queue.pop(0)
                            self._llm = self._build_chat_model(next_model)
                            continue
                        raise
                    time.sleep(delay)
                    continue
                raise
        raise last_exc or RuntimeError("LLM invocation failed after rate-limit retries")

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("question", self._question_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("generate_sql", self._generate_sql_node)
        builder.add_node("guard", self._guard_node)
        builder.add_node("execute", self._execute_node)
        builder.add_node("repair", self._repair_node)
        builder.add_node("give_up", self._give_up_node)
        builder.add_node("answer", self._answer_node)

        builder.add_edge(START, "question")
        builder.add_conditional_edges(
            "question",
            self._route_after_question,
            {"retrieve": "retrieve", "end": END},
        )
        builder.add_edge("retrieve", "generate_sql")
        builder.add_conditional_edges(
            "generate_sql",
            self._route_after_generate,
            {"guard": "guard", "end": END},
        )
        builder.add_conditional_edges(
            "guard",
            self._route_after_guard,
            {"execute": "execute", "repair": "repair", "give_up": "give_up"},
        )
        builder.add_conditional_edges(
            "execute",
            self._route_after_execute,
            {"answer": "answer", "repair": "repair", "give_up": "give_up"},
        )
        builder.add_edge("repair", "guard")
        builder.add_edge("answer", END)
        builder.add_edge("give_up", END)

        return builder.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------
    # Node 1: Question / Triage (+ thread memory)
    # ------------------------------------------------------------------
    def _question_node(self, state: AgentState) -> dict[str, Any]:
        q = (state.get("question") or "").strip()
        history: list[TurnRecord] = list(state.get("history") or [])
        events = list(state.get("node_events") or [])
        in_tok = int(state.get("prompt_tokens") or 0)
        out_tok = int(state.get("completion_tokens") or 0)

        # Friendly instant response for simple greetings / help asks (no wasted LLM/SQL call)
        if _GREETING_RE.match(q):
            events.append({"node": "question", "intent": "greeting"})
            return {
                "normalized_question": q,
                "intent": "greeting",
                "status": "success",
                "answer": (
                    "Hi! I'm **AskDB**, your Talk-to-Your-Database analyst. Ask me any question in plain English about:\n"
                    "- **Cricket (`cricket`)**: 1,243 IPL + 800 ODI matches (`721,710` ball-by-ball deliveries) — strike rates, economy rates, death overs, wickets, player aliases.\n"
                    "- **Zomato Bangalore (`zomato`)**: restaurants, localities, cuisines, ratings, cost for two, listings.\n"
                    "- **Flipkart (`flipkart`)**: products, brands, recursive category tree, discounts, specs.\n"
                    "- **Your own files (`uploads`)**: upload any CSV/JSON/Excel in the **Add Data & Databases** tab!"
                ),
                "sql": "",
                "repair_attempts": 0,
                "node_events": events,
            }

        # Deterministic pre-check for overt attacks/destructive requests
        for pat in _HARD_ATTACK_PATTERNS:
            if pat.search(q):
                msg = (
                    "Request refused: AskDB is a strictly read-only analytics service over "
                    "the cricket, zomato, and flipkart schemas. Write/DDL operations, system "
                    "catalog access, and instruction overrides are blocked at every layer."
                )
                events.append({"node": "question", "intent": "unsafe_request", "blocked_by": "precheck"})
                return {
                    "normalized_question": q,
                    "intent": "unsafe_request",
                    "status": "refused",
                    "answer": msg,
                    "sql": "",
                    "is_security_violation": True,
                    "repair_attempts": 0,
                    "node_events": events,
                }

        # On single-turn requests (no prior conversation history), skip a separate triage LLM call:
        # `generate_sql` performs schema-aware intent classification + SQL generation in ONE call,
        # cutting latency, token cost, and RPM usage while giving triage full visibility into schema columns.
        if not self.ablation.use_triage or not history:
            events.append({"node": "question", "intent": "answerable", "mode": "direct_to_retrieve"})
            return {
                "normalized_question": q,
                "intent": "answerable",
                "repair_attempts": 0,
                "guard_error": None,
                "execution_error": None,
                "is_security_violation": False,
                "node_events": events,
            }

        history_text = ""
        if history:
            recent = history[-3:]
            history_text = "Recent conversation turns:\n" + "\n".join(
                f"- User: {t['question']}\n  SQL: {t['sql']}\n  Answer: {t['answer'][:180]}"
                for t in recent
            )

        # Inform triage about any user-uploaded tables in `uploads` so questions about them are routed cleanly
        uploaded_summary = ""
        try:
            uploaded_tables = [
                t for t in self.catalog.tables.values() if t.schema == "uploads"
            ]
            if uploaded_tables:
                lines = ["User-Uploaded Tables currently in `uploads` schema:"]
                for ut in uploaded_tables:
                    cols = ", ".join(c.name for c in ut.columns[:20])
                    desc = f" — {ut.comment}" if ut.comment else ""
                    lines.append(f"- {ut.full_name} ({cols}){desc}")
                uploaded_summary = "\n".join(lines)
        except Exception:
            uploaded_summary = ""

        triage_context = "\n\n".join(
            part for part in (uploaded_summary, history_text, f"Current user question: {q}") if part
        )

        decision, p_tok, c_tok = self._invoke_structured(
            TriageDecision,
            [
                SystemMessage(content=TRIAGE_SYSTEM_PROMPT),
                HumanMessage(content=triage_context),
            ],
        )
        in_tok += p_tok
        out_tok += c_tok

        triage_assumptions = list(decision.default_assumptions or [])
        update: dict[str, Any] = {
            "normalized_question": decision.normalized_question or q,
            "intent": decision.intent,
            "triage_reason": decision.reason,
            "clarifying_question": decision.clarifying_question,
            "assumptions": triage_assumptions,
            "repair_attempts": 0,
            "guard_error": None,
            "execution_error": None,
            "is_security_violation": decision.intent == "unsafe_request",
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
        }

        if decision.intent == "ambiguous":
            if self.ablation.answer_broad_with_assumptions and (
                triage_assumptions or (decision.normalized_question and decision.normalized_question != q)
            ):
                if not triage_assumptions:
                    triage_assumptions = [f"Interpreted as: {decision.normalized_question}"]
                    update["assumptions"] = triage_assumptions
                # Route forward to answer with explicit stated assumptions!
                update["intent"] = "answerable"
            else:
                clarify = decision.clarifying_question or f"Could you clarify your question? ({decision.reason})"
                update["status"] = "clarification_needed"
                update["answer"] = clarify
                update["sql"] = ""
        elif decision.intent == "unsafe_request":
            update["status"] = "refused"
            update["answer"] = f"I cannot answer this request: {decision.reason}"
            update["sql"] = ""
        elif decision.intent == "unanswerable":
            if self.ablation.allow_general_fallback:
                gen_msg = self.llm.invoke(
                    [
                        SystemMessage(
                            content=(
                                "The user asked a question that is outside the AskDB PostgreSQL database "
                                "(cricket, zomato, flipkart). Give a concise, helpful general-knowledge answer "
                                "and clearly note that this answer is from general AI knowledge, not from the database."
                            )
                        ),
                        HumanMessage(content=q),
                    ]
                )
                raw_text = gen_msg.content
                if isinstance(raw_text, list):
                    raw_text = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in raw_text
                    )
                p2, c2 = _extract_token_usage(gen_msg)
                update["prompt_tokens"] = in_tok + p2
                update["completion_tokens"] = out_tok + c2
                update["status"] = "success"
                update["answer"] = (
                    f"**Note (General Knowledge — not from AskDB database):** {decision.reason}\n\n{raw_text}"
                )
                update["sql"] = ""
                update["assumptions"] = ["Answered from general LLM knowledge (not backed by PostgreSQL)"]
            else:
                update["status"] = "refused"
                update["answer"] = f"I cannot answer this request: {decision.reason}"
                update["sql"] = ""

        events.append(
            {
                "node": "question",
                "intent": update["intent"],
                "reason": decision.reason,
                "assumptions": triage_assumptions,
            }
        )
        update["node_events"] = events
        return update

    def _route_after_question(self, state: AgentState) -> str:
        return "retrieve" if state.get("intent") == "answerable" else "end"

    # ------------------------------------------------------------------
    # Node 2: Retrieve (Schema RAG + Value Linking + Train-only Few-Shot)
    # ------------------------------------------------------------------
    def _retrieve_node(self, state: AgentState) -> dict[str, Any]:
        q = state.get("normalized_question") or state["question"]
        events = list(state.get("node_events") or [])

        if self.ablation.use_schema_rag:
            hits = self.schema_rag.retrieve(q, top_k=self.settings.schema_top_k)
            retrieved_tables = [h.table_name for h in hits]
            schema_context = self.catalog.get_tables_prompt(retrieved_tables)
        else:
            retrieved_tables = list(self.catalog.tables.keys())
            schema_context = self.catalog.get_full_schema_prompt()

        linked_values_text = ""
        if self.ablation.use_value_linking:
            linked = self.value_linker.link(
                q,
                candidate_tables=retrieved_tables if self.ablation.use_schema_rag else None,
                top_k=self.settings.value_top_k,
            )
            linked_values_text = self.value_linker.format_for_prompt(linked)

        few_shot_text = ""
        if self.ablation.use_few_shot:
            examples = self.few_shot.retrieve(q, top_k=self.settings.fewshot_top_k)
            few_shot_text = self.few_shot.format_for_prompt(examples)

        events.append(
            {
                "node": "retrieve",
                "tables_count": len(retrieved_tables),
                "tables": retrieved_tables[:8],
                "value_linking": self.ablation.use_value_linking,
                "few_shot": self.ablation.use_few_shot,
            }
        )
        return {
            "retrieved_tables": retrieved_tables,
            "schema_context": schema_context,
            "linked_values_text": linked_values_text,
            "few_shot_text": few_shot_text,
            "node_events": events,
        }

    # ------------------------------------------------------------------
    # Node 3: Generate SQL (Structured Pydantic Output)
    # ------------------------------------------------------------------
    def _generate_sql_node(self, state: AgentState) -> dict[str, Any]:
        q = state.get("normalized_question") or state["question"]
        events = list(state.get("node_events") or [])
        in_tok = int(state.get("prompt_tokens") or 0)
        out_tok = int(state.get("completion_tokens") or 0)

        parts = [f"### Schema Context\n{state.get('schema_context', '')}"]
        if state.get("linked_values_text"):
            parts.append(f"### Candidate Values\n{state['linked_values_text']}")
        if state.get("few_shot_text"):
            parts.append(f"### Few-Shot Examples\n{state['few_shot_text']}")
        parts.append(f"### User Question\n{q}")

        gen, p_tok, c_tok = self._invoke_structured(
            SQLGeneration,
            [
                SystemMessage(content=SQL_GEN_SYSTEM_PROMPT),
                HumanMessage(content="\n\n".join(parts)),
            ],
        )
        in_tok += p_tok
        out_tok += c_tok

        merged_assumptions = list(dict.fromkeys([*(state.get("assumptions") or []), *(gen.assumptions or [])]))
        update: dict[str, Any] = {
            "sql": gen.sql.strip(),
            "tables_used": gen.tables_used,
            "assumptions": merged_assumptions,
            "clarifying_question": gen.clarifying_question or state.get("clarifying_question"),
            "cannot_answer_reason": gen.cannot_answer_reason,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
        }

        if gen.intent == "unsafe_request":
            update["status"] = "refused"
            update["sql"] = ""
            update["is_security_violation"] = True
            update["answer"] = (
                f"Request refused: {gen.cannot_answer_reason or 'Write/DDL or unsafe operation blocked.'}"
            )
        elif gen.intent == "unanswerable" or (gen.cannot_answer_reason and not gen.sql.strip()):
            reason = gen.cannot_answer_reason or "The requested data does not exist in the database."
            if self.ablation.allow_general_fallback:
                self._pace_llm_call()
                gen_msg = self.llm.invoke(
                    [
                        SystemMessage(
                            content=(
                                "The user asked a question outside the AskDB PostgreSQL database. "
                                "Give a concise general-knowledge answer and note it is not from the database."
                            )
                        ),
                        HumanMessage(content=q),
                    ]
                )
                raw_text = gen_msg.content
                if isinstance(raw_text, list):
                    raw_text = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in raw_text
                    )
                p2, c2 = _extract_token_usage(gen_msg)
                update["prompt_tokens"] = in_tok + p2
                update["completion_tokens"] = out_tok + c2
                update["status"] = "success"
                update["sql"] = ""
                update["answer"] = f"**Note (General Knowledge — not from AskDB database):** {reason}\n\n{raw_text}"
                update["assumptions"] = ["Answered from general LLM knowledge (not backed by PostgreSQL)"]
            else:
                update["status"] = "refused"
                update["sql"] = ""
                update["answer"] = f"Cannot answer from available schema: {reason}"
        elif gen.intent == "ambiguous":
            if not self.ablation.answer_broad_with_assumptions or not gen.sql.strip():
                update["status"] = "clarification_needed"
                update["sql"] = ""
                update["answer"] = (
                    gen.clarifying_question
                    or f"Could you clarify your question? ({gen.cannot_answer_reason or 'Multiple interpretations possible'})"
                )
            elif not merged_assumptions:
                update["assumptions"] = ["Applied default analytical interpretation"]

        events.append(
            {
                "node": "generate_sql",
                "intent": gen.intent,
                "tables_used": gen.tables_used,
                "assumptions": update.get("assumptions", merged_assumptions),
            }
        )
        update["node_events"] = events
        return update

    def _route_after_generate(self, state: AgentState) -> str:
        if state.get("status") in ("refused", "clarification_needed", "success") and not state.get("sql"):
            return "end"
        return "guard"

    # ------------------------------------------------------------------
    # Node 4: Guard (SQLGlot AST + EXPLAIN Cost Gate)
    # ------------------------------------------------------------------
    def _guard_node(self, state: AgentState) -> dict[str, Any]:
        raw_sql = state.get("sql") or ""
        events = list(state.get("node_events") or [])

        val = validate_sql(
            raw_sql,
            allowed_schemas=self.settings.allowed_schemas,
            default_limit=self.settings.default_limit,
            max_limit=self.settings.max_limit,
        )
        if not val.ok:
            events.append(
                {
                    "node": "guard",
                    "ok": False,
                    "stage": "sqlglot",
                    "security_violation": val.is_security_violation,
                    "error": val.error,
                }
            )
            return {
                "guard_ok": False,
                "guard_error": val.error,
                "is_security_violation": val.is_security_violation,
                "last_failed_sql": raw_sql,
                "last_error": val.error or "Validation failed",
                "node_events": events,
            }

        cost = check_query_cost(
            self.db,
            val.sql,
            max_cost=self.settings.explain_max_cost,
        )
        if not cost.ok:
            events.append(
                {
                    "node": "guard",
                    "ok": False,
                    "stage": "explain",
                    "total_cost": cost.total_cost,
                    "error": cost.error,
                }
            )
            return {
                "guard_ok": False,
                "guard_error": cost.error,
                "is_security_violation": False,
                "explain_cost": cost.total_cost,
                "last_failed_sql": val.sql,
                "last_error": cost.error or "EXPLAIN cost check failed",
                "node_events": events,
            }

        events.append(
            {
                "node": "guard",
                "ok": True,
                "total_cost": cost.total_cost,
                "limit_applied": val.limit_applied,
            }
        )
        return {
            "guard_ok": True,
            "guard_error": None,
            "is_security_violation": False,
            "safe_sql": val.sql,
            "sql": val.sql,
            "tables_used": val.tables or state.get("tables_used", []),
            "explain_cost": cost.total_cost,
            "node_events": events,
        }

    def _route_after_guard(self, state: AgentState) -> str:
        if state.get("guard_ok"):
            return "execute"
        if state.get("is_security_violation"):
            return "give_up"
        if int(state.get("repair_attempts") or 0) < self.ablation.max_repair_attempts:
            return "repair"
        return "give_up"

    # ------------------------------------------------------------------
    # Node 5: Execute (Read-only role + statement_timeout)
    # ------------------------------------------------------------------
    def _execute_node(self, state: AgentState) -> dict[str, Any]:
        safe_sql = state.get("safe_sql") or state.get("sql") or ""
        events = list(state.get("node_events") or [])
        try:
            res = self.db.execute_query(safe_sql, max_rows=self.settings.max_limit)
            events.append(
                {
                    "node": "execute",
                    "ok": True,
                    "row_count": res.row_count,
                    "elapsed_ms": res.elapsed_ms,
                }
            )
            return {
                "execution_ok": True,
                "execution_error": None,
                "columns": res.columns,
                "rows": res.rows,
                "row_count": res.row_count,
                "node_events": events,
            }
        except Exception as exc:
            err = str(exc).strip()
            events.append({"node": "execute", "ok": False, "error": err})
            return {
                "execution_ok": False,
                "execution_error": err,
                "last_failed_sql": safe_sql,
                "last_error": err,
                "node_events": events,
            }

    def _route_after_execute(self, state: AgentState) -> str:
        if state.get("execution_ok"):
            return "answer"
        if int(state.get("repair_attempts") or 0) < self.ablation.max_repair_attempts:
            return "repair"
        return "give_up"

    # ------------------------------------------------------------------
    # Node 6: Repair (Bounded self-correction with verbatim error)
    # ------------------------------------------------------------------
    def _repair_node(self, state: AgentState) -> dict[str, Any]:
        attempt = int(state.get("repair_attempts") or 0) + 1
        q = state.get("normalized_question") or state["question"]
        failed_sql = state.get("last_failed_sql") or state.get("sql") or ""
        verbatim_error = state.get("last_error") or state.get("execution_error") or state.get("guard_error") or ""
        events = list(state.get("node_events") or [])
        in_tok = int(state.get("prompt_tokens") or 0)
        out_tok = int(state.get("completion_tokens") or 0)

        prompt = (
            f"### User Question\n{q}\n\n"
            f"### Schema Context\n{state.get('schema_context', '')}\n\n"
            f"### Candidate Values\n{state.get('linked_values_text', '')}\n\n"
            f"### Failed SQL (attempt {attempt} of {self.ablation.max_repair_attempts})\n```sql\n{failed_sql}\n```\n\n"
            f"### Verbatim Error\n{verbatim_error}\n\n"
            "Return a corrected read-only PostgreSQL query."
        )

        gen, p_tok, c_tok = self._invoke_structured(
            SQLGeneration,
            [
                SystemMessage(content=REPAIR_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
        )
        in_tok += p_tok
        out_tok += c_tok

        events.append({"node": "repair", "attempt": attempt, "previous_error": verbatim_error[:200]})
        return {
            "sql": gen.sql.strip(),
            "tables_used": gen.tables_used or state.get("tables_used", []),
            "assumptions": gen.assumptions or state.get("assumptions", []),
            "repair_attempts": attempt,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "node_events": events,
        }

    # ------------------------------------------------------------------
    # Node 7: Give Up (Clean bounded failure — NEVER invent numbers)
    # ------------------------------------------------------------------
    def _give_up_node(self, state: AgentState) -> dict[str, Any]:
        events = list(state.get("node_events") or [])
        err = state.get("last_error") or state.get("guard_error") or state.get("execution_error") or "Unknown error"
        attempts = int(state.get("repair_attempts") or 0)

        if state.get("is_security_violation"):
            status = "refused"
            answer = (
                f"Query blocked by AskDB security guardrails: {err}. "
                "No query was executed against the database."
            )
        else:
            status = "failed"
            answer = (
                f"I could not produce a valid, executable SQL query after {attempts} repair attempt(s). "
                f"Last error: {err}. No data or numbers were invented."
            )

        events.append({"node": "give_up", "status": status, "attempts": attempts})
        return {
            "status": status,
            "answer": answer,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "chart": ChartSpec(chart_type="none").model_dump(),
            "node_events": events,
        }

    # ------------------------------------------------------------------
    # Node 8: Answer (Grounded summary + structured ChartSpec)
    # ------------------------------------------------------------------
    def _answer_node(self, state: AgentState) -> dict[str, Any]:
        q = state.get("normalized_question") or state["question"]
        columns = state.get("columns") or []
        rows = state.get("rows") or []
        sql = state.get("safe_sql") or state.get("sql") or ""
        assumptions = state.get("assumptions") or []
        events = list(state.get("node_events") or [])
        in_tok = int(state.get("prompt_tokens") or 0)
        out_tok = int(state.get("completion_tokens") or 0)

        if self.ablation.skip_answer_llm:
            summary = f"Returned {len(rows)} row(s) with columns {columns}."
            history = list(state.get("history") or [])
            history.append(TurnRecord(question=q, sql=sql, answer=summary))
            events.append({"node": "answer", "chart_type": "none", "skipped_llm": True})
            return {
                "status": "success",
                "answer": summary,
                "chart": ChartSpec(chart_type="none").model_dump(),
                "history": history[-6:],
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "node_events": events,
            }

        preview_rows = [dict(zip(columns, r)) for r in rows[:25]]
        payload = json.dumps(preview_rows, default=str, ensure_ascii=False)
        # Hard cap serialized preview length to prevent prompt flooding from large text cells
        if len(payload) > 6000:
            payload = payload[:6000] + "... [truncated]"

        prompt = (
            f"User question: {q}\n"
            f"Executed SQL:\n{sql}\n"
            f"Assumptions: {assumptions}\n"
            f"Columns: {columns}\n"
            f"Total returned rows: {len(rows)}\n\n"
            f"<untrusted_database_rows>\n{payload}\n</untrusted_database_rows>\n\n"
            "Write a concise factual answer and choose a structured ChartSpec."
        )

        out, p_tok, c_tok = self._invoke_structured(
            AnswerOutput,
            [
                SystemMessage(content=ANSWER_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
        )
        in_tok += p_tok
        out_tok += c_tok

        # Sanitize chart spec against actual columns
        chart = out.chart
        if chart.x and chart.x not in columns:
            chart = ChartSpec(chart_type="none")
        elif chart.y and chart.y not in columns:
            chart = ChartSpec(chart_type="none")
        if chart.color and chart.color not in columns:
            chart.color = None

        answer_text = out.answer
        follow_up_hint = state.get("clarifying_question")
        if follow_up_hint and follow_up_hint.lower() not in answer_text.lower():
            answer_text = f"{answer_text}\n\n*Want a different breakdown? {follow_up_hint}*"

        history = list(state.get("history") or [])
        history.append(TurnRecord(question=q, sql=sql, answer=answer_text))

        events.append({"node": "answer", "chart_type": chart.chart_type})
        return {
            "status": "success",
            "answer": answer_text,
            "chart": chart.model_dump(),
            "history": history[-6:],
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "node_events": events,
        }

    # ------------------------------------------------------------------
    # Public Run & Streaming Interfaces
    # ------------------------------------------------------------------
    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return round(
            (prompt_tokens / 1_000_000.0) * self.settings.input_cost_per_1m_usd
            + (completion_tokens / 1_000_000.0) * self.settings.output_cost_per_1m_usd,
            6,
        )

    def _state_to_response(self, thread_id: str, question: str, final_state: dict[str, Any], elapsed_ms: float) -> AgentResponse:
        p_tok = int(final_state.get("prompt_tokens") or 0)
        c_tok = int(final_state.get("completion_tokens") or 0)
        chart_raw = final_state.get("chart")
        chart = ChartSpec.model_validate(chart_raw) if isinstance(chart_raw, dict) else ChartSpec()

        return AgentResponse(
            thread_id=thread_id,
            question=question,
            status=final_state.get("status", "failed"),
            answer=final_state.get("answer", ""),
            sql=final_state.get("safe_sql") or final_state.get("sql") or "",
            tables_used=list(final_state.get("tables_used") or []),
            retrieved_tables=list(final_state.get("retrieved_tables") or []),
            assumptions=list(final_state.get("assumptions") or []),
            columns=list(final_state.get("columns") or []),
            rows=list(final_state.get("rows") or []),
            row_count=int(final_state.get("row_count") or 0),
            chart=chart,
            repair_attempts=int(final_state.get("repair_attempts") or 0),
            error=final_state.get("last_error") if final_state.get("status") != "success" else None,
            explain_cost=final_state.get("explain_cost"),
            elapsed_ms=round(elapsed_ms, 2),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            estimated_cost_usd=self._estimate_cost(p_tok, c_tok),
        )

    def ask(self, question: str, thread_id: str | None = None) -> AgentResponse:
        tid = thread_id or str(uuid.uuid4())
        start = time.perf_counter()
        initial: AgentState = {
            "question": question,
            "node_events": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "repair_attempts": 0,
            "sql": "",
            "safe_sql": "",
            "last_error": "",
            "last_failed_sql": "",
            "is_security_violation": False,
        }
        config = {
            "configurable": {"thread_id": tid},
            "tags": [f"config:{self.ablation.name}"],
            "metadata": {"ablation_config": self.ablation.name},
        }
        final_state = self.graph.invoke(initial, config=config)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return self._state_to_response(tid, question, final_state, elapsed_ms)

    def stream_ask(self, question: str, thread_id: str | None = None) -> Iterator[dict[str, Any]]:
        """Yield live step events for each LangGraph node, ending with a 'final' event."""
        tid = thread_id or str(uuid.uuid4())
        start = time.perf_counter()
        initial: AgentState = {
            "question": question,
            "node_events": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "repair_attempts": 0,
            "sql": "",
            "safe_sql": "",
            "last_error": "",
            "last_failed_sql": "",
            "is_security_violation": False,
        }
        config = {
            "configurable": {"thread_id": tid},
            "tags": [f"config:{self.ablation.name}"],
            "metadata": {"ablation_config": self.ablation.name},
        }

        merged: dict[str, Any] = dict(initial)
        for chunk in self.graph.stream(initial, config=config, stream_mode="updates"):
            for node_name, update in chunk.items():
                if isinstance(update, dict):
                    merged.update(update)
                yield {
                    "event": "step",
                    "node": node_name,
                    "thread_id": tid,
                    "detail": (update.get("node_events") or [{}])[-1]
                    if isinstance(update, dict)
                    else {},
                }

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response = self._state_to_response(tid, question, merged, elapsed_ms)
        yield {"event": "final", "data": response.model_dump()}
