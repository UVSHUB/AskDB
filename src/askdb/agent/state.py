"""Typed LangGraph state definition for AskDB."""

from __future__ import annotations

from typing import Any, TypedDict


class TurnRecord(TypedDict):
    question: str
    sql: str
    answer: str


class AgentState(TypedDict, total=False):
    # Input & conversation memory
    question: str
    normalized_question: str
    history: list[TurnRecord]

    # Triage / routing
    intent: str  # answerable | ambiguous | unanswerable | unsafe_request
    triage_reason: str
    clarifying_question: str | None

    # Retrieval artifacts
    schema_context: str
    retrieved_tables: list[str]
    linked_values_text: str
    few_shot_text: str

    # SQL generation & guardrails
    sql: str
    safe_sql: str
    tables_used: list[str]
    assumptions: list[str]
    cannot_answer_reason: str | None
    guard_ok: bool
    guard_error: str | None
    is_security_violation: bool
    explain_cost: float | None

    # Execution & repair loop
    execution_ok: bool
    execution_error: str | None
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    repair_attempts: int
    last_failed_sql: str
    last_error: str

    # Final output
    status: str  # success | clarification_needed | refused | failed
    answer: str
    chart: dict[str, Any]

    # Telemetry
    prompt_tokens: int
    completion_tokens: int
    node_events: list[dict[str, Any]]
