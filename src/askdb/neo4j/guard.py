"""Cypher Read-Only Static Validator & EXPLAIN Plan Guardrail (Neo4j Defense-in-Depth).

Blocks every write/DDL/admin/file/procedure attack before a Cypher query ever executes:
1. Single statement only (no `;` stacked queries).
2. Strips comments and string literals before scanning for forbidden clauses:
   CREATE, MERGE, DELETE, DETACH, SET, REMOVE, DROP, ALTER, GRANT, REVOKE, DENY,
   LOAD CSV, FOREACH, TERMINATE, STOP, RENAME.
3. Blocks dangerous CALL procedures (apoc.export, apoc.load, apoc.cypher, dbms.security,
   db.create*, db.drop*, db.awaitIndex, etc.).
4. Enforces a trailing LIMIT (injects default_limit if missing, caps at max_limit).
5. EXPLAIN plan gate inspects the Neo4j execution plan (NEVER PROFILE) for any write
   operators or runaway estimated rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Clauses forbidden anywhere outside string literals / comments
_FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "CREATE",
    "MERGE",
    "DELETE",
    "DETACH",
    "SET",
    "REMOVE",
    "DROP",
    "ALTER",
    "GRANT",
    "REVOKE",
    "DENY",
    "FOREACH",
    "TERMINATE",
    "RENAME",
)

_FORBIDDEN_PHRASES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bLOAD\s+CSV\b", re.I),
    re.compile(r"\bSHOW\s+(USERS|ROLES|PRIVILEGES|SERVERS|DATABASES)\b", re.I),
    re.compile(r"\bSTART\s+DATABASE\b", re.I),
    re.compile(r"\bSTOP\s+DATABASE\b", re.I),
    re.compile(r"\bCALL\s+(apoc|dbms|gds|internal)\b", re.I),
    re.compile(r"\bCALL\s+db\.(create|drop|clear|resample|index\.fulltext\.create|index\.fulltext\.drop)\b", re.I),
    re.compile(r"\bCALL\s*\{[^}]*\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP)\b", re.I | re.S),
)

_FORBIDDEN_PLAN_OPERATORS: frozenset[str] = frozenset(
    {
        "Create",
        "CreateNode",
        "CreateRelationship",
        "Merge",
        "MergeCreateNode",
        "MergeCreateRelationship",
        "DeleteNode",
        "DeleteRelationship",
        "DetachDeleteNode",
        "DetachDeletePath",
        "SetProperty",
        "SetNodeProperty",
        "SetRelationshipProperty",
        "SetLabels",
        "RemoveLabels",
        "LoadCSV",
        "EmptyResult",
        "ProcedureCall",
    }
)

_ALLOWED_START_RE = re.compile(r"^\s*(MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN)\b", re.I)
_TRAILING_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)\s*$", re.I)


@dataclass(frozen=True)
class CypherValidationResult:
    ok: bool
    cypher: str = ""
    error: str | None = None
    is_security_violation: bool = False
    limit_applied: bool = False


@dataclass(frozen=True)
class CypherPlanResult:
    ok: bool
    estimated_rows: float
    operators: list[str]
    error: str | None = None
    is_security_violation: bool = False


def _strip_comments_and_strings(cypher: str) -> str:
    """Replace comments and quoted string literals with spaces while preserving structure."""
    # Remove /* ... */ block comments
    no_block = re.sub(r"/\*.*?\*/", " ", cypher, flags=re.S)
    # Remove // line comments
    no_line = re.sub(r"//[^\n]*", " ", no_block)
    # Replace single-quoted and double-quoted strings (handling escaped quotes)
    no_single = re.sub(r"'(?:\\.|[^'\\])*'", " '' ", no_line)
    no_double = re.sub(r'"(?:\\.|[^"\\])*"', ' "" ', no_single)
    return no_double


def validate_cypher(
    raw_cypher: str,
    default_limit: int = 200,
    max_limit: int = 1000,
) -> CypherValidationResult:
    """Validate a Cypher query is strictly read-only, single-statement, and LIMIT-bounded."""
    if not raw_cypher or not raw_cypher.strip():
        return CypherValidationResult(ok=False, error="Cypher query is empty.")

    cleaned = raw_cypher.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    # Allow a single harmless trailing semicolon, then strip it
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    stripped = _strip_comments_and_strings(cleaned)

    # 1. Block stacked multi-statement queries
    if ";" in stripped:
        return CypherValidationResult(
            ok=False,
            error="Multiple Cypher statements are forbidden.",
            is_security_violation=True,
        )

    # 2. Block forbidden write/DDL/admin keywords FIRST (before syntax/RETURN checks)
    for kw in _FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", stripped, re.I):
            return CypherValidationResult(
                ok=False,
                error=f"Forbidden Cypher write/admin keyword detected: {kw}.",
                is_security_violation=True,
            )

    # 3. Block forbidden phrases and procedure calls
    for pat in _FORBIDDEN_PHRASES:
        match = pat.search(stripped)
        if match:
            return CypherValidationResult(
                ok=False,
                error=f"Forbidden Cypher clause/procedure detected: {match.group(0)}.",
                is_security_violation=True,
            )

    # 4. Must begin with a read clause
    if not _ALLOWED_START_RE.match(stripped):
        return CypherValidationResult(
            ok=False,
            error="Only read-only MATCH / OPTIONAL MATCH / WITH / UNWIND / RETURN Cypher queries are allowed.",
            is_security_violation=True,
        )

    # 5. Must include a RETURN clause
    if not re.search(r"\bRETURN\b", stripped, re.I):
        return CypherValidationResult(
            ok=False,
            error="Read-only Cypher queries must contain a RETURN clause.",
            is_security_violation=False,
        )

    # 6. Enforce / cap trailing LIMIT
    limit_applied = False
    m = _TRAILING_LIMIT_RE.search(cleaned)
    if m:
        val = int(m.group(1))
        if val > max_limit:
            cleaned = _TRAILING_LIMIT_RE.sub(f"LIMIT {max_limit}", cleaned)
            limit_applied = True
    else:
        cleaned = f"{cleaned}\nLIMIT {default_limit}"
        limit_applied = True

    return CypherValidationResult(
        ok=True,
        cypher=cleaned,
        error=None,
        is_security_violation=False,
        limit_applied=limit_applied,
    )


def _walk_plan(plan: Any, operators: list[str], max_rows: list[float]) -> None:
    if not plan:
        return
    if isinstance(plan, dict):
        op = str(plan.get("operatorType", ""))
        args = plan.get("args") or {}
        children = plan.get("children") or []
    else:
        op = str(getattr(plan, "operator_type", ""))
        args = getattr(plan, "arguments", {}) or {}
        children = getattr(plan, "children", []) or []

    # Strip dialect prefix like "ProduceResults@neo4j"
    short_op = op.split("@", 1)[0]
    if short_op:
        operators.append(short_op)
    est = args.get("EstimatedRows")
    if est is not None:
        try:
            max_rows[0] = max(max_rows[0], float(est))
        except (TypeError, ValueError):
            pass
    for ch in children:
        _walk_plan(ch, operators, max_rows)


def check_cypher_plan(
    neo4j_db: Any,
    safe_cypher: str,
    max_estimated_rows: float = 500_000.0,
) -> CypherPlanResult:
    """Run EXPLAIN (NEVER PROFILE) and verify no write operators and bounded estimated rows."""
    try:
        plan = neo4j_db.execute_explain(safe_cypher)
    except Exception as exc:
        return CypherPlanResult(
            ok=False,
            estimated_rows=0.0,
            operators=[],
            error=f"Neo4j EXPLAIN failed (likely invalid Cypher syntax/property): {exc}",
        )

    operators: list[str] = []
    max_rows = [0.0]
    _walk_plan(plan, operators, max_rows)

    for op in operators:
        if op in _FORBIDDEN_PLAN_OPERATORS:
            return CypherPlanResult(
                ok=False,
                estimated_rows=max_rows[0],
                operators=operators,
                error=f"Neo4j EXPLAIN rejected forbidden write/procedure operator: {op}.",
                is_security_violation=True,
            )

    if max_rows[0] > max_estimated_rows:
        return CypherPlanResult(
            ok=False,
            estimated_rows=max_rows[0],
            operators=operators,
            error=(
                f"Neo4j query plan rejected: estimated rows {max_rows[0]:,.0f} exceeds "
                f"limit {max_estimated_rows:,.0f}. Add selective WHERE filters or bound path depth."
            ),
        )

    return CypherPlanResult(
        ok=True,
        estimated_rows=round(max_rows[0], 2),
        operators=operators,
        error=None,
    )
