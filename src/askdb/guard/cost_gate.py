"""EXPLAIN Cost Gate (Defense-in-Depth Layer 3).

Runs EXPLAIN (FORMAT JSON) — NEVER EXPLAIN ANALYZE — before query execution and
refuses plans whose estimated total cost exceeds the configured threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

from askdb.db.connection import ReadOnlyDatabase


@dataclass(frozen=True)
class CostCheckResult:
    ok: bool
    total_cost: float
    plan_rows: float
    node_type: str
    error: str | None = None


def check_query_cost(
    db: ReadOnlyDatabase,
    safe_sql: str,
    max_cost: float,
) -> CostCheckResult:
    """Inspect Postgres planner cost estimate without executing the query."""
    try:
        explain_doc = db.execute_explain_json(safe_sql)
    except Exception as exc:
        return CostCheckResult(
            ok=False,
            total_cost=0.0,
            plan_rows=0.0,
            node_type="ERROR",
            error=f"EXPLAIN failed (likely invalid SQL/column/join): {exc}",
        )

    plan = explain_doc.get("Plan", {})
    total_cost = float(plan.get("Total Cost", 0.0))
    plan_rows = float(plan.get("Plan Rows", 0.0))
    node_type = str(plan.get("Node Type", "Unknown"))

    if total_cost > max_cost:
        return CostCheckResult(
            ok=False,
            total_cost=total_cost,
            plan_rows=plan_rows,
            node_type=node_type,
            error=(
                f"Query plan rejected by cost gate: estimated Total Cost is {total_cost:,.1f} "
                f"(limit: {max_cost:,.1f}, estimated rows: {plan_rows:,.0f}, root: {node_type}). "
                "Add selective WHERE filters, join on indexed keys, or avoid full cross-joins."
            ),
        )

    return CostCheckResult(
        ok=True,
        total_cost=total_cost,
        plan_rows=plan_rows,
        node_type=node_type,
        error=None,
    )
