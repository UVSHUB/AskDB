"""Read-only PostgreSQL execution layer (Defense-in-Depth Layer 1)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg
from psycopg.rows import dict_row

from askdb.config import Settings, get_settings


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    elapsed_ms: float
    truncated: bool = False

    def to_dicts(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, row)) for row in self.rows]


def _serialize_cell(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return value


class ReadOnlyDatabase:
    """Executes queries strictly as the read-only role with session-level read-only + timeout."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @contextmanager
    def connect(self) -> Iterator[psycopg.Connection]:
        timeout_ms = int(self.settings.statement_timeout_ms)
        conn = psycopg.connect(
            self.settings.readonly_dsn,
            autocommit=False,
            options=f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}",
        )
        try:
            yield conn
        finally:
            try:
                conn.rollback()
            except Exception:
                pass
            conn.close()

    def health_check(self) -> dict[str, Any]:
        with self.connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT
                        current_user AS db_user,
                        current_database() AS db_name,
                        current_setting('transaction_read_only') AS read_only,
                        current_setting('statement_timeout') AS statement_timeout
                    """
                )
                row = cur.fetchone()
                return dict(row) if row else {}

    def execute_query(self, sql: str, max_rows: int | None = None) -> QueryResult:
        cap = max_rows if max_rows is not None else self.settings.max_limit
        start = time.perf_counter()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                columns = [desc.name for desc in (cur.description or [])]
                fetched = cur.fetchmany(cap + 1)
                truncated = len(fetched) > cap
                if truncated:
                    fetched = fetched[:cap]
                rows = [[_serialize_cell(cell) for cell in r] for r in fetched]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            elapsed_ms=round(elapsed_ms, 2),
            truncated=truncated,
        )

    def execute_explain_json(self, sql: str) -> dict[str, Any]:
        """Run EXPLAIN (FORMAT JSON) — NEVER EXPLAIN ANALYZE — to inspect estimated plan cost."""
        explain_sql = f"EXPLAIN (FORMAT JSON) {sql}"
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(explain_sql)
                row = cur.fetchone()
                if not row or not row[0]:
                    raise RuntimeError("EXPLAIN returned empty plan")
                plan_list = row[0]
                return plan_list[0] if isinstance(plan_list, list) else plan_list
