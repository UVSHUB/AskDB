"""Secure user dataset ingestion into the isolated PostgreSQL `uploads` schema.

Security model:
- Only this explicit ingestion endpoint uses `admin_dsn`, and ONLY within the `uploads` schema.
- Every created table is immediately granted SELECT-only to `askdb_reader`.
- The AskDB SQL agent NEVER receives `admin_dsn` and continues running strictly as `askdb_reader`.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
import psycopg
from psycopg import sql as psql
from psycopg.rows import dict_row

from askdb.config import Settings, get_settings

UPLOAD_SCHEMA = "uploads"
MAX_UPLOAD_ROWS = 250_000
_IDENT_CLEAN_RE = re.compile(r"[^a-z0-9_]+")


@dataclass(frozen=True)
class UploadSummary:
    schema: str
    table: str
    full_name: str
    row_count: int
    columns: list[dict[str, str]]
    description: str


def sanitize_identifier(raw: str, fallback: str = "col") -> str:
    """Convert arbitrary file/column names into safe lowercase PostgreSQL identifiers."""
    cleaned = _IDENT_CLEAN_RE.sub("_", (raw or "").strip().lower()).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned[:60]


def deduplicate_columns(raw_columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for idx, col in enumerate(raw_columns):
        base = sanitize_identifier(str(col), fallback=f"col_{idx + 1}")
        count = seen.get(base, 0)
        seen[base] = count + 1
        out.append(base if count == 0 else f"{base}_{count + 1}")
    return out


def infer_pg_type(series: pd.Series) -> str:
    """Map a pandas Series dtype to a clean PostgreSQL column type."""
    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(series):
        return "BIGINT"
    if pd.api.types.is_float_dtype(series):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "TIMESTAMP"
    return "TEXT"


def parse_uploaded_file(filename: str, content: bytes) -> pd.DataFrame:
    """Parse CSV, TSV, JSON, JSONL, or Excel (.xlsx) bytes into a DataFrame."""
    lower = filename.lower()
    buf = io.BytesIO(content)

    if lower.endswith(".csv"):
        df = pd.read_csv(buf)
    elif lower.endswith(".tsv"):
        df = pd.read_csv(buf, sep="\t")
    elif lower.endswith(".jsonl") or lower.endswith(".ndjson"):
        df = pd.read_json(buf, lines=True)
    elif lower.endswith(".json"):
        df = pd.read_json(buf)
    elif lower.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(buf)
        except ImportError as exc:
            raise ValueError(
                "Excel (.xlsx) support requires `openpyxl`. Install it or upload CSV/JSON."
            ) from exc
    else:
        raise ValueError("Unsupported file format. Please upload .csv, .tsv, .json, .jsonl, or .xlsx.")

    if df.empty or len(df.columns) == 0:
        raise ValueError("Uploaded file contains no rows or columns.")
    if len(df) > MAX_UPLOAD_ROWS:
        raise ValueError(f"Uploaded file exceeds maximum allowed rows ({MAX_UPLOAD_ROWS:,}).")

    df.columns = deduplicate_columns([str(c) for c in df.columns])
    return df


def _prepare_row_value(val: Any) -> Any:
    if pd.isna(val):
        return None
    if hasattr(val, "item"):
        return val.item()
    return val


def upload_dataframe(
    df: pd.DataFrame,
    table_name: str,
    description: str = "",
    settings: Settings | None = None,
) -> UploadSummary:
    """Create or replace `uploads.<safe_table_name>` and grant SELECT to `askdb_reader`."""
    cfg = settings or get_settings()
    safe_table = sanitize_identifier(table_name, fallback="dataset")
    col_defs = [(col, infer_pg_type(df[col])) for col in df.columns]

    with psycopg.connect(cfg.admin_dsn, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
            cur.execute(psql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(psql.Identifier(UPLOAD_SCHEMA)))
            cur.execute(
                psql.SQL("GRANT USAGE ON SCHEMA {} TO askdb_reader").format(psql.Identifier(UPLOAD_SCHEMA))
            )

            # Drop & recreate cleanly inside `uploads` schema only
            cur.execute(
                psql.SQL("DROP TABLE IF EXISTS {}.{}").format(
                    psql.Identifier(UPLOAD_SCHEMA), psql.Identifier(safe_table)
                )
            )
            col_sql = psql.SQL(", ").join(
                psql.SQL("{} {}").format(psql.Identifier(c_name), psql.SQL(c_type))
                for c_name, c_type in col_defs
            )
            cur.execute(
                psql.SQL("CREATE TABLE {}.{} ({})").format(
                    psql.Identifier(UPLOAD_SCHEMA),
                    psql.Identifier(safe_table),
                    col_sql,
                )
            )

            comment_text = (description or "").strip() or (
                f"User-uploaded dataset ({len(df):,} rows, {len(col_defs)} columns)."
            )
            cur.execute(
                psql.SQL("COMMENT ON TABLE {}.{} IS {}").format(
                    psql.Identifier(UPLOAD_SCHEMA),
                    psql.Identifier(safe_table),
                    psql.Literal(comment_text),
                )
            )

            # Bulk-load rows safely using psycopg COPY
            copy_stmt = psql.SQL("COPY {}.{} ({}) FROM STDIN").format(
                psql.Identifier(UPLOAD_SCHEMA),
                psql.Identifier(safe_table),
                psql.SQL(", ").join(psql.Identifier(c) for c, _ in col_defs),
            )
            with cur.copy(copy_stmt) as copy:
                for row_tuple in df.itertuples(index=False, name=None):
                    copy.write_row(tuple(_prepare_row_value(v) for v in row_tuple))

            # Analyze table so pg_class.reltuples and EXPLAIN planner stats are accurate
            cur.execute(
                psql.SQL("ANALYZE {}.{}").format(
                    psql.Identifier(UPLOAD_SCHEMA), psql.Identifier(safe_table)
                )
            )

            # Grant SELECT-only to askdb_reader (read-only runtime role)
            cur.execute(
                psql.SQL("GRANT SELECT ON TABLE {}.{} TO askdb_reader").format(
                    psql.Identifier(UPLOAD_SCHEMA), psql.Identifier(safe_table)
                )
            )
        conn.commit()

    return UploadSummary(
        schema=UPLOAD_SCHEMA,
        table=safe_table,
        full_name=f"{UPLOAD_SCHEMA}.{safe_table}",
        row_count=len(df),
        columns=[{"name": c, "type": t} for c, t in col_defs],
        description=comment_text,
    )


def list_uploaded_tables(settings: Settings | None = None) -> list[dict[str, Any]]:
    cfg = settings or get_settings()
    with psycopg.connect(cfg.admin_dsn) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    c.relname AS table_name,
                    GREATEST(c.reltuples::bigint, 0) AS approx_rows,
                    COALESCE(obj_description(c.oid, 'pg_class'), '') AS description
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s
                  AND c.relkind = 'r'
                ORDER BY c.relname
                """,
                (UPLOAD_SCHEMA,),
            )
            return [dict(r) for r in cur.fetchall()]


def delete_uploaded_table(table_name: str, settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    safe_table = sanitize_identifier(table_name, fallback="")
    if not safe_table:
        raise ValueError("Invalid table name.")
    with psycopg.connect(cfg.admin_dsn, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                psql.SQL("DROP TABLE IF EXISTS {}.{}").format(
                    psql.Identifier(UPLOAD_SCHEMA), psql.Identifier(safe_table)
                )
            )
        conn.commit()
    return True
