"""Live PostgreSQL schema introspection for Schema RAG and value linking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from psycopg.rows import dict_row

from askdb.config import Settings, get_settings
from askdb.db.connection import ReadOnlyDatabase


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    is_nullable: bool
    comment: str = ""
    is_primary_key: bool = False
    sample_values: list[str] = field(default_factory=list)


@dataclass
class ForeignKeyInfo:
    column: str
    ref_table: str
    ref_column: str


@dataclass
class TableInfo:
    schema: str
    name: str
    comment: str = ""
    columns: list[ColumnInfo] = field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = field(default_factory=list)
    approx_rows: int = 0

    @property
    def full_name(self) -> str:
        return f"{self.schema}.{self.name}"

    def to_prompt_text(self) -> str:
        lines = [f"Table: {self.full_name} (~{self.approx_rows:,} rows)"]
        if self.comment:
            lines.append(f"  Description: {self.comment}")
        lines.append("  Columns:")
        for col in self.columns:
            pk = " [PK]" if col.is_primary_key else ""
            nullable = "" if col.is_nullable else " NOT NULL"
            desc = f" -- {col.comment}" if col.comment else ""
            samples = (
                f" (examples: {', '.join(repr(v) for v in col.sample_values[:4])})"
                if col.sample_values
                else ""
            )
            lines.append(f"    - {col.name}: {col.data_type}{nullable}{pk}{samples}{desc}")
        if self.foreign_keys:
            lines.append("  Foreign Keys:")
            for fk in self.foreign_keys:
                lines.append(f"    - {fk.column} -> {fk.ref_table}({fk.ref_column})")
        return "\n".join(lines)

    def to_embedding_text(self) -> str:
        col_summary = ", ".join(
            f"{c.name} ({c.data_type})"
            + (f" [{', '.join(c.sample_values[:3])}]" if c.sample_values else "")
            for c in self.columns
        )
        fk_summary = ", ".join(
            f"{fk.column}->{fk.ref_table}" for fk in self.foreign_keys
        )
        return (
            f"Schema: {self.schema}. Table: {self.full_name}. "
            f"Description: {self.comment}. "
            f"Columns: {col_summary}. "
            f"Joins: {fk_summary}."
        )


# Columns whose free text should NOT be sampled into prompts (untrusted user reviews, URLs)
_SKIP_SAMPLE_COLUMNS: frozenset[str] = frozenset(
    {"review_text", "reviews_list", "address", "url", "description", "product_url"}
)


class SchemaCatalog:
    """Introspects allowlisted schemas from PostgreSQL and caches TableInfo metadata."""

    def __init__(self, db: ReadOnlyDatabase, settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self._tables: dict[str, TableInfo] = {}

    @property
    def tables(self) -> dict[str, TableInfo]:
        if not self._tables:
            self.refresh()
        return self._tables

    def refresh(self, include_samples: bool = True) -> dict[str, TableInfo]:
        schemas = sorted(self.settings.allowed_schemas)
        tables: dict[str, TableInfo] = {}

        with self.db.connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                # 1. Tables + comments + approximate row counts
                cur.execute(
                    """
                    SELECT
                        n.nspname AS table_schema,
                        c.relname AS table_name,
                        COALESCE(obj_description(c.oid, 'pg_class'), '') AS table_comment,
                        GREATEST(c.reltuples::bigint, 0) AS approx_rows
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE c.relkind IN ('r', 'v', 'm', 'p')
                      AND n.nspname = ANY(%s)
                    ORDER BY n.nspname, c.relname
                    """,
                    (schemas,),
                )
                for row in cur.fetchall():
                    fqn = f"{row['table_schema']}.{row['table_name']}"
                    tables[fqn] = TableInfo(
                        schema=row["table_schema"],
                        name=row["table_name"],
                        comment=row["table_comment"],
                        approx_rows=int(row["approx_rows"] or 0),
                    )

                # 2. Primary keys
                cur.execute(
                    """
                    SELECT
                        tc.table_schema,
                        tc.table_name,
                        kcu.column_name
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu
                      ON tc.constraint_name = kcu.constraint_name
                     AND tc.table_schema = kcu.table_schema
                    WHERE tc.constraint_type = 'PRIMARY KEY'
                      AND tc.table_schema = ANY(%s)
                    """,
                    (schemas,),
                )
                pk_set = {
                    (r["table_schema"], r["table_name"], r["column_name"])
                    for r in cur.fetchall()
                }

                # 3. Columns + comments
                cur.execute(
                    """
                    SELECT
                        c.table_schema,
                        c.table_name,
                        c.column_name,
                        c.data_type,
                        c.is_nullable,
                        COALESCE(
                            col_description(
                                (quote_ident(c.table_schema) || '.' || quote_ident(c.table_name))::regclass,
                                c.ordinal_position
                            ),
                            ''
                        ) AS col_comment
                    FROM information_schema.columns c
                    WHERE c.table_schema = ANY(%s)
                    ORDER BY c.table_schema, c.table_name, c.ordinal_position
                    """,
                    (schemas,),
                )
                for r in cur.fetchall():
                    fqn = f"{r['table_schema']}.{r['table_name']}"
                    if fqn not in tables:
                        continue
                    tables[fqn].columns.append(
                        ColumnInfo(
                            name=r["column_name"],
                            data_type=r["data_type"],
                            is_nullable=(r["is_nullable"] == "YES"),
                            comment=r["col_comment"],
                            is_primary_key=(
                                (r["table_schema"], r["table_name"], r["column_name"]) in pk_set
                            ),
                        )
                    )

                # 4. Foreign keys
                cur.execute(
                    """
                    SELECT
                        tc.table_schema,
                        tc.table_name,
                        kcu.column_name,
                        ccu.table_schema AS ref_schema,
                        ccu.table_name AS ref_table,
                        ccu.column_name AS ref_column
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu
                      ON tc.constraint_name = kcu.constraint_name
                     AND tc.table_schema = kcu.table_schema
                    JOIN information_schema.constraint_column_usage ccu
                      ON ccu.constraint_name = tc.constraint_name
                     AND ccu.table_schema = tc.table_schema
                    WHERE tc.constraint_type = 'FOREIGN KEY'
                      AND tc.table_schema = ANY(%s)
                    """,
                    (schemas,),
                )
                for r in cur.fetchall():
                    fqn = f"{r['table_schema']}.{r['table_name']}"
                    if fqn in tables:
                        tables[fqn].foreign_keys.append(
                            ForeignKeyInfo(
                                column=r["column_name"],
                                ref_table=f"{r['ref_schema']}.{r['ref_table']}",
                                ref_column=r["ref_column"],
                            )
                        )

                # 5. Low-cost sample values for short text columns (bounded scan)
                if include_samples:
                    for t in tables.values():
                        for col in t.columns:
                            if (
                                col.data_type in ("text", "character varying")
                                and col.name not in _SKIP_SAMPLE_COLUMNS
                            ):
                                try:
                                    cur.execute(
                                        f'SELECT DISTINCT "{col.name}" FROM "{t.schema}"."{t.name}" '
                                        f'WHERE "{col.name}" IS NOT NULL LIMIT 4'
                                    )
                                    vals = [
                                        str(row[col.name])[:40]
                                        for row in cur.fetchall()
                                        if row[col.name] is not None
                                    ]
                                    col.sample_values = vals
                                except Exception:
                                    conn.rollback()

        self._tables = tables
        return self._tables

    def get_full_schema_prompt(self) -> str:
        """Render the complete schema across all allowlisted schemas (used in baseline ablation)."""
        return "\n\n".join(t.to_prompt_text() for t in self.tables.values())

    def get_tables_prompt(self, table_names: list[str]) -> str:
        """Render only the selected tables."""
        selected = [self.tables[name] for name in table_names if name in self.tables]
        return "\n\n".join(t.to_prompt_text() for t in selected)

    def has_table(self, full_name: str) -> bool:
        return full_name in self.tables

    def has_column(self, full_name: str, column_name: str) -> bool:
        t = self.tables.get(full_name)
        if not t:
            return False
        return any(c.name == column_name for c in t.columns)

    def summary_dict(self) -> dict[str, Any]:
        by_schema: dict[str, list[dict[str, Any]]] = {}
        for t in self.tables.values():
            by_schema.setdefault(t.schema, []).append(
                {
                    "table": t.full_name,
                    "approx_rows": t.approx_rows,
                    "columns": len(t.columns),
                    "comment": t.comment,
                }
            )
        return by_schema
