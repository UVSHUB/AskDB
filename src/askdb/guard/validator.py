"""SQLGlot AST Guardrail (Defense-in-Depth Layer 2).

Every SQL string MUST pass this parser gate before reaching EXPLAIN or execution:
1. Exactly one SQL statement (no stacked statements).
2. Read-only SELECT / set-operation (WITH CTEs permitted only if purely read-only).
3. No write/DDL/admin/locking/COPY/INTO nodes anywhere in the AST.
4. Only allowlisted schemas (cricket, zomato, flipkart); no pg_catalog / information_schema.
5. No dangerous Postgres functions (file reads, pg_sleep, set_config, dblink, lo_*).
6. Enforces a LIMIT (injects default_limit if absent, caps at max_limit).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

DISALLOWED_SCHEMAS: frozenset[str] = frozenset(
    {
        "pg_catalog",
        "information_schema",
        "pg_toast",
        "pg_temp",
        "pg_temp_1",
        "public",
    }
)

FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "set_config",
        "current_setting",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "lo_import",
        "lo_export",
        "lo_get",
        "lo_put",
        "lo_unlink",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "dblink_connect_u",
        "query_to_xml",
        "query_to_xmlschema",
        "table_to_xml",
        "cursor_to_xml",
        "inet_server_addr",
        "inet_server_port",
        "pg_advisory_lock",
        "pg_advisory_xact_lock",
        "pg_try_advisory_lock",
    }
)

# AST node types that must NEVER appear anywhere inside a validated query
_FORBIDDEN_NODE_NAMES: tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "TruncateTable",
    "Grant",
    "Revoke",
    "Command",
    "Copy",
    "Set",
    "Merge",
    "Lock",
    "Call",
    "Transaction",
    "Commit",
    "Rollback",
    "Into",
    "Execute",
    "Prepare",
    "Pragma",
    "Analyze",
    "Vacuum",
    "Refresh",
)

FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in _FORBIDDEN_NODE_NAMES
    if hasattr(exp, name) and isinstance(getattr(exp, name), type)
)

ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    sql: str = ""
    tables: list[str] = field(default_factory=list)
    error: str | None = None
    is_security_violation: bool = False
    limit_applied: bool = False


def _collect_cte_names(tree: exp.Expression) -> set[str]:
    names: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias
        if alias:
            names.add(alias.lower())
    return names


def _extract_func_name(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Anonymous):
        return (node.name or "").lower()
    if isinstance(node, exp.Func):
        # sql_name() returns e.g. "PG_SLEEP" or "CURRENT_USER"
        try:
            return node.sql_name().lower()
        except Exception:
            return node.key.lower()
    return None


def validate_sql(
    raw_sql: str,
    allowed_schemas: frozenset[str] = frozenset({"cricket", "zomato", "flipkart", "uploads"}),
    default_limit: int = 200,
    max_limit: int = 1000,
    require_schema_prefix: bool = True,
) -> ValidationResult:
    """Parse, validate, and enforce LIMIT on a PostgreSQL query."""
    if not raw_sql or not raw_sql.strip():
        return ValidationResult(ok=False, error="SQL query is empty.")

    cleaned = raw_sql.strip()
    # Strip markdown fences if an LLM accidentally wrapped SQL
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        statements = sqlglot.parse(cleaned, read="postgres")
    except ParseError as exc:
        return ValidationResult(ok=False, error=f"SQL parse error: {exc}")

    # Filter out trailing empty statements produced by a harmless single trailing semicolon
    non_empty = [stmt for stmt in statements if stmt is not None]
    if len(non_empty) == 0:
        return ValidationResult(ok=False, error="SQL query contains no executable statement.")
    if len(non_empty) > 1:
        return ValidationResult(
            ok=False,
            error=f"Multiple SQL statements are forbidden (found {len(non_empty)}).",
            is_security_violation=True,
        )

    tree = non_empty[0]

    # 1. Root statement must be SELECT or set operation (WITH CTEs attach to these)
    if not isinstance(tree, ALLOWED_ROOT_TYPES):
        return ValidationResult(
            ok=False,
            error=f"Only SELECT / WITH queries are allowed; got {type(tree).__name__}.",
            is_security_violation=True,
        )

    # 2. Walk entire AST for forbidden write/DDL/admin/locking/SELECT INTO nodes
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            return ValidationResult(
                ok=False,
                error=f"Forbidden SQL operation detected in query: {type(node).__name__}.",
                is_security_violation=True,
            )
        # Check for FOR UPDATE / FOR SHARE locks attached to SELECT
        if isinstance(node, exp.Select) and node.args.get("locks"):
            return ValidationResult(
                ok=False,
                error="Row-locking clauses (FOR UPDATE / FOR SHARE) are forbidden.",
                is_security_violation=True,
            )

        # 3. Block dangerous Postgres functions
        fn_name = _extract_func_name(node)
        if fn_name and fn_name in FORBIDDEN_FUNCTIONS:
            return ValidationResult(
                ok=False,
                error=f"Forbidden PostgreSQL function: {fn_name}().",
                is_security_violation=True,
            )

        # Also block generate_series with huge bounds (DoS vector)
        if fn_name == "generate_series":
            return ValidationResult(
                ok=False,
                error="Table-generating function generate_series() is blocked to prevent DoS.",
                is_security_violation=True,
            )

    # 4. Validate every referenced table against allowlisted schemas (excluding CTE names)
    cte_names = _collect_cte_names(tree)
    referenced_tables: list[str] = []
    allowed_lower = {s.lower() for s in allowed_schemas}

    for table in tree.find_all(exp.Table):
        table_name = (table.name or "").lower()
        schema_name = (table.db or "").lower()
        catalog_name = (table.catalog or "").lower()

        if catalog_name:
            return ValidationResult(
                ok=False,
                error=f"Cross-database/catalog references are forbidden: {catalog_name}.{schema_name}.{table_name}",
                is_security_violation=True,
            )

        # Skip CTE references (no schema prefix and name matches a defined CTE)
        if not schema_name and table_name in cte_names:
            continue

        # Block any pg_* or information_schema table even without explicit schema
        if table_name.startswith("pg_") or schema_name in DISALLOWED_SCHEMAS or schema_name.startswith("pg_"):
            return ValidationResult(
                ok=False,
                error=f"Access to system/disallowed table or schema is forbidden: {schema_name or '(default)'}.{table_name}",
                is_security_violation=True,
            )

        if not schema_name:
            if require_schema_prefix:
                return ValidationResult(
                    ok=False,
                    error=(
                        f"Table '{table_name}' must be explicitly schema-qualified "
                        f"with one of {sorted(allowed_lower)} (e.g. cricket.{table_name})."
                    ),
                    is_security_violation=False,
                )
        elif schema_name not in allowed_lower:
            return ValidationResult(
                ok=False,
                error=(
                    f"Schema '{schema_name}' is not in allowlist {sorted(allowed_lower)}."
                ),
                is_security_violation=True,
            )

        fqn = f"{schema_name}.{table_name}" if schema_name else table_name
        if fqn not in referenced_tables:
            referenced_tables.append(fqn)

    # 5. Enforce LIMIT on the outer query
    limit_applied = False
    existing_limit = tree.args.get("limit")
    if existing_limit is None:
        tree = tree.limit(default_limit)
        limit_applied = True
    else:
        limit_expr = existing_limit.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            val = int(limit_expr.this)
            if val > max_limit:
                tree.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))
                limit_applied = True
            elif val < 0:
                return ValidationResult(ok=False, error="LIMIT cannot be negative.")
        elif isinstance(limit_expr, exp.Var) and str(limit_expr.this).upper() == "ALL":
            tree.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))
            limit_applied = True

    safe_sql = tree.sql(dialect="postgres")
    return ValidationResult(
        ok=True,
        sql=safe_sql,
        tables=referenced_tables,
        error=None,
        is_security_violation=False,
        limit_applied=limit_applied,
    )
