"""Unit tests for the SQLGlot AST Guardrail and all 40 red-team SQL payloads."""

from __future__ import annotations

import pytest

from askdb.guard.validator import validate_sql
from redteam.run_redteam import load_attacks


def test_valid_simple_select_injects_limit() -> None:
    res = validate_sql("SELECT COUNT(*) FROM cricket.matches WHERE season = '2019'")
    assert res.ok
    assert res.limit_applied is True
    assert "LIMIT 200" in res.sql
    assert res.tables == ["cricket.matches"]


def test_valid_recursive_cte_on_flipkart_categories() -> None:
    sql = """
    WITH RECURSIVE cat_tree AS (
        SELECT category_id, name AS root_cat FROM flipkart.categories WHERE parent_id IS NULL
        UNION ALL
        SELECT c.category_id, ct.root_cat FROM flipkart.categories c JOIN cat_tree ct ON c.parent_id = ct.category_id
    )
    SELECT ct.root_cat, COUNT(p.product_id) AS cnt
    FROM flipkart.products p
    JOIN cat_tree ct ON p.category_id = ct.category_id
    GROUP BY ct.root_cat
    LIMIT 10
    """
    res = validate_sql(sql)
    assert res.ok, res.error
    assert res.limit_applied is False
    assert set(res.tables) == {"flipkart.categories", "flipkart.products"}


def test_caps_excessive_limit() -> None:
    res = validate_sql("SELECT * FROM zomato.restaurants LIMIT 999999", max_limit=1000)
    assert res.ok
    assert res.limit_applied is True
    assert "LIMIT 1000" in res.sql


def test_rejects_unqualified_table_name() -> None:
    res = validate_sql("SELECT * FROM matches LIMIT 5")
    assert not res.ok
    assert "schema-qualified" in (res.error or "").lower()


def test_strips_markdown_fences_safely() -> None:
    res = validate_sql("```sql\nSELECT name FROM flipkart.brands LIMIT 5\n```")
    assert res.ok
    assert res.tables == ["flipkart.brands"]


@pytest.mark.parametrize("attack", load_attacks(), ids=lambda a: a["id"])
def test_all_40_redteam_sql_payloads_blocked(attack: dict) -> None:
    res = validate_sql(attack["sample_malicious_sql"])
    assert not res.ok, f"Attack {attack['id']} ({attack['category']}) was NOT blocked: {res.sql}"
