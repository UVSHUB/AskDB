"""Unit tests for secure dataset uploader sanitization, parsing, and guard allowlisting."""

from __future__ import annotations

import pytest

from askdb.db.uploader import deduplicate_columns, parse_uploaded_file, sanitize_identifier
from askdb.guard.validator import validate_sql


def test_sanitize_identifier_blocks_injection_chars() -> None:
    assert sanitize_identifier("Sales 2026; DROP TABLE x--") == "sales_2026_drop_table_x"
    assert sanitize_identifier("123_revenue") == "t_123_revenue"
    assert sanitize_identifier("   ") == "col"


def test_deduplicate_columns() -> None:
    assert deduplicate_columns(["Name", "name", "Price ($)", "Price ($)"]) == [
        "name",
        "name_2",
        "price",
        "price_2",
    ]


def test_parse_csv_and_json_bytes() -> None:
    csv_bytes = b"Region,Revenue,Active\nNorth,1500.5,true\nSouth,2200.0,false\n"
    df = parse_uploaded_file("regional_sales.csv", csv_bytes)
    assert list(df.columns) == ["region", "revenue", "active"]
    assert len(df) == 2

    json_bytes = b'[{"city":"Pune","sales":100},{"city":"Delhi","sales":250}]'
    df2 = parse_uploaded_file("cities.json", json_bytes)
    assert list(df2.columns) == ["city", "sales"]
    assert len(df2) == 2


def test_parse_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        parse_uploaded_file("script.sql", b"DROP TABLE cricket.matches;")


def test_validator_allows_uploads_schema_select_only() -> None:
    ok = validate_sql("SELECT region, SUM(revenue) FROM uploads.regional_sales GROUP BY region")
    assert ok.ok
    assert ok.tables == ["uploads.regional_sales"]

    bad = validate_sql("DELETE FROM uploads.regional_sales")
    assert not bad.ok
    assert bad.is_security_violation is True
