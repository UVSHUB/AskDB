"""Tests for train-only few-shot leakage prevention, Schema RAG, and value phrase extraction."""

from __future__ import annotations

import pytest

from askdb.config import PROJECT_ROOT
from askdb.retrieval.few_shot import FewShotExample, FewShotRetriever
from askdb.retrieval.schema_catalog import ColumnInfo, TableInfo
from askdb.retrieval.schema_rag import SchemaRAG
from askdb.retrieval.value_linker import extract_candidate_phrases
from eval.run_eval import load_jsonl, verify_no_leakage


def test_golden_set_has_zero_train_dev_test_leakage() -> None:
    records = load_jsonl(PROJECT_ROOT / "eval" / "golden_set.jsonl")
    verify_no_leakage(records)


def test_few_shot_retriever_blocks_non_train_examples() -> None:
    retriever = FewShotRetriever()
    bad = [
        FewShotExample(
            id="test_99",
            question="Leaked test question",
            sql="SELECT 1",
            bucket="easy",
            split="test",
        )
    ]
    with pytest.raises(RuntimeError, match="Test-set leakage blocked"):
        retriever.load_train_examples(bad)


def test_few_shot_retriever_loads_only_train_from_golden_file() -> None:
    retriever = FewShotRetriever()
    loaded = retriever.load_train_examples()
    assert len(loaded) > 0
    assert all(ex.split == "train" for ex in loaded)


def test_schema_rag_lexical_disambiguates_cricket_zomato_flipkart() -> None:
    class _StubCatalog:
        tables = {
            "cricket.deliveries": TableInfo(
                schema="cricket",
                name="deliveries",
                comment="Ball-by-ball runs, over_number, is_legal_ball, strike rate, economy.",
                columns=[ColumnInfo("runs_batter", "integer", False), ColumnInfo("is_legal_ball", "boolean", False)],
            ),
            "zomato.restaurants": TableInfo(
                schema="zomato",
                name="restaurants",
                comment="Bangalore restaurants with rating, votes, approx_cost_for_two, online_order.",
                columns=[ColumnInfo("rating", "numeric", True), ColumnInfo("online_order", "boolean", False)],
            ),
            "flipkart.products": TableInfo(
                schema="flipkart",
                name="products",
                comment="Flipkart e-commerce products with retail_price, discounted_price, product_rating.",
                columns=[ColumnInfo("retail_price", "numeric", True), ColumnInfo("discounted_price", "numeric", True)],
            ),
        }

    rag = SchemaRAG(catalog=_StubCatalog())  # type: ignore[arg-type]
    rag.build_index(_StubCatalog.tables)

    assert rag.retrieve("Virat Kohli IPL strike rate in death overs", top_k=1)[0].table_name == "cricket.deliveries"
    assert rag.retrieve("Indiranagar restaurants with online order", top_k=1)[0].table_name == "zomato.restaurants"
    assert rag.retrieve("Flipkart products with highest discount price", top_k=1)[0].table_name == "flipkart.products"


def test_extract_candidate_phrases_finds_entities() -> None:
    phrases = extract_candidate_phrases("Virat Kohli's strike rate in Koramangala 5th Block for Chennai Super Kings")
    joined = " | ".join(phrases).lower()
    assert "virat kohli" in joined or "kohli" in joined
    assert "koramangala" in joined
    assert "chennai super kings" in joined
