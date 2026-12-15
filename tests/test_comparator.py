"""Unit tests for the Execution Accuracy (EX) result-set comparator."""

from __future__ import annotations

from decimal import Decimal

from eval.comparator import compare_result_sets


def test_multiset_ignores_row_order_when_order_does_not_matter() -> None:
    pred = [["Indiranagar", 12], ["BTM", 8]]
    ref = [["BTM", 8], ["Indiranagar", 12]]
    assert compare_result_sets(pred, ref, order_matters=False) is True
    assert compare_result_sets(pred, ref, order_matters=True) is False


def test_float_tolerance_and_decimal_normalization() -> None:
    pred = [["V Kohli", 152.38091]]
    ref = [["V Kohli", Decimal("152.38095")]]
    assert compare_result_sets(pred, ref, order_matters=True) is True

    pred_far = [["V Kohli", 152.40]]
    assert compare_result_sets(pred_far, ref, order_matters=True) is False


def test_multiset_handles_duplicate_rows_strictly() -> None:
    pred = [["A", 1], ["A", 1]]
    ref = [["A", 1], ["B", 1]]
    assert compare_result_sets(pred, ref, order_matters=False) is False


def test_null_and_empty_result_sets() -> None:
    assert compare_result_sets([], [], order_matters=False) is True
    assert compare_result_sets([[None, 0]], [[None, 0.0]], order_matters=True) is True
    assert compare_result_sets([[None]], [[""]], order_matters=True) is False


def test_different_arity_or_row_count_fails() -> None:
    assert compare_result_sets([[1, 2]], [[1]], order_matters=False) is False
    assert compare_result_sets([[1]], [[1], [2]], order_matters=False) is False
