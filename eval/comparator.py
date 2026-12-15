"""Execution Accuracy (EX) result-set comparator.

Spec (AskDB brief, page 8):
- Compare predicted vs reference result sets as multisets of rows.
- Row order matters ONLY when order_matters=True.
- Numeric floats compared within tolerance 1e-4 (handles Decimal/int/float uniformly).
- Column names are ignored.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any

FLOAT_TOL = 1e-4


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float, Decimal)) and not isinstance(val, bool)


def _normalize_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, str):
        return val.strip()
    return str(val)


def _cells_equal(a: Any, b: Any, tol: float = FLOAT_TOL) -> bool:
    na = _normalize_scalar(a)
    nb = _normalize_scalar(b)
    if na is None and nb is None:
        return True
    if na is None or nb is None:
        return False
    if _is_number(na) and _is_number(nb):
        if math.isnan(na) and math.isnan(nb):
            return True
        return abs(float(na) - float(nb)) <= tol
    return na == nb


def _rows_equal(row_a: Sequence[Any], row_b: Sequence[Any], tol: float = FLOAT_TOL) -> bool:
    if len(row_a) != len(row_b):
        return False
    return all(_cells_equal(ca, cb, tol=tol) for ca, cb in zip(row_a, row_b))


def _row_sort_key(row: Sequence[Any]) -> tuple[Any, ...]:
    """Deterministic coarse sort key for pairing multiset rows with float tolerance."""
    key_parts: list[Any] = []
    for cell in row:
        nc = _normalize_scalar(cell)
        if nc is None:
            key_parts.append((0, ""))
        elif isinstance(nc, bool):
            key_parts.append((1, int(nc)))
        elif _is_number(nc):
            # Round coarsely to bucket near-equal floats together before exact bipartite matching
            key_parts.append((2, round(float(nc), 3)))
        else:
            key_parts.append((3, str(nc)))
    return tuple(key_parts)


def compare_result_sets(
    predicted_rows: Sequence[Sequence[Any]],
    reference_rows: Sequence[Sequence[Any]],
    order_matters: bool = False,
    tol: float = FLOAT_TOL,
) -> bool:
    """Return True iff predicted_rows matches reference_rows under EX rules."""
    if len(predicted_rows) != len(reference_rows):
        return False
    if len(predicted_rows) == 0:
        return True

    # Check column arity
    if len(predicted_rows[0]) != len(reference_rows[0]):
        return False

    if order_matters:
        return all(
            _rows_equal(p_row, r_row, tol=tol)
            for p_row, r_row in zip(predicted_rows, reference_rows)
        )

    # Multiset comparison with float tolerance:
    # Fast path: sort by coarse key and check pairwise; if boundary rounding caused a mismatch,
    # fall back to greedy/exact unmatched search for small-to-medium result sets.
    pred_sorted = sorted(predicted_rows, key=_row_sort_key)
    ref_sorted = sorted(reference_rows, key=_row_sort_key)
    if all(_rows_equal(p, r, tol=tol) for p, r in zip(pred_sorted, ref_sorted)):
        return True

    # Exact multiset matching fallback (handles float rounding boundary cases like 1.00049 vs 1.00051)
    unmatched = list(reference_rows)
    for p_row in predicted_rows:
        found_idx = -1
        for idx, r_row in enumerate(unmatched):
            if _rows_equal(p_row, r_row, tol=tol):
                found_idx = idx
                break
        if found_idx == -1:
            return False
        unmatched.pop(found_idx)
    return len(unmatched) == 0
