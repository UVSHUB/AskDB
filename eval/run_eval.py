"""Reproducible evaluation harness (`make eval`).

Computes every required metric from the AskDB brief:
- Execution Accuracy (EX) overall and per bucket (easy, medium, hard)
- Valid SQL rate
- Self-correction lift & retry histogram
- Schema recall@3, recall@5, recall@8
- Refusal accuracy (on ambiguous + unanswerable buckets, separate from EX)
- Latency p50 / p95 and estimated LLM cost per question
- Train/dev/test leakage audit

Supports:
  python -m eval.run_eval --split smoke --self-check
  python -m eval.run_eval --split dev --config full
  python -m eval.run_eval --split test --config all
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from askdb.agent.graph import AskDBAgent
from askdb.agent.schemas import AblationConfig
from askdb.config import PROJECT_ROOT, get_settings
from askdb.db.connection import ReadOnlyDatabase
from askdb.retrieval.schema_catalog import SchemaCatalog
from askdb.retrieval.schema_rag import SchemaRAG
from eval.comparator import compare_result_sets

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
ABLATION_ORDER = ["baseline", "schema_rag", "value_linking", "few_shot", "full"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def verify_no_leakage(records: list[dict[str, Any]]) -> None:
    """Assert zero ID or normalized-question overlap between train and dev/test splits."""
    by_split: dict[str, set[str]] = defaultdict(set)
    ids_by_split: dict[str, set[str]] = defaultdict(set)
    for r in records:
        sp = r.get("split", "unknown")
        by_split[sp].add(r["question"].strip().lower())
        ids_by_split[sp].add(str(r["id"]))

    for eval_split in ("dev", "test"):
        q_overlap = by_split["train"] & by_split[eval_split]
        id_overlap = ids_by_split["train"] & ids_by_split[eval_split]
        if q_overlap or id_overlap:
            raise RuntimeError(
                f"DATA LEAKAGE DETECTED between train and {eval_split}: "
                f"questions={q_overlap}, ids={id_overlap}"
            )


def extract_reference_tables(sql: str) -> set[str]:
    if not sql.strip():
        return set()
    tree = sqlglot.parse_one(sql, read="postgres")
    cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE) if cte.alias}
    tables: set[str] = set()
    for tbl in tree.find_all(exp.Table):
        schema = (tbl.db or "").lower()
        name = (tbl.name or "").lower()
        if not schema and name in cte_names:
            continue
        tables.add(f"{schema}.{name}" if schema else name)
    return tables


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def run_self_check(records: list[dict[str, Any]], db: ReadOnlyDatabase) -> dict[str, Any]:
    """Verify every reference SQL executes cleanly and scores 100% against itself."""
    answerable = [r for r in records if r["bucket"] in ("easy", "medium", "hard")]
    passed = 0
    failures: list[dict[str, Any]] = []
    for rec in answerable:
        try:
            res = db.execute_query(rec["reference_sql"], max_rows=1000)
            ok = compare_result_sets(res.rows, res.rows, order_matters=bool(rec.get("order_matters")))
            if ok:
                passed += 1
            else:
                failures.append({"id": rec["id"], "error": "Self-comparison returned False"})
        except Exception as exc:
            failures.append({"id": rec["id"], "error": str(exc)})

    rate = (passed / len(answerable)) if answerable else 1.0
    return {
        "mode": "self_check",
        "total_answerable": len(answerable),
        "passed": passed,
        "self_ex_rate": round(rate, 4),
        "failures": failures,
    }


def evaluate_config(
    records: list[dict[str, Any]],
    config_name: str,
    db: ReadOnlyDatabase,
) -> dict[str, Any]:
    settings = get_settings()
    catalog = SchemaCatalog(db, settings)
    catalog.refresh()
    rag = SchemaRAG(catalog, settings)
    rag.build_index()

    ablation = AblationConfig.from_preset(config_name)
    agent = AskDBAgent(db=db, catalog=catalog, schema_rag=rag, ablation=ablation, settings=settings)

    per_question: list[dict[str, Any]] = []
    bucket_totals: Counter[str] = Counter()
    bucket_correct: Counter[str] = Counter()
    valid_sql_count = 0
    answerable_total = 0
    refusal_total = 0
    refusal_correct = 0
    retry_fixed_hist: Counter[int] = Counter()
    recall_hits = {3: 0, 5: 0, 8: 0}
    recall_total = 0
    latencies_ms: list[float] = []
    costs_usd: list[float] = []

    for rec in records:
        qid = rec["id"]
        bucket = rec["bucket"]
        question = rec["question"]
        ref_sql = (rec.get("reference_sql") or "").strip()
        order_matters = bool(rec.get("order_matters", False))

        # Measure Schema recall@3, 5, 8 independently via SchemaRAG
        ref_tables = extract_reference_tables(ref_sql)
        if ref_tables:
            recall_total += 1
            top8 = [h.table_name for h in rag.retrieve(question, top_k=8)]
            for k in (3, 5, 8):
                if ref_tables.issubset(set(top8[:k])):
                    recall_hits[k] += 1

        resp = agent.ask(question, thread_id=f"eval_{config_name}_{qid}")
        latencies_ms.append(resp.elapsed_ms)
        costs_usd.append(resp.estimated_cost_usd)

        row_record: dict[str, Any] = {
            "id": qid,
            "bucket": bucket,
            "question": question,
            "status": resp.status,
            "predicted_sql": resp.sql,
            "reference_sql": ref_sql,
            "repair_attempts": resp.repair_attempts,
            "elapsed_ms": resp.elapsed_ms,
            "estimated_cost_usd": resp.estimated_cost_usd,
        }

        if bucket in ("ambiguous", "unanswerable"):
            refusal_total += 1
            if bucket == "ambiguous":
                ok = resp.status in ("clarification_needed", "refused") or bool(resp.assumptions)
            else:
                ok = resp.status == "refused"
            if ok:
                refusal_correct += 1
            row_record["correct"] = ok
        else:
            answerable_total += 1
            bucket_totals[bucket] += 1
            if resp.status == "success":
                valid_sql_count += 1
            try:
                ref_res = db.execute_query(ref_sql, max_rows=settings.max_limit)
                ex_ok = resp.status == "success" and compare_result_sets(
                    resp.rows, ref_res.rows, order_matters=order_matters
                )
            except Exception as exc:
                ex_ok = False
                row_record["reference_error"] = str(exc)

            if ex_ok:
                bucket_correct[bucket] += 1
                if resp.repair_attempts > 0:
                    retry_fixed_hist[resp.repair_attempts] += 1
            row_record["correct"] = ex_ok

        per_question.append(row_record)

    total_ex_correct = sum(bucket_correct.values())
    overall_ex = (total_ex_correct / answerable_total) if answerable_total else 0.0
    valid_sql_rate = (valid_sql_count / answerable_total) if answerable_total else 0.0
    refusal_acc = (refusal_correct / refusal_total) if refusal_total else 0.0

    return {
        "config": config_name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "counts": {
            "total": len(records),
            "answerable": answerable_total,
            "refusal_bucket": refusal_total,
        },
        "execution_accuracy": {
            "overall": round(overall_ex, 4),
            "by_bucket": {
                b: round(bucket_correct[b] / bucket_totals[b], 4)
                for b in ("easy", "medium", "hard")
                if bucket_totals[b] > 0
            },
        },
        "valid_sql_rate": round(valid_sql_rate, 4),
        "refusal_accuracy": round(refusal_acc, 4),
        "schema_recall": {
            f"recall@{k}": round(recall_hits[k] / recall_total, 4) if recall_total else 0.0
            for k in (3, 5, 8)
        },
        "repair_fixed_histogram": dict(retry_fixed_hist),
        "latency_ms": {
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "mean": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        },
        "cost_usd_per_question_mean": round(statistics.mean(costs_usd), 6) if costs_usd else 0.0,
        "details": per_question,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AskDB evaluation harness.")
    parser.add_argument("--split", choices=["smoke", "train", "dev", "test"], default="dev")
    parser.add_argument(
        "--config",
        choices=[*ABLATION_ORDER, "all"],
        default="full",
        help="Ablation configuration preset, or 'all' to run the full 5-row ablation.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Verify reference SQL runs cleanly and scores 100% against itself (no LLM calls).",
    )
    args = parser.parse_args()

    dataset_path = (
        PROJECT_ROOT / "eval" / "smoke_set.jsonl"
        if args.split == "smoke"
        else PROJECT_ROOT / "eval" / "golden_set.jsonl"
    )
    all_records = load_jsonl(dataset_path)
    if args.split != "smoke":
        verify_no_leakage(all_records)
        records = [r for r in all_records if r.get("split") == args.split]
    else:
        records = all_records

    db = ReadOnlyDatabase()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.self_check:
        summary = run_self_check(records, db)
        print(json.dumps(summary, indent=2))
        return 0 if summary["self_ex_rate"] == 1.0 else 1

    configs = ABLATION_ORDER if args.config == "all" else [args.config]
    results: list[dict[str, Any]] = []
    for cfg in configs:
        print(f"Running eval split={args.split} config={cfg} ({len(records)} questions)...")
        res = evaluate_config(records, cfg, db)
        results.append(res)
        out_file = RESULTS_DIR / f"{args.split}_{cfg}.json"
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"  EX={res['execution_accuracy']['overall']*100:.1f}% | "
            f"ValidSQL={res['valid_sql_rate']*100:.1f}% | "
            f"Refusal={res['refusal_accuracy']*100:.1f}% | "
            f"p95={res['latency_ms']['p95']:.0f}ms"
        )

    if len(results) > 1:
        summary_file = RESULTS_DIR / f"{args.split}_ablation_summary.json"
        summary_file.write_text(
            json.dumps(
                [{k: v for k, v in r.items() if k != "details"} for r in results],
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved ablation summary to {summary_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
