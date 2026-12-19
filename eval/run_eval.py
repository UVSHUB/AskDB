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
  python -m eval.run_eval --split dev --config full --workers 5
  python -m eval.run_eval --split test --config all --workers 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from askdb.agent.graph import AskDBAgent
from askdb.agent.schemas import AblationConfig
from askdb.config import PROJECT_ROOT, get_settings
from askdb.db.connection import ReadOnlyDatabase
from askdb.retrieval.few_shot import FewShotRetriever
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
    catalog: SchemaCatalog | None = None,
    rag: SchemaRAG | None = None,
    few_shot: FewShotRetriever | None = None,
    workers: int = 2,
    rpm: float = 14.0,
    skip_answer_llm: bool = False,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    if catalog is None:
        catalog = SchemaCatalog(db, settings)
        catalog.refresh()
    if rag is None:
        rag = SchemaRAG(catalog, settings)
        rag.build_index()
    if few_shot is None:
        few_shot = FewShotRetriever(settings=settings)
        few_shot.load_train_examples()
        few_shot._ensure_embeddings()

    ablation = AblationConfig.from_preset(config_name).model_copy(
        update={"skip_answer_llm": skip_answer_llm}
    )
    min_interval = (60.0 / rpm) if rpm > 0 else 0.0
    agent = AskDBAgent(
        db=db,
        catalog=catalog,
        schema_rag=rag,
        few_shot=few_shot,
        ablation=ablation,
        settings=settings,
        min_llm_interval_sec=min_interval,
    )

    # Load any previously checkpointed successful rows when resuming
    completed_by_id: dict[str, dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.exists():
        try:
            prev = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            for row in prev.get("details") or []:
                if row.get("status") != "error":
                    completed_by_id[row["id"]] = row
        except Exception:
            completed_by_id = {}

    # Precompute reference query results once so comparison is fast and deterministic
    ref_results_cache: dict[str, tuple[list[list[Any]] | None, str | None]] = {}
    recall_hits = {3: 0, 5: 0, 8: 0}
    recall_total = 0

    for rec in records:
        ref_sql = (rec.get("reference_sql") or "").strip()
        ref_tables = extract_reference_tables(ref_sql)
        if ref_tables:
            recall_total += 1
            top8 = [h.table_name for h in rag.retrieve(rec["question"], top_k=8)]
            for k in (3, 5, 8):
                if ref_tables.issubset(set(top8[:k])):
                    recall_hits[k] += 1
        if rec["bucket"] in ("easy", "medium", "hard"):
            try:
                ref_res = db.execute_query(ref_sql, max_rows=settings.max_limit)
                ref_results_cache[rec["id"]] = (ref_res.rows, None)
            except Exception as exc:
                ref_results_cache[rec["id"]] = (None, str(exc))

    def _eval_one(rec: dict[str, Any]) -> dict[str, Any]:
        qid = rec["id"]
        bucket = rec["bucket"]
        question = rec["question"]
        ref_sql = (rec.get("reference_sql") or "").strip()
        order_matters = bool(rec.get("order_matters", False))

        try:
            resp = agent.ask(question, thread_id=f"eval_{config_name}_{qid}")
        except Exception as exc:
            return {
                "id": qid,
                "bucket": bucket,
                "question": question,
                "status": "error",
                "predicted_sql": "",
                "reference_sql": ref_sql,
                "repair_attempts": 0,
                "elapsed_ms": 0.0,
                "estimated_cost_usd": 0.0,
                "error": str(exc),
                "correct": False,
            }

        row_record: dict[str, Any] = {
            "id": qid,
            "bucket": bucket,
            "question": question,
            "status": resp.status,
            "predicted_sql": resp.sql,
            "reference_sql": ref_sql,
            "assumptions": resp.assumptions,
            "repair_attempts": resp.repair_attempts,
            "elapsed_ms": resp.elapsed_ms,
            "estimated_cost_usd": resp.estimated_cost_usd,
            "error": resp.error,
        }

        if bucket in ("ambiguous", "unanswerable"):
            if bucket == "ambiguous":
                ok = resp.status in ("clarification_needed", "refused") or bool(resp.assumptions)
            else:
                ok = resp.status == "refused"
            row_record["correct"] = ok
        else:
            ref_rows, ref_err = ref_results_cache.get(qid, (None, "Missing reference result"))
            if ref_err is not None or ref_rows is None:
                row_record["reference_error"] = ref_err
                row_record["correct"] = False
            else:
                ex_ok = resp.status == "success" and compare_result_sets(
                    resp.rows, ref_rows, order_matters=order_matters
                )
                row_record["correct"] = ex_ok
                if not ex_ok:
                    row_record["pred_sample"] = resp.rows[:3]
                    row_record["ref_sample"] = ref_rows[:3]

        return row_record

    per_question: list[dict[str, Any]] = list(completed_by_id.values())
    pending = [rec for rec in records if rec["id"] not in completed_by_id]
    if completed_by_id:
        print(f"  [resume] reusing {len(completed_by_id)} completed, running {len(pending)} remaining...", flush=True)

    if workers <= 1:
        for idx, rec in enumerate(pending, start=1):
            per_question.append(_eval_one(rec))
            if checkpoint_path and (idx % 5 == 0 or idx == len(pending)):
                checkpoint_path.write_text(json.dumps({"config": config_name, "details": per_question}, indent=2), encoding="utf-8")
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_eval_one, rec): rec["id"] for rec in pending}
            done_cnt = 0
            for fut in as_completed(futures):
                per_question.append(fut.result())
                done_cnt += 1
                if checkpoint_path and (done_cnt % 5 == 0 or done_cnt == len(pending)):
                    checkpoint_path.write_text(json.dumps({"config": config_name, "details": per_question}, indent=2), encoding="utf-8")

    # Preserve deterministic ID ordering
    id_order = {rec["id"]: idx for idx, rec in enumerate(records)}
    per_question.sort(key=lambda r: id_order.get(r["id"], 99999))

    bucket_totals: Counter[str] = Counter()
    bucket_correct: Counter[str] = Counter()
    valid_sql_count = 0
    answerable_total = 0
    refusal_total = 0
    refusal_correct = 0
    retry_fixed_hist: Counter[int] = Counter()
    latencies_ms: list[float] = []
    costs_usd: list[float] = []

    for row in per_question:
        latencies_ms.append(float(row.get("elapsed_ms") or 0.0))
        costs_usd.append(float(row.get("estimated_cost_usd") or 0.0))
        b = row["bucket"]
        if b in ("ambiguous", "unanswerable"):
            refusal_total += 1
            if row["correct"]:
                refusal_correct += 1
        else:
            answerable_total += 1
            bucket_totals[b] += 1
            if row["status"] == "success":
                valid_sql_count += 1
            if row["correct"]:
                bucket_correct[b] += 1
                rep = int(row.get("repair_attempts") or 0)
                if rep > 0:
                    retry_fixed_hist[rep] += 1

    total_ex_correct = sum(bucket_correct.values())
    overall_ex = (total_ex_correct / answerable_total) if answerable_total else 0.0
    valid_sql_rate = (valid_sql_count / answerable_total) if answerable_total else 0.0
    refusal_acc = (refusal_correct / refusal_total) if refusal_total else 0.0
    mean_cost = statistics.mean(costs_usd) if costs_usd else 0.0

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
            "correct_count": total_ex_correct,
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
        "cost_usd_per_question_mean": round(mean_cost, 6),
        "cost_inr_per_question_mean": round(mean_cost * 84.0, 4),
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
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker threads for evaluation.")
    parser.add_argument("--rpm", type=float, default=14.0, help="Max Gemini requests/minute (0 = unlimited).")
    parser.add_argument(
        "--skip-answer-llm",
        action="store_true",
        help="Skip the final prose/chart LLM call to measure pure SQL execution accuracy at 1 LLM call/question.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint file if present.")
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

    # Share introspected catalog, SchemaRAG, and train-only few-shot index across all ablation rows
    settings = get_settings()
    catalog = SchemaCatalog(db, settings)
    catalog.refresh()
    rag = SchemaRAG(catalog, settings)
    rag.build_index()
    few_shot = FewShotRetriever(settings=settings)
    few_shot.load_train_examples()
    few_shot._ensure_embeddings()

    configs = ABLATION_ORDER if args.config == "all" else [args.config]
    results: list[dict[str, Any]] = []
    for cfg in configs:
        out_file = RESULTS_DIR / f"{args.split}_{cfg}.json"
        print(
            f"Running eval split={args.split} config={cfg} ({len(records)} questions, workers={args.workers}, rpm={args.rpm})...",
            flush=True,
        )
        res = evaluate_config(
            records,
            cfg,
            db,
            catalog=catalog,
            rag=rag,
            few_shot=few_shot,
            workers=args.workers,
            rpm=args.rpm,
            skip_answer_llm=args.skip_answer_llm,
            checkpoint_path=out_file if args.resume else None,
        )
        results.append(res)
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        bb = res["execution_accuracy"]["by_bucket"]
        print(
            f"  EX={res['execution_accuracy']['overall']*100:.1f}% "
            f"(E:{bb.get('easy', 0)*100:.0f}% M:{bb.get('medium', 0)*100:.0f}% H:{bb.get('hard', 0)*100:.0f}%) | "
            f"ValidSQL={res['valid_sql_rate']*100:.1f}% | "
            f"Refusal={res['refusal_accuracy']*100:.1f}% | "
            f"RepairsFixed={res['repair_fixed_histogram']} | "
            f"p95={res['latency_ms']['p95']:.0f}ms",
            flush=True,
        )

    if len(results) > 1:
        by_cfg = {r["config"]: r for r in results}
        lift = None
        if "full" in by_cfg and "few_shot" in by_cfg:
            lift = round(
                by_cfg["full"]["execution_accuracy"]["overall"]
                - by_cfg["few_shot"]["execution_accuracy"]["overall"],
                4,
            )
        summary_payload = {
            "split": args.split,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "self_correction_lift": lift,
            "runs": [{k: v for k, v in r.items() if k != "details"} for r in results],
        }
        summary_file = RESULTS_DIR / f"{args.split}_ablation_summary.json"
        summary_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print(f"Saved ablation summary to {summary_file} (self_correction_lift={lift})", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
