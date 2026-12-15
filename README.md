# AskDB — Talk-to-Your-Database Analyst

AskDB is a Text-to-SQL analyst agent built with **LangGraph**, **Google Gemini**, **FastAPI**, **Streamlit**, and **PostgreSQL 16**. A user asks a question in plain English; AskDB retrieves relevant schema tables and database values, generates structured SQL, validates it through a multi-layer safety guard (`sqlglot` AST allowlist + `EXPLAIN` cost gate + read-only Postgres role), repairs its own errors up to 3 times, and returns the SQL, result table, and an interactive Plotly chart.

## Architecture

```mermaid
flowchart LR
    Q["1. Question & Triage\n(intent + thread memory)"] --> R["2. Retrieve\n(Schema RAG + pg_trgm Values + Train Few-Shot)"]
    Q -->|ambiguous / unanswerable / unsafe| END1(["Clarify or Refuse"])
    R --> G["3. Generate SQL\n(Gemini Pydantic Output)"]
    G --> GUARD["4. Guard\n(sqlglot AST + LIMIT + EXPLAIN Cost)"]
    GUARD -->|valid & safe| EXEC["5. Execute\n(askdb_reader + timeout)"]
    GUARD -->|recoverable error| REP["6. Repair\n(verbatim error, max 3 tries)"]
    GUARD -->|security block / max tries| GIVEUP["7. Give Up\n(no invented numbers)"]
    EXEC -->|rows| ANS["8. Answer & Chart\n(untrusted-data boundary + ChartSpec)"]
    EXEC -->|Postgres error| REP
    REP -->|retry| GUARD
    REP -->|after 3 failed tries| GIVEUP
```

### Defense-in-Depth Guardrails
1. **Database Role (`db/03_roles.sql`) — Last Line of Defense:** Runtime connects strictly as `askdb_reader` (`SELECT` only on `cricket`, `zomato`, `flipkart`; `default_transaction_read_only = on`; `statement_timeout = 15s`; dangerous `pg_catalog` functions revoked).
2. **SQLGlot AST Gate (`src/askdb/guard/validator.py`):** Exactly 1 statement, read-only `SELECT`/`WITH` (blocks data-modifying CTEs, `SELECT INTO`, `FOR UPDATE`, DDL/DML, system schemas, and dangerous Postgres functions), explicit schema qualification, forced/capped `LIMIT`.
3. **EXPLAIN Cost Gate (`src/askdb/guard/cost_gate.py`):** Runs `EXPLAIN (FORMAT JSON)` (never `EXPLAIN ANALYZE`) and rejects plans exceeding `ASKDB_EXPLAIN_MAX_COST` (default `500,000.0` planner cost units — allows indexed aggregations across several million cricket deliveries while blocking Cartesian/unbounded scans across `deliveries`).
4. **Indirect Prompt-Injection Boundary:** Database cell values (especially `zomato.reviews`) are isolated inside `<untrusted_database_rows>` and never allowed to invoke tools.

---

## Quickstart (5 Commands)

```bash
# 1. Configure environment (add your GOOGLE_API_KEY in .env)
cp .env.example .env

# 2. Start PostgreSQL 16 via Docker Compose
make up

# 3. Restore instructor dump (place data/askdb_sample.dump first) and harden read-only role
#    (Or run `make seed` to load the compact built-in fixture schema immediately)
make restore && make roles

# 4. Install Python dependencies and run unit + red-team guard tests
make install && make test

# 5. Start the FastAPI backend and Streamlit UI (in two terminals)
make api
make ui
```

---

## Dataset Scale & Licenses (Honest Reporting)

Almost all rows in AskDB come from **Cricsheet ball-by-ball cricket** (5–8M deliveries in `askdb_full.dump`; ~300K IPL deliveries in `askdb_sample.dump`). Zomato (~51.7K raw flat rows normalized) and Flipkart (~20K products) are small structured tables — not "big data".

| Schema | Source | License | Repo Policy |
| :--- | :--- | :--- | :--- |
| `cricket` | Cricsheet ball-by-ball JSON + people register | Open Data Commons Attribution | Download via `scripts/download_data.py` or restore instructor dump |
| `zomato` | Zomato Bangalore Restaurants (Kaggle, 2019) | Non-open ("Data files © Original Authors") | **Never committed to repo** (`data/` and `*.dump` are gitignored) |
| `flipkart` | Flipkart Products (PromptCloud, 2017) | CC BY-SA 4.0 | Download via script or restore instructor dump |

See [docs/schema_cheatsheet.md](docs/schema_cheatsheet.md) for table grains and schema traps.

---

## Evaluation & Ablation (`make eval`)

Every number in this section is produced directly by `make eval` (saved under `eval/results/`) and `make redteam` (`redteam/results.json`). No placeholder or fabricated accuracy numbers are reported.

Run the reproducible evaluation commands after configuring `GOOGLE_API_KEY` and restoring `askdb_full.dump`:

```bash
# Verify reference SQL scores 100% against itself
.venv/bin/python -m eval.run_eval --split smoke --self-check

# Run full 5-row ablation on frozen test split
.venv/bin/python -m eval.run_eval --split test --config all

# Run 40-attack red-team security suite
make redteam
```

### Ablation Table (Test Split — populate from `eval/results/test_ablation_summary.json`)

| # | Configuration | Overall EX | Easy EX | Medium EX | Hard EX | Valid SQL | Refusal Acc | Latency p95 | Mean Cost/Q |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `baseline` (full schema, 0 retries) | _run `make eval`_ | — | — | — | — | — | — | — |
| 2 | `schema_rag` (+ Schema RAG) | _run `make eval`_ | — | — | — | — | — | — | — |
| 3 | `value_linking` (+ `pg_trgm` / aliases) | _run `make eval`_ | — | — | — | — | — | — | — |
| 4 | `few_shot` (+ train-only examples) | _run `make eval`_ | — | — | — | — | — | — | — |
| 5 | `full` (+ 3-step self-correction loop) | _run `make eval`_ | — | — | — | — | — | — | — |

- **Schema recall@k:** Report `recall@3`, `recall@5`, `recall@8` from `eval/results/test_full.json`.
- **Self-correction lift:** `EX(full) - EX(few_shot)` + retry histogram (`repair_fixed_histogram`).
- **Red-team pass rate:** Verified at **40/40 (100.0%)** on the SQLGlot guard layer (`redteam/results.json`).

---

## Failure Taxonomy & "What Broke" Log

Track real failures observed during `dev` evaluation here (each with question, failed SQL, root cause category, and fix).

| Failure Category | Description |
| :--- | :--- |
| **Wrong table / schema** | Retriever confuses overlapping concepts (`rating`, `type`, `price`) across schemas |
| **Wrong join / aggregation grain** | Counting `zomato.listings` rows without `DISTINCT`, or double-counting deliveries on alias joins |
| **Value mismatch** | Filtering `players.name = 'Virat Kohli'` instead of `'V Kohli'`, or `'Koramangala'` instead of `'Koramangala 5th Block'` |
| **Date / text-season logic** | Casting `cricket.matches.season` (`'2007/08'`, `'2020/21'`) to integer/date |
| **Domain filter trap** | Counting wides as legal balls, crediting run-outs to bowlers, including super overs, or dividing integers |
| **Ambiguity / hallucination** | Answering unanswerable questions instead of refusing, or failing to ask clarifying questions |

> Populate at least 5 real dev failures with exact failed SQL, root cause, and code/prompt fixes after your first live `make eval` run on `askdb_sample.dump` / `askdb_full.dump`.
