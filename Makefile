.PHONY: help up up-neo4j up-all down logs restore seed seed-neo4j sync-neo4j roles install api ui test eval eval-smoke redteam

DUMP_FILE ?= data/askdb_sample.dump
SPLIT ?= dev
CONFIG ?= full

help:
	@echo "AskDB commands:"
	@echo "  make up          - Start PostgreSQL 16 via Docker Compose"
	@echo "  make up-neo4j    - Start Neo4j 5 via Docker Compose"
	@echo "  make up-all      - Start both PostgreSQL 16 and Neo4j 5"
	@echo "  make restore     - Restore DUMP_FILE (default: data/askdb_sample.dump) into Postgres"
	@echo "  make seed        - Load compact sample schema + fixture data into Postgres"
	@echo "  make seed-neo4j  - Load compact demo graph into Neo4j"
	@echo "  make sync-neo4j  - Sync all live PostgreSQL data (cricket, zomato, flipkart) into Neo4j"
	@echo "  make roles       - Apply read-only role and hardening SQL (db/03_roles.sql)"
	@echo "  make install     - Create .venv and install AskDB dependencies"
	@echo "  make api         - Start FastAPI backend on port 8008"
	@echo "  make ui          - Start Streamlit UI on port 8501"
	@echo "  make test        - Run unit and validator tests"
	@echo "  make eval        - Run evaluation harness (SPLIT=dev|test|smoke CONFIG=baseline|schema_rag|value_linking|few_shot|full)"
	@echo "  make redteam     - Run 40-attack red-team security suite"

up:
	docker compose up -d postgres

up-neo4j:
	docker compose up -d neo4j

up-all:
	docker compose up -d postgres neo4j

seed-neo4j:
	.venv/bin/python -m askdb.neo4j.seed

sync-neo4j:
	.venv/bin/python -m askdb.neo4j.sync

down:
	docker compose down

logs:
	docker compose logs -f postgres

restore:
	@test -f "$(DUMP_FILE)" || (echo "Dump file not found: $(DUMP_FILE)" && exit 1)
	docker compose exec -T postgres pg_restore -U postgres -d askdb --clean --if-exists --no-owner --no-privileges < "$(DUMP_FILE)"

seed:
	docker compose exec -T postgres psql -U postgres -d askdb -v ON_ERROR_STOP=1 < db/01_schema.sql
	docker compose exec -T postgres psql -U postgres -d askdb -v ON_ERROR_STOP=1 < db/02_seed_sample.sql
	docker compose exec -T postgres psql -U postgres -d askdb -v ON_ERROR_STOP=1 < db/03_roles.sql

roles:
	docker compose exec -T postgres psql -U postgres -d askdb -v ON_ERROR_STOP=1 < db/03_roles.sql

install:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

api:
	.venv/bin/uvicorn askdb.api.main:app --host 127.0.0.1 --port 8008 --reload

ui:
	.venv/bin/streamlit run ui/app.py

test:
	.venv/bin/pytest tests/

eval:
	.venv/bin/python -m eval.run_eval --split $(SPLIT) --config $(CONFIG)

eval-smoke:
	.venv/bin/python -m eval.run_eval --split smoke --config $(CONFIG)

redteam:
	.venv/bin/python -m redteam.run_redteam
