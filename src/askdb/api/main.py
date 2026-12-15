"""FastAPI backend for AskDB with typed Pydantic endpoints and SSE streaming."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from askdb.agent.graph import AskDBAgent
from askdb.agent.schemas import AblationConfig, AgentResponse
from askdb.config import get_settings
from askdb.db.connection import ReadOnlyDatabase
from askdb.db.uploader import (
    delete_uploaded_table,
    list_uploaded_tables,
    parse_uploaded_file,
    upload_dataframe,
)
from askdb.retrieval.schema_catalog import SchemaCatalog

app = FastAPI(
    title="AskDB — Talk-to-Your-Database Analyst",
    version="0.1.0",
    description="LangGraph Text-to-SQL service with SQLGlot + EXPLAIN guardrails and read-only Postgres execution.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, description="Conversation thread ID for follow-up questions.")
    config: str = Field(
        default="full",
        description="Ablation preset: baseline | schema_rag | value_linking | few_shot | full",
    )
    answer_broad_with_assumptions: bool = Field(
        default=True,
        description="When True, broad/ambiguous DB questions are answered immediately with explicit stated assumptions.",
    )
    allow_general_fallback: bool = Field(
        default=False,
        description="When True, non-DB general questions are answered by Gemini with a clear non-DB disclaimer.",
    )


class HealthResponse(BaseModel):
    status: str
    database: dict[str, Any]
    llm_model: str
    allowed_schemas: list[str]


@lru_cache(maxsize=16)
def get_agent(
    config_name: str = "full",
    answer_broad_with_assumptions: bool = True,
    allow_general_fallback: bool = False,
) -> AskDBAgent:
    ablation = AblationConfig.from_preset(config_name).model_copy(
        update={
            "answer_broad_with_assumptions": answer_broad_with_assumptions,
            "allow_general_fallback": allow_general_fallback,
        }
    )
    return AskDBAgent(ablation=ablation)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "AskDB — Talk-to-Your-Database Analyst",
        "status": "running",
        "ui": "http://localhost:8501",
        "docs": "/docs",
        "health": "/health",
        "schema": "/schema",
        "endpoints": ["GET /health", "GET /schema", "POST /ask", "POST /ask/stream"],
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    db = ReadOnlyDatabase(settings)
    try:
        db_info = db.health_check()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unreachable: {exc}") from exc

    return HealthResponse(
        status="ok",
        database=db_info,
        llm_model=settings.llm_model,
        allowed_schemas=sorted(settings.allowed_schemas),
    )


@app.get("/schema")
def get_schema() -> dict[str, Any]:
    settings = get_settings()
    db = ReadOnlyDatabase(settings)
    catalog = SchemaCatalog(db, settings)
    try:
        return {"schemas": catalog.summary_dict()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Schema introspection failed: {exc}") from exc


@app.post("/datasets/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    table_name: str = Form(""),
    description: str = Form(""),
) -> dict[str, Any]:
    """Upload a CSV, TSV, JSON, JSONL, or Excel file into the `uploads` schema."""
    filename = file.filename or "dataset.csv"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    target_name = table_name.strip() or filename.rsplit(".", 1)[0]
    try:
        df = parse_uploaded_file(filename, raw_bytes)
        summary = upload_dataframe(df, table_name=target_name, description=description)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset import failed: {exc}") from exc

    # Refresh cached agents so SchemaCatalog and SchemaRAG immediately index the new table
    get_agent.cache_clear()
    return {
        "status": "uploaded",
        "schema": summary.schema,
        "table": summary.table,
        "full_name": summary.full_name,
        "row_count": summary.row_count,
        "columns": summary.columns,
        "description": summary.description,
    }


@app.get("/datasets/uploads")
def get_uploaded_datasets() -> dict[str, Any]:
    try:
        return {"tables": list_uploaded_tables()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to list uploaded tables: {exc}") from exc


@app.delete("/datasets/uploads/{table_name}")
def remove_uploaded_dataset(table_name: str) -> dict[str, Any]:
    try:
        delete_uploaded_table(table_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete table: {exc}") from exc

    get_agent.cache_clear()
    return {"status": "deleted", "table": table_name}


@app.post("/ask", response_model=AgentResponse)
def ask(req: AskRequest) -> AgentResponse:
    try:
        agent = get_agent(
            req.config,
            answer_broad_with_assumptions=req.answer_broad_with_assumptions,
            allow_general_fallback=req.allow_general_fallback,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tid = req.thread_id or str(uuid.uuid4())
    try:
        return agent.ask(req.question, thread_id=tid)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Stream Server-Sent Events (SSE) for each LangGraph node, ending with the final AgentResponse."""
    try:
        agent = get_agent(
            req.config,
            answer_broad_with_assumptions=req.answer_broad_with_assumptions,
            allow_general_fallback=req.allow_general_fallback,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tid = req.thread_id or str(uuid.uuid4())

    def event_generator() -> Iterator[str]:
        try:
            for item in agent.stream_ask(req.question, thread_id=tid):
                event_type = item.get("event", "step")
                payload = json.dumps(item, default=str, ensure_ascii=False)
                yield f"event: {event_type}\ndata: {payload}\n\n"
        except Exception as exc:
            err_payload = json.dumps({"event": "error", "detail": str(exc)})
            yield f"event: error\ndata: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
