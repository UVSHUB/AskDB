"""Centralized typed configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Gemini API
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    llm_model: str = Field(default="gemini-3.5-flash-lite", alias="ASKDB_LLM_MODEL")
    fallback_llm_models_raw: str = Field(
        default="gemini-3.1-flash-lite,gemini-3.7-flash,gemini-3.5-flash-lite",
        alias="ASKDB_FALLBACK_LLM_MODELS",
    )
    embedding_model: str = Field(default="gemini-embedding-001", alias="ASKDB_EMBEDDING_MODEL")
    llm_temperature: float = Field(default=0.0, alias="ASKDB_LLM_TEMPERATURE")
    use_vertexai: bool = Field(default=False, alias="ASKDB_USE_VERTEXAI")

    # PostgreSQL (read-only runtime connection — used by the AskDB agent)
    readonly_dsn: str = Field(
        default="postgresql://askdb_reader:askdb_reader_dev@localhost:5433/askdb",
        alias="ASKDB_READONLY_DSN",
    )
    # Admin connection — used ONLY by the explicit UI dataset uploader (never by the LLM agent)
    admin_dsn: str = Field(
        default="postgresql://postgres:askdb_admin_dev@localhost:5433/askdb",
        alias="ASKDB_ADMIN_DSN",
    )

    # Neo4j (Graph Text-to-Cypher engine)
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="askdb_neo4j_dev", alias="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", alias="NEO4J_DATABASE")
    neo4j_max_estimated_rows: float = Field(default=500_000.0, alias="ASKDB_NEO4J_MAX_ESTIMATED_ROWS")

    # Guardrails
    allowed_schemas_raw: str = Field(
        default="cricket,zomato,flipkart,uploads",
        alias="ASKDB_ALLOWED_SCHEMAS",
    )
    default_limit: int = Field(default=200, alias="ASKDB_DEFAULT_LIMIT")
    max_limit: int = Field(default=1000, alias="ASKDB_MAX_LIMIT")
    explain_max_cost: float = Field(default=500_000.0, alias="ASKDB_EXPLAIN_MAX_COST")
    statement_timeout_ms: int = Field(default=15_000, alias="ASKDB_STATEMENT_TIMEOUT_MS")
    max_repair_attempts: int = Field(default=3, alias="ASKDB_MAX_REPAIR_ATTEMPTS")

    # Retrieval
    schema_top_k: int = Field(default=8, alias="ASKDB_SCHEMA_TOP_K")
    fewshot_top_k: int = Field(default=3, alias="ASKDB_FEWSHOT_TOP_K")
    value_top_k: int = Field(default=5, alias="ASKDB_VALUE_TOP_K")

    # API & UI
    api_host: str = Field(default="127.0.0.1", alias="ASKDB_API_HOST")
    api_port: int = Field(default=8008, alias="ASKDB_API_PORT")
    api_url: str = Field(default="http://127.0.0.1:8008", alias="ASKDB_API_URL")

    # Pricing estimates (USD per 1M tokens for Gemini 2.5 Flash) for eval cost tracking
    input_cost_per_1m_usd: float = Field(default=0.15, alias="ASKDB_INPUT_COST_PER_1M_USD")
    output_cost_per_1m_usd: float = Field(default=0.60, alias="ASKDB_OUTPUT_COST_PER_1M_USD")

    @field_validator("max_repair_attempts")
    @classmethod
    def _cap_repairs(cls, v: int) -> int:
        if v < 0 or v > 5:
            raise ValueError("max_repair_attempts must be between 0 and 5")
        return v

    @property
    def allowed_schemas(self) -> frozenset[str]:
        return frozenset(
            s.strip().lower() for s in self.allowed_schemas_raw.split(",") if s.strip()
        )

    @property
    def fallback_llm_models(self) -> list[str]:
        return [
            m.strip()
            for m in self.fallback_llm_models_raw.split(",")
            if m.strip() and m.strip() != self.llm_model
        ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
