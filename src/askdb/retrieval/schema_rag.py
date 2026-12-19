"""Schema RAG retriever with Gemini embeddings + lexical hybrid scoring.

Supports computing Schema recall@k (k=3, 5, 8) for the evaluation harness.
Falls back cleanly to lexical TF-IDF / token overlap when running offline without
GOOGLE_API_KEY so unit tests and offline checks always work.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from askdb.config import PROJECT_ROOT, Settings, get_settings
from askdb.retrieval.schema_catalog import SchemaCatalog, TableInfo

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Domain hint boosts so ambiguous words like "rating", "type", "price" disambiguate cleanly
_SCHEMA_HINTS: dict[str, set[str]] = {
    "cricket": {
        "ipl", "odi", "test", "t20", "t20i", "match", "matches", "innings", "over", "overs",
        "powerplay", "death", "batsman", "batter", "bowler", "wicket", "wickets", "runs",
        "strike", "economy", "sixes", "fours", "wide", "wides", "noball", "ball", "balls",
        "delivery", "deliveries", "season", "toss", "venue", "stadium", "kohli", "dhoni",
        "csk", "rcb", "mi", "super", "dls", "cricket",
    },
    "zomato": {
        "zomato", "restaurant", "restaurants", "locality", "localities", "cuisine", "cuisines",
        "bangalore", "bengaluru", "koramangala", "indiranagar", "btm", "buffet", "dine",
        "delivery", "online", "order", "table", "book", "cost", "votes", "dish", "dishes",
        "menu", "review", "reviews", "cafe", "north", "south", "indian", "chinese", "food",
    },
    "flipkart": {
        "flipkart", "product", "products", "brand", "brands", "category", "categories",
        "discount", "discounted", "retail", "price", "prices", "spec", "specs", "specification",
        "clothing", "electronics", "mobile", "mobiles", "shirt", "fabric", "ram", "laptop",
        "catalogue", "catalog", "ecommerce", "sku",
    },
}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class RetrievedTable:
    table_name: str
    score: float


class SchemaRAG:
    """Retrieves top-k relevant tables from SchemaCatalog using hybrid semantic + lexical search."""

    def __init__(self, catalog: SchemaCatalog, settings: Settings | None = None) -> None:
        self.catalog = catalog
        self.settings = settings or get_settings()
        self._table_names: list[str] = []
        self._embeddings: np.ndarray | None = None
        self._doc_tokens: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is not None:
            return self._embedder
        if not self.settings.google_api_key:
            return None
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self._embedder = GoogleGenerativeAIEmbeddings(
                model=self.settings.embedding_model,
                google_api_key=self.settings.google_api_key,
                vertexai=self.settings.use_vertexai,
            )
            return self._embedder
        except Exception:
            return None

    def build_index(self, tables: dict[str, TableInfo] | None = None) -> None:
        table_map = tables if tables is not None else self.catalog.tables
        self._table_names = list(table_map.keys())
        docs = [table_map[name].to_embedding_text() for name in self._table_names]

        # Lexical index (IDF + term frequencies)
        self._doc_tokens = [Counter(_tokenize(doc)) for doc in docs]
        df: Counter[str] = Counter()
        for counts in self._doc_tokens:
            for tok in counts:
                df[tok] += 1
        n_docs = max(len(docs), 1)
        self._idf = {
            tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for tok, freq in df.items()
        }

        # Dense Gemini embeddings (cached on disk by content hash to speed up restarts/ablations)
        embedder = self._get_embedder()
        if embedder is not None and docs:
            cache_key = hashlib.sha256(
                f"{self.settings.embedding_model}\n".join(docs).encode("utf-8")
            ).hexdigest()[:16]
            cache_file = PROJECT_ROOT / ".cache" / f"schema_emb_{cache_key}.npy"
            if cache_file.exists():
                try:
                    loaded = np.load(cache_file)
                    if loaded.shape[0] == len(docs):
                        self._embeddings = loaded
                        return
                except Exception:
                    pass
            try:
                vecs = embedder.embed_documents(docs)
                arr = np.asarray(vecs, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._embeddings = arr / norms
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_file, self._embeddings)
            except Exception:
                self._embeddings = None

    def _lexical_scores(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        q_set = set(q_tokens)
        scores = np.zeros(len(self._table_names), dtype=np.float32)
        if not q_tokens:
            return scores

        for idx, (name, doc_counts) in enumerate(zip(self._table_names, self._doc_tokens)):
            doc_len = sum(doc_counts.values()) or 1
            score = 0.0
            for tok in q_set:
                if tok in doc_counts:
                    tf = doc_counts[tok] / doc_len
                    score += tf * self._idf.get(tok, 1.0)

            # Schema domain hint boost
            schema = name.split(".", 1)[0]
            hint_overlap = len(q_set & _SCHEMA_HINTS.get(schema, set()))
            score += 0.12 * min(hint_overlap, 4)

            # Direct table name match boost
            short_table = name.split(".", 1)[-1]
            if short_table in q_set or short_table.rstrip("s") in q_set:
                score += 0.35

            scores[idx] = score

        max_s = float(scores.max()) if len(scores) else 0.0
        if max_s > 0:
            scores = scores / max_s
        return scores

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedTable]:
        if not self._table_names:
            self.build_index()
        if not self._table_names:
            return []

        k = top_k if top_k is not None else self.settings.schema_top_k
        lex = self._lexical_scores(query)

        final_scores = lex
        embedder = self._get_embedder()
        if embedder is not None and self._embeddings is not None:
            try:
                q_vec = np.asarray(embedder.embed_query(query), dtype=np.float32)
                q_norm = np.linalg.norm(q_vec)
                if q_norm > 0:
                    q_vec = q_vec / q_norm
                sem = self._embeddings @ q_vec
                # Normalize semantic scores to [0, 1] and combine 65% semantic + 35% lexical
                sem_norm = (sem - sem.min()) / (sem.max() - sem.min() + 1e-8)
                final_scores = 0.65 * sem_norm + 0.35 * lex
            except Exception:
                final_scores = lex

        order = np.argsort(-final_scores)[:k]
        return [
            RetrievedTable(table_name=self._table_names[int(i)], score=round(float(final_scores[int(i)]), 4))
            for i in order
        ]
