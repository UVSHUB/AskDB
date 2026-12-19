"""Few-shot SQL example retriever — STRICTLY restricted to split == 'train'.

Prevents test-set leakage by asserting that no 'dev' or 'test' question is ever
indexed or returned as a few-shot example.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from askdb.config import PROJECT_ROOT, Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class FewShotExample:
    id: str
    question: str
    sql: str
    bucket: str
    split: str


class FewShotRetriever:
    """Retrieves similar solved examples strictly from the 'train' split."""

    def __init__(
        self,
        golden_path: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.golden_path = golden_path or (PROJECT_ROOT / "eval" / "golden_set.jsonl")
        self.settings = settings or get_settings()
        self._examples: list[FewShotExample] = []
        self._embeddings: np.ndarray | None = None
        self._embedder = None

    def load_train_examples(self, examples: list[FewShotExample] | None = None) -> list[FewShotExample]:
        loaded: list[FewShotExample] = []
        if examples is not None:
            for ex in examples:
                if ex.split != "train":
                    raise RuntimeError(
                        f"Test-set leakage blocked: attempted to index non-train example '{ex.id}' (split='{ex.split}')."
                    )
                if ex.sql:
                    loaded.append(ex)
        elif self.golden_path.exists():
            with self.golden_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    # STRICT leakage guard: ONLY train split with executable reference SQL
                    if record.get("split") != "train":
                        continue
                    ref_sql = (record.get("reference_sql") or "").strip()
                    if not ref_sql:
                        continue
                    loaded.append(
                        FewShotExample(
                            id=str(record["id"]),
                            question=str(record["question"]),
                            sql=ref_sql,
                            bucket=str(record.get("bucket", "unknown")),
                            split="train",
                        )
                    )

        # Defense-in-depth invariant check
        assert all(ex.split == "train" for ex in loaded), "Non-train example leaked into few-shot pool!"
        self._examples = loaded
        self._embeddings = None
        return self._examples

    def _ensure_embeddings(self) -> None:
        if self._embeddings is not None or not self._examples or not self.settings.google_api_key:
            return
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self._embedder = GoogleGenerativeAIEmbeddings(
                model=self.settings.embedding_model,
                google_api_key=self.settings.google_api_key,
                vertexai=self.settings.use_vertexai,
            )
            questions = [e.question for e in self._examples]
            cache_key = hashlib.sha256(
                f"{self.settings.embedding_model}\n".join(questions).encode("utf-8")
            ).hexdigest()[:16]
            cache_file = PROJECT_ROOT / ".cache" / f"fewshot_emb_{cache_key}.npy"
            if cache_file.exists():
                try:
                    loaded = np.load(cache_file)
                    if loaded.shape[0] == len(questions):
                        self._embeddings = loaded
                        return
                except Exception:
                    pass
            vecs = self._embedder.embed_documents(questions)
            arr = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._embeddings = arr / norms
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, self._embeddings)
        except Exception:
            self._embeddings = None

    def retrieve(self, question: str, top_k: int | None = None) -> list[FewShotExample]:
        if not self._examples:
            self.load_train_examples()
        if not self._examples:
            return []

        k = top_k if top_k is not None else self.settings.fewshot_top_k
        self._ensure_embeddings()

        if self._embeddings is not None and self._embedder is not None:
            try:
                q_vec = np.asarray(self._embedder.embed_query(question), dtype=np.float32)
                q_norm = np.linalg.norm(q_vec)
                if q_norm > 0:
                    q_vec = q_vec / q_norm
                sims = self._embeddings @ q_vec
                order = np.argsort(-sims)[:k]
                return [self._examples[int(i)] for i in order]
            except Exception:
                pass

        # Lexical cosine fallback
        q_counts = Counter(_TOKEN_RE.findall(question.lower()))
        q_norm = sum(v * v for v in q_counts.values()) ** 0.5 or 1.0
        scored: list[tuple[float, FewShotExample]] = []
        for ex in self._examples:
            e_counts = Counter(_TOKEN_RE.findall(ex.question.lower()))
            e_norm = sum(v * v for v in e_counts.values()) ** 0.5 or 1.0
            dot = sum(q_counts[t] * e_counts[t] for t in q_counts if t in e_counts)
            scored.append((dot / (q_norm * e_norm), ex))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ex for _, ex in scored[:k]]

    @staticmethod
    def format_for_prompt(examples: list[FewShotExample]) -> str:
        if not examples:
            return ""
        blocks = ["Verified reference examples (from train split only):"]
        for i, ex in enumerate(examples, start=1):
            blocks.append(f"Example {i}:\nQ: {ex.question}\nSQL:\n{ex.sql}")
        return "\n\n".join(blocks)
