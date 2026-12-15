"""Value Linking via PostgreSQL pg_trgm + player_aliases lookup.

Resolves partial, colloquial, or misspelled user terms into exact database literals:
  - "Kohli" / "Virat Kohli" -> cricket.players.name = 'V Kohli' (via player_aliases)
  - "Koramangala"           -> zomato.localities.name = 'Koramangala 5th Block', ...
  - "Chennai Super Kings"   -> cricket.teams.name = 'Chennai Super Kings'
  - "North Indian"          -> zomato.cuisines.name = 'North Indian'
  - "Fabindia"              -> flipkart.brands.name = 'Fabindia'
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from psycopg.rows import dict_row

from askdb.config import Settings, get_settings
from askdb.db.connection import ReadOnlyDatabase
from askdb.retrieval.schema_catalog import SchemaCatalog

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "for", "to", "by", "with", "and", "or",
        "is", "are", "was", "were", "how", "many", "much", "what", "which", "who",
        "top", "best", "most", "least", "highest", "lowest", "average", "avg", "sum",
        "count", "total", "per", "each", "all", "from", "between", "over", "overs",
        "season", "seasons", "matches", "match", "runs", "strike", "rate", "economy",
        "bowlers", "batsman", "batsmen", "batter", "players", "player", "team", "teams",
        "restaurant", "restaurants", "locality", "localities", "cuisine", "cuisines",
        "cost", "two", "rating", "votes", "online", "orders", "product", "products",
        "brand", "brands", "category", "categories", "discount", "price", "prices",
        "give", "show", "find", "list", "among", "minimum", "legal", "balls", "ball",
        "across", "year", "years", "month", "than", "more", "less", "at", "have",
    }
)


@dataclass(frozen=True)
class LinkedValue:
    entity_mention: str
    table: str
    column: str
    matched_value: str
    canonical_hint: str = ""
    similarity: float = 1.0


def extract_candidate_phrases(question: str) -> list[str]:
    """Extract plausible entity mentions (capitalized spans + non-stopword n-grams)."""
    phrases: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        cleaned = p.strip(" ?.,!\"'()[]{}:;")
        if len(cleaned) < 2:
            return
        low = cleaned.lower()
        if low in _STOPWORDS or low in seen or low.isdigit():
            return
        seen.add(low)
        phrases.append(cleaned)

    # 1. Quoted substrings (e.g., "V Kohli", 'Koramangala')
    for m in re.findall(r"['\"]([^'\"]{2,50})['\"]", question):
        _add(m)

    # 2. Multi-word capitalized phrases (e.g., "Virat Kohli", "Chennai Super Kings", "North Indian")
    for m in re.findall(r"\b[A-Z][a-zA-Z0-9&'-]*(?:\s+[A-Z0-9][a-zA-Z0-9&'-]*){0,3}\b", question):
        tokens = [t for t in m.split() if t.lower() not in _STOPWORDS]
        if tokens:
            _add(" ".join(tokens))

    # 3. Individual content tokens (catches lowercase misspelled queries like "kohli", "indranagar")
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", question)
    for w in words:
        _add(w)
    # Also bigrams of non-stopword words
    content_words = [w for w in words if w.lower() not in _STOPWORDS]
    for i in range(len(content_words) - 1):
        _add(f"{content_words[i]} {content_words[i + 1]}")

    return phrases[:12]


# Candidate (table, column) targets probed when present in the live schema
_VALUE_TARGETS: list[tuple[str, str]] = [
    ("cricket.teams", "name"),
    ("cricket.venues", "name"),
    ("cricket.players", "name"),
    ("zomato.localities", "name"),
    ("zomato.cuisines", "name"),
    ("zomato.restaurants", "name"),
    ("zomato.listings", "listing_type"),
    ("flipkart.brands", "name"),
    ("flipkart.categories", "name"),
    ("flipkart.product_specs", "spec_key"),
]


class ValueLinker:
    """Resolves entity mentions against Postgres using pg_trgm + cricket.player_aliases."""

    def __init__(
        self,
        db: ReadOnlyDatabase,
        catalog: SchemaCatalog,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.catalog = catalog
        self.settings = settings or get_settings()

    def link(
        self,
        question: str,
        candidate_tables: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[LinkedValue]:
        phrases = extract_candidate_phrases(question)
        if not phrases:
            return []

        limit_k = top_k if top_k is not None else self.settings.value_top_k
        allowed_schemas = None
        if candidate_tables:
            allowed_schemas = {t.split(".", 1)[0] for t in candidate_tables}

        matches: list[LinkedValue] = []
        seen_keys: set[tuple[str, str, str]] = set()

        with self.db.connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                # 1. Special alias resolution for cricket players (e.g. "Virat Kohli" -> "V Kohli")
                if (
                    (allowed_schemas is None or "cricket" in allowed_schemas)
                    and self.catalog.has_table("cricket.player_aliases")
                    and self.catalog.has_table("cricket.players")
                ):
                    alias_col = (
                        "alias"
                        if self.catalog.has_column("cricket.player_aliases", "alias")
                        else "alias_name"
                    )
                    if self.catalog.has_column("cricket.player_aliases", alias_col):
                        for phrase in phrases:
                            try:
                                cur.execute(
                                    f"""
                                    SELECT
                                        pa.{alias_col} AS alias_val,
                                        p.name AS canonical_name,
                                        p.player_id,
                                        GREATEST(
                                            similarity(pa.{alias_col}, %s),
                                            similarity(p.name, %s)
                                        ) AS sim
                                    FROM cricket.player_aliases pa
                                    JOIN cricket.players p ON p.player_id = pa.player_id
                                    WHERE pa.{alias_col} ILIKE %s
                                       OR p.name ILIKE %s
                                       OR similarity(pa.{alias_col}, %s) >= 0.38
                                    ORDER BY sim DESC
                                    LIMIT 3
                                    """,
                                    (phrase, phrase, f"%{phrase}%", f"%{phrase}%", phrase),
                                )
                                for row in cur.fetchall():
                                    key = ("cricket.players", "name", str(row["canonical_name"]))
                                    if key in seen_keys:
                                        continue
                                    seen_keys.add(key)
                                    matches.append(
                                        LinkedValue(
                                            entity_mention=phrase,
                                            table="cricket.players",
                                            column="name",
                                            matched_value=str(row["canonical_name"]),
                                            canonical_hint=f"alias '{row['alias_val']}' -> player_id='{row['player_id']}'",
                                            similarity=round(float(row["sim"] or 0.5), 3),
                                        )
                                    )
                            except Exception:
                                conn.rollback()

                # 2. General pg_trgm + ILIKE matching across entity dimension tables
                for table_fqn, col_name in _VALUE_TARGETS:
                    schema_name = table_fqn.split(".", 1)[0]
                    if allowed_schemas is not None and schema_name not in allowed_schemas:
                        continue
                    if not self.catalog.has_column(table_fqn, col_name):
                        continue

                    schema_id, table_id = table_fqn.split(".", 1)
                    for phrase in phrases:
                        if len(phrase) < 3:
                            continue
                        try:
                            cur.execute(
                                f"""
                                SELECT DISTINCT
                                    "{col_name}" AS val,
                                    similarity("{col_name}", %s) AS sim
                                FROM "{schema_id}"."{table_id}"
                                WHERE "{col_name}" IS NOT NULL
                                  AND (
                                      "{col_name}" ILIKE %s
                                      OR similarity("{col_name}", %s) >= 0.42
                                  )
                                ORDER BY sim DESC
                                LIMIT 3
                                """,
                                (phrase, f"%{phrase}%", phrase),
                            )
                            for row in cur.fetchall():
                                val = str(row["val"])
                                key = (table_fqn, col_name, val)
                                if key in seen_keys:
                                    continue
                                seen_keys.add(key)
                                matches.append(
                                    LinkedValue(
                                        entity_mention=phrase,
                                        table=table_fqn,
                                        column=col_name,
                                        matched_value=val,
                                        similarity=round(float(row["sim"] or 0.5), 3),
                                    )
                                )
                        except Exception:
                            conn.rollback()

        matches.sort(key=lambda m: m.similarity, reverse=True)
        return matches[:limit_k * 2]

    @staticmethod
    def format_for_prompt(linked: list[LinkedValue]) -> str:
        if not linked:
            return "(No entity values matched.)"
        lines = ["Matched database values (use these exact spellings in WHERE filters):"]
        for lv in linked:
            hint = f" ({lv.canonical_hint})" if lv.canonical_hint else ""
            lines.append(
                f"  - '{lv.entity_mention}' -> {lv.table}.{lv.column} = '{lv.matched_value}'{hint} [sim={lv.similarity:.2f}]"
            )
        return "\n".join(lines)
