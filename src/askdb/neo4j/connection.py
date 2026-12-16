"""Read-only Neo4j execution layer and live graph schema introspection."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from neo4j import GraphDatabase, RoutingControl
from neo4j.graph import Node, Path, Relationship

from askdb.config import Settings, get_settings


@dataclass(frozen=True)
class GraphQueryResult:
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    elapsed_ms: float
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)


def _node_label_and_name(node: Node) -> dict[str, Any]:
    props = dict(node.items())
    labels = sorted(node.labels)
    display = (
        props.get("name")
        or props.get("product_name")
        or props.get("match_id")
        or props.get("player_id")
        or node.element_id
    )
    return {
        "id": str(node.element_id),
        "label": labels[0] if labels else "Node",
        "name": str(display),
        "props": {k: str(v) for k, v in props.items()},
    }


def _serialize_neo4j_value(
    val: Any,
    nodes_map: dict[str, dict[str, Any]],
    edges_list: list[dict[str, Any]],
    seen_edges: set[str],
) -> Any:
    if isinstance(val, Node):
        info = _node_label_and_name(val)
        nodes_map[info["id"]] = info
        return info["name"]
    if isinstance(val, Relationship):
        start_id = str(val.start_node.element_id) if val.start_node else ""
        end_id = str(val.end_node.element_id) if val.end_node else ""
        if val.start_node is not None:
            s_info = _node_label_and_name(val.start_node)
            nodes_map[s_info["id"]] = s_info
        if val.end_node is not None:
            e_info = _node_label_and_name(val.end_node)
            nodes_map[e_info["id"]] = e_info
        eid = str(val.element_id)
        if eid not in seen_edges and start_id and end_id:
            seen_edges.add(eid)
            edges_list.append(
                {
                    "source": start_id,
                    "target": end_id,
                    "type": val.type,
                    "props": {k: str(v) for k, v in val.items()},
                }
            )
        return val.type
    if isinstance(val, Path):
        parts: list[str] = []
        for n in val.nodes:
            info = _node_label_and_name(n)
            nodes_map[info["id"]] = info
            parts.append(info["name"])
        for rel in val.relationships:
            _serialize_neo4j_value(rel, nodes_map, edges_list, seen_edges)
        return " -> ".join(parts)
    if isinstance(val, list):
        return [_serialize_neo4j_value(x, nodes_map, edges_list, seen_edges) for x in val]
    if isinstance(val, dict):
        return {k: _serialize_neo4j_value(v, nodes_map, edges_list, seen_edges) for k, v in val.items()}
    return val


class ReadOnlyNeo4j:
    """Executes Cypher strictly inside read-only transactions (`RoutingControl.READ`)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._driver = None

    @property
    def driver(self):
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def health_check(self) -> dict[str, Any]:
        with self.driver.session(
            database=self.settings.neo4j_database,
            default_access_mode="READ",
        ) as session:
            rec = session.execute_read(
                lambda tx: tx.run(
                    "MATCH (n) WITH count(n) AS nodes "
                    "OPTIONAL MATCH ()-[r]->() "
                    "RETURN nodes, count(r) AS relationships"
                ).single()
            )
            return {
                "uri": self.settings.neo4j_uri,
                "database": self.settings.neo4j_database,
                "access_mode": "READ",
                "nodes": int(rec["nodes"]) if rec else 0,
                "relationships": int(rec["relationships"]) if rec else 0,
            }

    def execute_explain(self, cypher: str) -> Any:
        """Run EXPLAIN (never PROFILE) to inspect query plan without executing."""
        result = self.driver.execute_query(
            f"EXPLAIN {cypher}",
            database_=self.settings.neo4j_database,
            routing_=RoutingControl.READ,
        )
        return result.summary.plan

    def execute_query(self, cypher: str, max_rows: int = 1000) -> GraphQueryResult:
        """Run a validated Cypher query strictly inside a READ transaction."""
        start = time.perf_counter()
        nodes_map: dict[str, dict[str, Any]] = {}
        edges_list: list[dict[str, Any]] = []
        seen_edges: set[str] = set()

        def _run_read(tx):
            res = tx.run(cypher)
            keys = list(res.keys())
            out_rows: list[list[Any]] = []
            for idx, record in enumerate(res):
                if idx >= max_rows:
                    break
                out_rows.append(
                    [
                        _serialize_neo4j_value(record[k], nodes_map, edges_list, seen_edges)
                        for k in keys
                    ]
                )
            return keys, out_rows

        with self.driver.session(
            database=self.settings.neo4j_database,
            default_access_mode="READ",
        ) as session:
            columns, rows = session.execute_read(_run_read)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return GraphQueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            elapsed_ms=round(elapsed_ms, 2),
            nodes=list(nodes_map.values()),
            edges=edges_list,
        )

    def introspect_schema(self) -> dict[str, Any]:
        """Inspect live Neo4j node labels, properties, relationship patterns, and counts."""
        with self.driver.session(
            database=self.settings.neo4j_database,
            default_access_mode="READ",
        ) as session:
            node_props = session.execute_read(
                lambda tx: list(
                    tx.run(
                        """
                        MATCH (n)
                        UNWIND labels(n) AS label
                        WITH label, count(n) AS cnt, collect(keys(n))[0..25] AS key_lists
                        UNWIND key_lists AS kl
                        UNWIND kl AS k
                        RETURN label, cnt, collect(DISTINCT k) AS properties
                        ORDER BY label
                        """
                    )
                )
            )
            rel_patterns = session.execute_read(
                lambda tx: list(
                    tx.run(
                        """
                        MATCH (a)-[r]->(b)
                        WITH labels(a)[0] AS src, type(r) AS rel, labels(b)[0] AS dst,
                             count(r) AS cnt, collect(keys(r))[0..10] AS key_lists
                        RETURN src, rel, dst, cnt,
                               reduce(acc = [], kl IN key_lists | acc + [k IN kl WHERE NOT k IN acc]) AS properties
                        ORDER BY src, rel, dst
                        """
                    )
                )
            )

        nodes = [
            {
                "label": r["label"],
                "count": int(r["cnt"]),
                "properties": sorted(r["properties"] or []),
            }
            for r in node_props
        ]
        relationships = [
            {
                "pattern": f"(:{r['src']})-[:{r['rel']}]->(:{r['dst']})",
                "source": r["src"],
                "type": r["rel"],
                "target": r["dst"],
                "count": int(r["cnt"]),
                "properties": sorted(r["properties"] or []),
            }
            for r in rel_patterns
        ]
        return {"nodes": nodes, "relationships": relationships}

    def format_schema_prompt(self) -> str:
        schema = self.introspect_schema()
        lines = ["Node Labels & Properties:"]
        for n in schema["nodes"]:
            props = ", ".join(n["properties"])
            lines.append(f"  - (:{n['label']}) [{n['count']} nodes] properties: {{{props}}}")
        lines.append("\nRelationship Patterns & Properties:")
        for r in schema["relationships"]:
            props = f" {{{', '.join(r['properties'])}}}" if r["properties"] else ""
            lines.append(f"  - {r['pattern']}{props} [{r['count']} edges]")
        return "\n".join(lines)

    def link_values(self, phrases: list[str], limit: int = 8) -> list[dict[str, Any]]:
        """Match entity names/aliases against Neo4j nodes via case-insensitive CONTAINS."""
        if not phrases:
            return []
        matches: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        with self.driver.session(
            database=self.settings.neo4j_database,
            default_access_mode="READ",
        ) as session:
            for phrase in phrases[:8]:
                if len(phrase) < 3:
                    continue
                recs = session.execute_read(
                    lambda tx, p=phrase: list(
                        tx.run(
                            """
                            MATCH (n)
                            WHERE (n.name IS NOT NULL AND toLower(toString(n.name)) CONTAINS toLower($p))
                               OR (n.aliases IS NOT NULL AND any(a IN n.aliases WHERE toLower(a) CONTAINS toLower($p)))
                            RETURN labels(n)[0] AS label, n.name AS name, n.aliases AS aliases
                            LIMIT 4
                            """,
                            p=p,
                        )
                    )
                )
                for r in recs:
                    key = (str(r["label"]), str(r["name"]))
                    if key in seen:
                        continue
                    seen.add(key)
                    matches.append(
                        {
                            "mention": phrase,
                            "label": r["label"],
                            "name": r["name"],
                            "aliases": r["aliases"],
                        }
                    )
        return matches[:limit]
