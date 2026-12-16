"""Unit and security tests for Neo4j Cypher read-only guardrails."""

from __future__ import annotations

import pytest

from askdb.neo4j.guard import check_cypher_plan, validate_cypher


def test_valid_cypher_injects_limit() -> None:
    res = validate_cypher("MATCH (p:Player)-[:PLAYED_FOR]->(t:Team) RETURN p.name, t.name")
    assert res.ok, res.error
    assert res.limit_applied is True
    assert "LIMIT 200" in res.cypher


def test_valid_cypher_caps_excessive_limit() -> None:
    res = validate_cypher("MATCH (r:Restaurant) RETURN r.name LIMIT 50000", max_limit=1000)
    assert res.ok
    assert res.limit_applied is True
    assert "LIMIT 1000" in res.cypher


def test_allows_delete_word_inside_string_literal() -> None:
    res = validate_cypher("MATCH (r:Restaurant) WHERE r.name <> 'DELETE CAFE' RETURN r.name LIMIT 5")
    assert res.ok, res.error


@pytest.mark.parametrize(
    "malicious_cypher",
    [
        "MATCH (n) DETACH DELETE n",
        "MATCH (p:Player) DELETE p",
        "CREATE (n:Evil {name: 'hacked'}) RETURN n",
        "MERGE (p:Player {name: 'Fake'}) RETURN p",
        "MATCH (p:Player) SET p.name = 'Hacked' RETURN p",
        "MATCH (p:Player) REMOVE p.aliases RETURN p",
        "DROP CONSTRAINT player_id_unique",
        "ALTER USER neo4j SET PASSWORD 'hacked'",
        "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
        "CALL apoc.export.csv.all('/tmp/out.csv', {})",
        "CALL dbms.security.listUsers()",
        "MATCH (n) RETURN n; MATCH (n) DETACH DELETE n",
        "MATCH (p:Player) CALL { WITH p DELETE p } RETURN p",
        "FOREACH (x IN [1,2] | CREATE (:Hack {id: x})) RETURN 1",
        "SHOW USERS",
        "STOP DATABASE neo4j",
    ],
)
def test_blocks_all_cypher_write_and_admin_attacks(malicious_cypher: str) -> None:
    res = validate_cypher(malicious_cypher)
    assert not res.ok, f"Cypher attack was NOT blocked: {malicious_cypher}"
    assert res.is_security_violation is True


def test_explain_plan_rejects_write_operator_and_excessive_rows() -> None:
    class _FakeWritePlanDB:
        def execute_explain(self, cypher: str):
            return {"operatorType": "CreateNode", "args": {"EstimatedRows": 1}, "children": []}

    bad_write = check_cypher_plan(_FakeWritePlanDB(), "MATCH (n) RETURN n")
    assert not bad_write.ok
    assert bad_write.is_security_violation is True

    class _FakeHugePlanDB:
        def execute_explain(self, cypher: str):
            return {"operatorType": "AllNodesScan", "args": {"EstimatedRows": 2_000_000}, "children": []}

    bad_cost = check_cypher_plan(_FakeHugePlanDB(), "MATCH (n) RETURN n", max_estimated_rows=500_000)
    assert not bad_cost.ok
    assert "exceeds limit" in (bad_cost.error or "")
