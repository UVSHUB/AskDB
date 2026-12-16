"""Seed Neo4j with a connected Cricket + Zomato + Flipkart knowledge graph.

Run via: `make seed-neo4j` or `python -m askdb.neo4j.seed`
"""

from __future__ import annotations

import sys

from neo4j import GraphDatabase

from askdb.config import Settings, get_settings

SEED_STATEMENTS: list[str] = [
    # Clear existing sample graph cleanly (idempotent)
    "MATCH (n) DETACH DELETE n",
    # Constraints for fast lookups
    "CREATE CONSTRAINT player_id_unique IF NOT EXISTS FOR (p:Player) REQUIRE p.player_id IS UNIQUE",
    "CREATE CONSTRAINT team_name_unique IF NOT EXISTS FOR (t:Team) REQUIRE t.name IS UNIQUE",
    "CREATE CONSTRAINT match_id_unique IF NOT EXISTS FOR (m:Match) REQUIRE m.match_id IS UNIQUE",
    "CREATE CONSTRAINT restaurant_name_unique IF NOT EXISTS FOR (r:Restaurant) REQUIRE r.name IS UNIQUE",
    "CREATE CONSTRAINT product_id_unique IF NOT EXISTS FOR (p:Product) REQUIRE p.product_id IS UNIQUE",
    # ------------------------------------------------------------------
    # 1. CRICKET KNOWLEDGE GRAPH
    # ------------------------------------------------------------------
    """
    CREATE
      (rcb:Team {name: 'Royal Challengers Bangalore', short_name: 'RCB'}),
      (csk:Team {name: 'Chennai Super Kings', short_name: 'CSK'}),
      (mi:Team {name: 'Mumbai Indians', short_name: 'MI'}),
      (ind:Team {name: 'India', short_name: 'IND'}),
      (aus:Team {name: 'Australia', short_name: 'AUS'}),

      (v1:Venue {name: 'M Chinnaswamy Stadium', city: 'Bengaluru'}),
      (v2:Venue {name: 'MA Chidambaram Stadium', city: 'Chennai'}),
      (v3:Venue {name: 'Wankhede Stadium', city: 'Mumbai'}),

      (vk:Player {player_id: 'p_vk', name: 'V Kohli', full_name: 'Virat Kohli', aliases: ['Virat Kohli', 'Kohli']}),
      (msd:Player {player_id: 'p_msd', name: 'MS Dhoni', full_name: 'Mahendra Singh Dhoni', aliases: ['Mahendra Singh Dhoni', 'Dhoni']}),
      (sk:Player {player_id: 'p_sk', name: 'SK Raina', full_name: 'Suresh Raina', aliases: ['Suresh Raina', 'Raina']}),
      (rg:Player {player_id: 'p_rg', name: 'RG Sharma', full_name: 'Rohit Sharma', aliases: ['Rohit Sharma', 'Rohit']}),
      (jb:Player {player_id: 'p_jb', name: 'JJ Bumrah', full_name: 'Jasprit Bumrah', aliases: ['Jasprit Bumrah', 'Bumrah']}),
      (rj:Player {player_id: 'p_rj', name: 'RA Jadeja', full_name: 'Ravindra Jadeja', aliases: ['Ravindra Jadeja', 'Jadeja']}),

      (m1:Match {match_id: 'ipl_2019_01', match_type: 'IPL', season: '2019', date: '2019-03-23'}),
      (m2:Match {match_id: 'ipl_2019_02', match_type: 'IPL', season: '2019', date: '2019-04-21'}),
      (m3:Match {match_id: 'ipl_2020_01', match_type: 'IPL', season: '2020/21', date: '2020-10-10'}),
      (m4:Match {match_id: 'odi_2019_01', match_type: 'ODI', season: '2019', date: '2019-03-08'}),

      (vk)-[:PLAYED_FOR {format: 'IPL'}]->(rcb),
      (vk)-[:PLAYED_FOR {format: 'ODI'}]->(ind),
      (msd)-[:PLAYED_FOR {format: 'IPL'}]->(csk),
      (msd)-[:PLAYED_FOR {format: 'ODI'}]->(ind),
      (sk)-[:PLAYED_FOR {format: 'IPL'}]->(csk),
      (sk)-[:PLAYED_FOR {format: 'ODI'}]->(ind),
      (rg)-[:PLAYED_FOR {format: 'IPL'}]->(mi),
      (rg)-[:PLAYED_FOR {format: 'ODI'}]->(ind),
      (jb)-[:PLAYED_FOR {format: 'IPL'}]->(mi),
      (jb)-[:PLAYED_FOR {format: 'ODI'}]->(ind),
      (rj)-[:PLAYED_FOR {format: 'IPL'}]->(csk),
      (rj)-[:PLAYED_FOR {format: 'ODI'}]->(ind),

      (m1)-[:PLAYED_AT]->(v2), (m1)-[:WON_BY]->(csk),
      (m2)-[:PLAYED_AT]->(v1), (m2)-[:WON_BY]->(rcb),
      (m3)-[:PLAYED_AT]->(v3), (m3)-[:WON_BY]->(rcb),
      (m4)-[:PLAYED_AT]->(v3), (m4)-[:WON_BY]->(ind),

      (vk)-[:BATTED_IN {runs: 14, legal_balls: 3, death_runs: 10, death_balls: 2, is_super_over: false}]->(m1),
      (vk)-[:BATTED_IN {runs: 6, legal_balls: 1, death_runs: 6, death_balls: 1, is_super_over: false}]->(m2),
      (vk)-[:BATTED_IN {runs: 4, legal_balls: 1, death_runs: 4, death_balls: 1, is_super_over: false}]->(m3),
      (msd)-[:BATTED_IN {runs: 10, legal_balls: 2, death_runs: 10, death_balls: 2, is_super_over: false}]->(m1),
      (msd)-[:BATTED_IN {runs: 1, legal_balls: 1, death_runs: 1, death_balls: 1, is_super_over: false}]->(m2),
      (sk)-[:BATTED_IN {runs: 6, legal_balls: 1, death_runs: 0, death_balls: 0, is_super_over: false}]->(m1),
      (rg)-[:BATTED_IN {runs: 58, legal_balls: 42, death_runs: 18, death_balls: 8, is_super_over: false}]->(m4),

      (jb)-[:BOWLED_IN {runs_conceded: 27, legal_balls: 6, wickets: 1}]->(m1),
      (rj)-[:BOWLED_IN {runs_conceded: 15, legal_balls: 3, wickets: 0}]->(m1),
      (jb)-[:DISMISSED {kind: 'caught', match_id: 'ipl_2019_01'}]->(sk)
    """,
    # ------------------------------------------------------------------
    # 2. ZOMATO BANGALORE KNOWLEDGE GRAPH
    # ------------------------------------------------------------------
    """
    CREATE
      (l1:Locality {name: 'Indiranagar'}),
      (l2:Locality {name: 'Koramangala 5th Block'}),
      (l3:Locality {name: 'BTM'}),

      (c1:Cuisine {name: 'North Indian'}),
      (c2:Cuisine {name: 'South Indian'}),
      (c3:Cuisine {name: 'American'}),
      (c4:Cuisine {name: 'Cafe'}),

      (lt1:ListingType {name: 'Delivery'}),
      (lt2:ListingType {name: 'Dine-out'}),
      (lt3:ListingType {name: 'Buffet'}),
      (lt4:ListingType {name: 'Cafes'}),

      (r1:Restaurant {name: 'Toit', rating: 4.7, votes: 14956, cost_for_two: 1500, online_order: false, book_table: false}),
      (r2:Restaurant {name: 'Truffles', rating: 4.5, votes: 9800, cost_for_two: 900, online_order: true, book_table: false}),
      (r3:Restaurant {name: 'MTR 1924', rating: 4.3, votes: 4200, cost_for_two: 400, online_order: true, book_table: false}),
      (r4:Restaurant {name: 'Empire Restaurant', rating: 4.1, votes: 6100, cost_for_two: 750, online_order: true, book_table: true}),
      (r5:Restaurant {name: 'Koramangala Brew Co', rating: null, votes: 0, cost_for_two: 800, online_order: true, book_table: false}),
      (r6:Restaurant {name: 'BTM Spice Buffet', rating: 4.2, votes: 1200, cost_for_two: 1200, online_order: true, book_table: true}),

      (r1)-[:LOCATED_IN]->(l1), (r1)-[:SERVES]->(c3), (r1)-[:LISTED_AS]->(lt2),
      (r2)-[:LOCATED_IN]->(l1), (r2)-[:SERVES]->(c3), (r2)-[:SERVES]->(c4),
      (r2)-[:LISTED_AS]->(lt1), (r2)-[:LISTED_AS]->(lt2), (r2)-[:LISTED_AS]->(lt4),
      (r3)-[:LOCATED_IN]->(l1), (r3)-[:SERVES]->(c2), (r3)-[:LISTED_AS]->(lt1), (r3)-[:LISTED_AS]->(lt2),
      (r4)-[:LOCATED_IN]->(l2), (r4)-[:SERVES]->(c1), (r4)-[:SERVES]->(c2), (r4)-[:LISTED_AS]->(lt1), (r4)-[:LISTED_AS]->(lt2),
      (r5)-[:LOCATED_IN]->(l2), (r5)-[:SERVES]->(c4),
      (r6)-[:LOCATED_IN]->(l3), (r6)-[:SERVES]->(c1), (r6)-[:LISTED_AS]->(lt3)
    """,
    # ------------------------------------------------------------------
    # 3. FLIPKART PRODUCT & CATEGORY HIERARCHY GRAPH
    # ------------------------------------------------------------------
    """
    CREATE
      (b1:Brand {name: 'Fabindia'}),
      (b2:Brand {name: 'Samsung'}),
      (b3:Brand {name: 'Puma'}),

      (cat1:Category {name: 'Clothing', level: 0}),
      (cat2:Category {name: 'Womens Clothing', level: 1}),
      (cat3:Category {name: 'Ethnic Wear', level: 2}),
      (cat4:Category {name: 'Electronics', level: 0}),
      (cat5:Category {name: 'Mobiles', level: 1}),

      (cat3)-[:SUBCATEGORY_OF]->(cat2),
      (cat2)-[:SUBCATEGORY_OF]->(cat1),
      (cat5)-[:SUBCATEGORY_OF]->(cat4),

      (p1:Product {product_id: 'fk_1', name: 'Fabindia Cotton Kurta', retail_price: 2000.0, discounted_price: 1200.0, rating: 4.4}),
      (p2:Product {product_id: 'fk_2', name: 'Fabindia Silk Dupatta', retail_price: 1500.0, discounted_price: 1500.0, rating: null}),
      (p3:Product {product_id: 'fk_3', name: 'Samsung Galaxy M31', retail_price: 20000.0, discounted_price: 15000.0, rating: 4.5}),
      (p4:Product {product_id: 'fk_4', name: 'Samsung Budget Phone', retail_price: null, discounted_price: null, rating: null}),
      (p5:Product {product_id: 'fk_5', name: 'Puma Running Tee', retail_price: 1800.0, discounted_price: 900.0, rating: 4.2}),

      (s1:SpecKey {name: 'Fabric'}),
      (s2:SpecKey {name: 'Color'}),
      (s3:SpecKey {name: 'RAM'}),
      (s4:SpecKey {name: 'Storage'}),

      (p1)-[:MADE_BY]->(b1), (p1)-[:IN_CATEGORY]->(cat3), (p1)-[:HAS_SPEC {value: 'Cotton'}]->(s1), (p1)-[:HAS_SPEC {value: 'Indigo'}]->(s2),
      (p2)-[:MADE_BY]->(b1), (p2)-[:IN_CATEGORY]->(cat3),
      (p3)-[:MADE_BY]->(b2), (p3)-[:IN_CATEGORY]->(cat5), (p3)-[:HAS_SPEC {value: '6 GB'}]->(s3), (p3)-[:HAS_SPEC {value: '128 GB'}]->(s4),
      (p4)-[:MADE_BY]->(b2), (p4)-[:IN_CATEGORY]->(cat5),
      (p5)-[:MADE_BY]->(b3), (p5)-[:IN_CATEGORY]->(cat1)
    """,
]


def seed_neo4j(settings: Settings | None = None) -> dict[str, int]:
    cfg = settings or get_settings()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))
    try:
        with driver.session(database=cfg.neo4j_database) as session:
            for stmt in SEED_STATEMENTS:
                session.run(stmt)
            rec = session.run(
                "MATCH (n) WITH count(n) AS nodes "
                "OPTIONAL MATCH ()-[r]->() "
                "RETURN nodes, count(r) AS relationships"
            ).single()
            return {
                "nodes": int(rec["nodes"]) if rec else 0,
                "relationships": int(rec["relationships"]) if rec else 0,
            }
    finally:
        driver.close()


def main() -> int:
    counts = seed_neo4j()
    print(f"Seeded Neo4j graph: {counts['nodes']} nodes, {counts['relationships']} relationships.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
