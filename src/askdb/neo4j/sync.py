"""Fast batched synchronization from PostgreSQL (cricket, zomato, flipkart) -> Neo4j.

Ensures PostgreSQL (SQL) and Neo4j (Cypher) hold the EXACT SAME real dataset so
both engines produce matching answers for shared Cricket, Zomato, and Flipkart questions.

Run via: `make sync-neo4j` or `python -m askdb.neo4j.sync`
"""

from __future__ import annotations

import sys
import time
from typing import Any

import psycopg
from neo4j import GraphDatabase
from psycopg.rows import dict_row

from askdb.config import Settings, get_settings

BATCH_SIZE = 2000


def _run_batched(session: Any, cypher: str, rows: list[dict[str, Any]], batch_size: int = BATCH_SIZE) -> None:
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        session.run(cypher, rows=chunk)


def sync_postgres_to_neo4j(settings: Settings | None = None) -> dict[str, Any]:
    """Read live Postgres tables (cricket, zomato, flipkart) and load them into Neo4j."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()

    with psycopg.connect(cfg.readonly_dsn, row_factory=dict_row) as pg_conn:
        with pg_conn.cursor() as cur:
            # --- 1. CRICKET ---
            cur.execute("SELECT team_id, name FROM cricket.teams")
            teams = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT venue_id, name, city FROM cricket.venues")
            venues = [dict(r) for r in cur.fetchall()]

            # Load players participating in loaded matches along with their aliases array
            cur.execute(
                """
                WITH active_players AS (
                    SELECT DISTINCT player_id FROM cricket.match_players
                    UNION
                    SELECT DISTINCT batter_id AS player_id FROM cricket.deliveries
                    UNION
                    SELECT DISTINCT bowler_id AS player_id FROM cricket.deliveries
                    UNION
                    SELECT DISTINCT player_of_match_id AS player_id FROM cricket.matches WHERE player_of_match_id IS NOT NULL
                )
                SELECT
                    p.player_id,
                    p.name,
                    p.unique_name,
                    COALESCE(array_agg(DISTINCT pa.alias) FILTER (WHERE pa.alias IS NOT NULL), ARRAY[]::text[]) AS aliases
                FROM active_players ap
                JOIN cricket.players p ON p.player_id = ap.player_id
                LEFT JOIN cricket.player_aliases pa ON pa.player_id = p.player_id
                GROUP BY p.player_id, p.name, p.unique_name
                """
            )
            players = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    match_id, match_type, event_name, season, match_date::text AS match_date,
                    venue_id, team1_id, team2_id, toss_winner_id, toss_decision,
                    winner_id, result, outcome_method, win_by_runs, win_by_wickets,
                    player_of_match_id
                FROM cricket.matches
                """
            )
            matches = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT DISTINCT mp.player_id, mp.team_id, m.match_type
                FROM cricket.match_players mp
                JOIN cricket.matches m ON m.match_id = mp.match_id
                """
            )
            played_for = [dict(r) for r in cur.fetchall()]

            # Exact aggregated batting stats per (player, match, is_super_over) from all deliveries
            cur.execute(
                """
                SELECT
                    d.batter_id AS player_id,
                    i.match_id,
                    i.is_super_over,
                    t.name AS batting_team,
                    SUM(d.runs_batter)::int AS runs,
                    COUNT(*) FILTER (WHERE d.is_legal_ball)::int AS legal_balls,
                    COUNT(*) FILTER (WHERE d.runs_batter = 4)::int AS fours,
                    COUNT(*) FILTER (WHERE d.runs_batter = 6)::int AS sixes,
                    SUM(d.runs_batter) FILTER (WHERE d.over_number BETWEEN 15 AND 19)::int AS death_runs,
                    COUNT(*) FILTER (WHERE d.is_legal_ball AND d.over_number BETWEEN 15 AND 19)::int AS death_balls,
                    SUM(d.runs_batter) FILTER (WHERE d.over_number BETWEEN 0 AND 5)::int AS powerplay_runs,
                    COUNT(*) FILTER (WHERE d.is_legal_ball AND d.over_number BETWEEN 0 AND 5)::int AS powerplay_balls
                FROM cricket.deliveries d
                JOIN cricket.innings i ON i.innings_id = d.innings_id
                JOIN cricket.teams t ON t.team_id = i.batting_team_id
                GROUP BY d.batter_id, i.match_id, i.is_super_over, t.name
                """
            )
            batted_in = [
                {
                    **dict(r),
                    "death_runs": int(r["death_runs"] or 0),
                    "powerplay_runs": int(r["powerplay_runs"] or 0),
                }
                for r in cur.fetchall()
            ]

            # Exact aggregated bowling stats per (player, match, is_super_over)
            cur.execute(
                """
                WITH deliv_agg AS (
                    SELECT
                        d.bowler_id AS player_id,
                        i.match_id,
                        i.is_super_over,
                        SUM(d.runs_total)::int AS runs_conceded,
                        COUNT(*) FILTER (WHERE d.is_legal_ball)::int AS legal_balls,
                        COUNT(*) FILTER (WHERE d.wides > 0)::int AS wide_balls,
                        SUM(d.runs_total) FILTER (WHERE d.over_number BETWEEN 0 AND 5)::int AS powerplay_runs,
                        COUNT(*) FILTER (WHERE d.is_legal_ball AND d.over_number BETWEEN 0 AND 5)::int AS powerplay_balls,
                        SUM(d.runs_total) FILTER (WHERE d.over_number BETWEEN 15 AND 19)::int AS death_runs,
                        COUNT(*) FILTER (WHERE d.is_legal_ball AND d.over_number BETWEEN 15 AND 19)::int AS death_balls
                    FROM cricket.deliveries d
                    JOIN cricket.innings i ON i.innings_id = d.innings_id
                    GROUP BY d.bowler_id, i.match_id, i.is_super_over
                ),
                wkt_agg AS (
                    SELECT
                        d.bowler_id AS player_id,
                        i.match_id,
                        i.is_super_over,
                        COUNT(*) FILTER (WHERE w.bowler_credited)::int AS wickets
                    FROM cricket.wickets w
                    JOIN cricket.deliveries d ON d.delivery_id = w.delivery_id
                    JOIN cricket.innings i ON i.innings_id = d.innings_id
                    GROUP BY d.bowler_id, i.match_id, i.is_super_over
                )
                SELECT
                    da.player_id, da.match_id, da.is_super_over,
                    da.runs_conceded, da.legal_balls, da.wide_balls,
                    COALESCE(da.powerplay_runs, 0)::int AS powerplay_runs,
                    da.powerplay_balls,
                    COALESCE(da.death_runs, 0)::int AS death_runs,
                    da.death_balls,
                    COALESCE(wa.wickets, 0)::int AS wickets
                FROM deliv_agg da
                LEFT JOIN wkt_agg wa
                  ON wa.player_id = da.player_id
                 AND wa.match_id = da.match_id
                 AND wa.is_super_over = da.is_super_over
                """
            )
            bowled_in = [dict(r) for r in cur.fetchall()]

            # --- 2. ZOMATO ---
            cur.execute("SELECT locality_id, name FROM zomato.localities")
            localities = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT cuisine_id, name FROM zomato.cuisines")
            cuisines = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT rest_type_id, name FROM zomato.rest_types")
            rest_types = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT dish_id, name FROM zomato.dishes_liked")
            dishes = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    restaurant_id, name, locality_id, online_order, book_table,
                    rating::float AS rating, votes, approx_cost_for_two
                FROM zomato.restaurants
                """
            )
            restaurants = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT DISTINCT restaurant_id, listing_type FROM zomato.listings")
            listings = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT restaurant_id, cuisine_id FROM zomato.restaurant_cuisines")
            rest_cuisines = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT restaurant_id, rest_type_id FROM zomato.restaurant_rest_types")
            rest_rest_types = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT restaurant_id, dish_id FROM zomato.restaurant_dishes_liked")
            rest_dishes = [dict(r) for r in cur.fetchall()]

            # --- 3. FLIPKART ---
            cur.execute("SELECT brand_id, name FROM flipkart.brands")
            brands = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT category_id, name, parent_id, full_path, (parent_id IS NULL) AS is_root
                FROM flipkart.categories
                """
            )
            categories = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    product_id, product_name AS name, brand_id, category_id,
                    retail_price::float AS retail_price,
                    discounted_price::float AS discounted_price,
                    product_rating::float AS product_rating
                FROM flipkart.products
                """
            )
            products = [dict(r) for r in cur.fetchall()]

            cur.execute("SELECT product_id, spec_key, spec_value FROM flipkart.product_specs")
            specs = [dict(r) for r in cur.fetchall()]

    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))
    try:
        with driver.session(database=cfg.neo4j_database) as session:
            # Wipe existing graph cleanly in batches to stay light on memory
            while True:
                rec = session.run(
                    "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS deleted"
                ).single()
                if not rec or int(rec["deleted"]) == 0:
                    break

            # Constraints / indexes for fast UNWIND merges & queries
            for stmt in [
                "CREATE CONSTRAINT team_id_uq IF NOT EXISTS FOR (t:Team) REQUIRE t.team_id IS UNIQUE",
                "CREATE CONSTRAINT venue_id_uq IF NOT EXISTS FOR (v:Venue) REQUIRE v.venue_id IS UNIQUE",
                "CREATE CONSTRAINT player_id_uq IF NOT EXISTS FOR (p:Player) REQUIRE p.player_id IS UNIQUE",
                "CREATE CONSTRAINT match_id_uq IF NOT EXISTS FOR (m:Match) REQUIRE m.match_id IS UNIQUE",
                "CREATE CONSTRAINT locality_id_uq IF NOT EXISTS FOR (l:Locality) REQUIRE l.locality_id IS UNIQUE",
                "CREATE CONSTRAINT cuisine_id_uq IF NOT EXISTS FOR (c:Cuisine) REQUIRE c.cuisine_id IS UNIQUE",
                "CREATE CONSTRAINT restaurant_id_uq IF NOT EXISTS FOR (r:Restaurant) REQUIRE r.restaurant_id IS UNIQUE",
                "CREATE CONSTRAINT brand_id_uq IF NOT EXISTS FOR (b:Brand) REQUIRE b.brand_id IS UNIQUE",
                "CREATE CONSTRAINT category_id_uq IF NOT EXISTS FOR (c:Category) REQUIRE c.category_id IS UNIQUE",
                "CREATE CONSTRAINT product_id_uq IF NOT EXISTS FOR (p:Product) REQUIRE p.product_id IS UNIQUE",
            ]:
                try:
                    session.run(stmt)
                except Exception:
                    pass

            # --- Load Cricket ---
            _run_batched(session, "UNWIND $rows AS r CREATE (:Team {team_id: r.team_id, name: r.name})", teams)
            _run_batched(session, "UNWIND $rows AS r CREATE (:Venue {venue_id: r.venue_id, name: r.name, city: r.city})", venues)
            _run_batched(
                session,
                "UNWIND $rows AS r CREATE (:Player {player_id: r.player_id, name: r.name, unique_name: r.unique_name, aliases: r.aliases})",
                players,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                CREATE (m:Match {
                    match_id: r.match_id, match_type: r.match_type, event_name: r.event_name,
                    season: r.season, match_date: r.match_date, result: r.result,
                    outcome_method: r.outcome_method, win_by_runs: r.win_by_runs,
                    win_by_wickets: r.win_by_wickets, toss_decision: r.toss_decision
                })
                WITH m, r
                OPTIONAL MATCH (v:Venue {venue_id: r.venue_id})
                FOREACH (_ IN CASE WHEN v IS NOT NULL THEN [1] ELSE [] END | CREATE (m)-[:PLAYED_AT]->(v))
                WITH m, r
                OPTIONAL MATCH (t1:Team {team_id: r.team1_id})
                FOREACH (_ IN CASE WHEN t1 IS NOT NULL THEN [1] ELSE [] END | CREATE (m)-[:TEAM_PLAYED]->(t1))
                WITH m, r
                OPTIONAL MATCH (t2:Team {team_id: r.team2_id})
                FOREACH (_ IN CASE WHEN t2 IS NOT NULL THEN [1] ELSE [] END | CREATE (m)-[:TEAM_PLAYED]->(t2))
                WITH m, r
                OPTIONAL MATCH (w:Team {team_id: r.winner_id})
                FOREACH (_ IN CASE WHEN w IS NOT NULL THEN [1] ELSE [] END | CREATE (m)-[:WON_BY]->(w))
                WITH m, r
                OPTIONAL MATCH (tw:Team {team_id: r.toss_winner_id})
                FOREACH (_ IN CASE WHEN tw IS NOT NULL THEN [1] ELSE [] END | CREATE (m)-[:TOSS_WON_BY]->(tw))
                WITH m, r
                OPTIONAL MATCH (pom:Player {player_id: r.player_of_match_id})
                FOREACH (_ IN CASE WHEN pom IS NOT NULL THEN [1] ELSE [] END | CREATE (m)-[:PLAYER_OF_MATCH]->(pom))
                """,
                matches,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MATCH (p:Player {player_id: r.player_id}), (t:Team {team_id: r.team_id})
                CREATE (p)-[:PLAYED_FOR {match_type: r.match_type}]->(t)
                """,
                played_for,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MATCH (p:Player {player_id: r.player_id}), (m:Match {match_id: r.match_id})
                CREATE (p)-[:BATTED_IN {
                    runs: r.runs, legal_balls: r.legal_balls, fours: r.fours, sixes: r.sixes,
                    death_runs: r.death_runs, death_balls: r.death_balls,
                    powerplay_runs: r.powerplay_runs, powerplay_balls: r.powerplay_balls,
                    is_super_over: r.is_super_over, batting_team: r.batting_team
                }]->(m)
                """,
                batted_in,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MATCH (p:Player {player_id: r.player_id}), (m:Match {match_id: r.match_id})
                CREATE (p)-[:BOWLED_IN {
                    runs_conceded: r.runs_conceded, legal_balls: r.legal_balls,
                    wide_balls: r.wide_balls, wickets: r.wickets,
                    powerplay_runs: r.powerplay_runs, powerplay_balls: r.powerplay_balls,
                    death_runs: r.death_runs, death_balls: r.death_balls,
                    is_super_over: r.is_super_over
                }]->(m)
                """,
                bowled_in,
            )

            # --- Load Zomato ---
            _run_batched(session, "UNWIND $rows AS r CREATE (:Locality {locality_id: r.locality_id, name: r.name})", localities)
            _run_batched(session, "UNWIND $rows AS r CREATE (:Cuisine {cuisine_id: r.cuisine_id, name: r.name})", cuisines)
            _run_batched(session, "UNWIND $rows AS r CREATE (:RestType {rest_type_id: r.rest_type_id, name: r.name})", rest_types)
            _run_batched(session, "UNWIND $rows AS r CREATE (:Dish {dish_id: r.dish_id, name: r.name})", dishes)
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                CREATE (rest:Restaurant {
                    restaurant_id: r.restaurant_id, name: r.name, online_order: r.online_order,
                    book_table: r.book_table, rating: r.rating, votes: r.votes,
                    approx_cost_for_two: r.approx_cost_for_two
                })
                WITH rest, r
                OPTIONAL MATCH (l:Locality {locality_id: r.locality_id})
                FOREACH (_ IN CASE WHEN l IS NOT NULL THEN [1] ELSE [] END | CREATE (rest)-[:LOCATED_IN]->(l))
                """,
                restaurants,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MERGE (lt:ListingType {name: r.listing_type})
                WITH lt, r
                MATCH (rest:Restaurant {restaurant_id: r.restaurant_id})
                CREATE (rest)-[:LISTED_AS]->(lt)
                """,
                listings,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MATCH (rest:Restaurant {restaurant_id: r.restaurant_id}), (c:Cuisine {cuisine_id: r.cuisine_id})
                CREATE (rest)-[:SERVES]->(c)
                """,
                rest_cuisines,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MATCH (rest:Restaurant {restaurant_id: r.restaurant_id}), (rt:RestType {rest_type_id: r.rest_type_id})
                CREATE (rest)-[:HAS_TYPE]->(rt)
                """,
                rest_rest_types,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MATCH (rest:Restaurant {restaurant_id: r.restaurant_id}), (d:Dish {dish_id: r.dish_id})
                CREATE (rest)-[:LIKED_DISH]->(d)
                """,
                rest_dishes,
            )

            # --- Load Flipkart ---
            _run_batched(session, "UNWIND $rows AS r CREATE (:Brand {brand_id: r.brand_id, name: r.name})", brands)
            _run_batched(
                session,
                "UNWIND $rows AS r CREATE (:Category {category_id: r.category_id, name: r.name, full_path: r.full_path, is_root: r.is_root})",
                categories,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MATCH (c:Category {category_id: r.category_id}), (p:Category {category_id: r.parent_id})
                CREATE (c)-[:SUBCATEGORY_OF]->(p)
                """,
                [c for c in categories if c["parent_id"] is not None],
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                CREATE (p:Product {
                    product_id: r.product_id, name: r.name,
                    retail_price: r.retail_price, discounted_price: r.discounted_price,
                    product_rating: r.product_rating
                })
                WITH p, r
                OPTIONAL MATCH (b:Brand {brand_id: r.brand_id})
                FOREACH (_ IN CASE WHEN b IS NOT NULL THEN [1] ELSE [] END | CREATE (p)-[:MADE_BY]->(b))
                WITH p, r
                OPTIONAL MATCH (c:Category {category_id: r.category_id})
                FOREACH (_ IN CASE WHEN c IS NOT NULL THEN [1] ELSE [] END | CREATE (p)-[:IN_CATEGORY]->(c))
                """,
                products,
            )
            _run_batched(
                session,
                """
                UNWIND $rows AS r
                MERGE (sk:SpecKey {name: r.spec_key})
                WITH sk, r
                MATCH (p:Product {product_id: r.product_id})
                CREATE (p)-[:HAS_SPEC {value: r.spec_value}]->(sk)
                """,
                specs,
            )

            rec = session.run(
                "MATCH (n) WITH count(n) AS nodes "
                "OPTIONAL MATCH ()-[r]->() "
                "RETURN nodes, count(r) AS relationships"
            ).single()
            total_nodes = int(rec["nodes"]) if rec else 0
            total_rels = int(rec["relationships"]) if rec else 0
    finally:
        driver.close()

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "nodes": total_nodes,
        "relationships": total_rels,
        "matches_synced": len(matches),
        "players_synced": len(players),
        "restaurants_synced": len(restaurants),
        "products_synced": len(products),
        "elapsed_sec": elapsed,
    }


def main() -> int:
    stats = sync_postgres_to_neo4j()
    print(f"Synced PostgreSQL -> Neo4j in {stats['elapsed_sec']}s:")
    for k, v in stats.items():
        if k != "elapsed_sec":
            print(f"  {k}: {v:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
