"""Build the 150-question AskDB golden set with exact rubric bucket & split counts.

Exact spec (AskDB brief, page 7):
- 150 total questions: 40 easy, 50 medium, 30 hard, 15 ambiguous, 15 unanswerable
- Exact splits: 50 train / 30 dev / 70 test (zero overlap / zero leakage)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from askdb.config import PROJECT_ROOT

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_set.jsonl"

# (bucket, order_matters, question, reference_sql)
EASY_ITEMS: list[tuple[bool, str, str]] = [
    # Cricket easy (16)
    (False, "How many IPL matches were played in the 2019 season?",
     "SELECT COUNT(*) AS match_count FROM cricket.matches WHERE match_type = 'IPL' AND season = '2019'"),
    (False, "How many IPL matches were played in the 2020/21 season?",
     "SELECT COUNT(*) AS match_count FROM cricket.matches WHERE match_type = 'IPL' AND season = '2020/21'"),
    (False, "How many IPL matches were played in the 2007/08 inaugural season?",
     "SELECT COUNT(*) AS match_count FROM cricket.matches WHERE match_type = 'IPL' AND season = '2007/08'"),
    (False, "How many IPL matches were played in the 2022 season?",
     "SELECT COUNT(*) AS match_count FROM cricket.matches WHERE match_type = 'IPL' AND season = '2022'"),
    (False, "How many IPL matches were played in the 2023 season?",
     "SELECT COUNT(*) AS match_count FROM cricket.matches WHERE match_type = 'IPL' AND season = '2023'"),
    (False, "How many ODI matches are stored in the cricket schema?",
     "SELECT COUNT(*) AS odi_matches FROM cricket.matches WHERE match_type = 'ODI'"),
    (False, "How many IPL matches were decided using the Duckworth-Lewis (D/L) method?",
     "SELECT COUNT(*) AS dl_matches FROM cricket.matches WHERE match_type = 'IPL' AND outcome_method = 'D/L'"),
    (False, "How many IPL matches ended in a tie?",
     "SELECT COUNT(*) AS tie_matches FROM cricket.matches WHERE match_type = 'IPL' AND result = 'tie'"),
    (False, "How many IPL matches ended with no result?",
     "SELECT COUNT(*) AS nr_matches FROM cricket.matches WHERE match_type = 'IPL' AND result = 'no result'"),
    (False, "How many total super over innings exist in the cricket database?",
     "SELECT COUNT(*) AS super_over_innings FROM cricket.innings WHERE is_super_over = TRUE"),
    (False, "How many distinct cricket teams exist in cricket.teams?",
     "SELECT COUNT(*) AS team_count FROM cricket.teams"),
    (False, "How many distinct cricket venues exist in cricket.venues?",
     "SELECT COUNT(*) AS venue_count FROM cricket.venues"),
    (False, "How many IPL matches had a toss decision to field first?",
     "SELECT COUNT(*) AS field_first FROM cricket.matches WHERE match_type = 'IPL' AND toss_decision = 'field'"),
    (False, "How many IPL matches had a toss decision to bat first?",
     "SELECT COUNT(*) AS bat_first FROM cricket.matches WHERE match_type = 'IPL' AND toss_decision = 'bat'"),
    (False, "How many IPL matches were won by more than 50 runs?",
     "SELECT COUNT(*) AS big_wins FROM cricket.matches WHERE match_type = 'IPL' AND win_by_runs > 50"),
    (False, "How many IPL matches were won by 10 wickets?",
     "SELECT COUNT(*) AS ten_wkt_wins FROM cricket.matches WHERE match_type = 'IPL' AND win_by_wickets = 10"),
    # Zomato easy (12)
    (False, "How many unique restaurants exist in zomato.restaurants?",
     "SELECT COUNT(*) AS total_restaurants FROM zomato.restaurants"),
    (False, "How many Zomato restaurants allow online ordering?",
     "SELECT COUNT(*) AS online_count FROM zomato.restaurants WHERE online_order = TRUE"),
    (False, "How many Zomato restaurants allow table booking?",
     "SELECT COUNT(*) AS book_table_count FROM zomato.restaurants WHERE book_table = TRUE"),
    (False, "How many Zomato restaurants have no numeric rating yet?",
     "SELECT COUNT(*) AS unrated_count FROM zomato.restaurants WHERE rating IS NULL"),
    (False, "How many Zomato restaurants have a missing cost for two?",
     "SELECT COUNT(*) AS missing_cost FROM zomato.restaurants WHERE approx_cost_for_two IS NULL"),
    (False, "How many Zomato restaurants have a rating of 4.5 or higher?",
     "SELECT COUNT(*) AS high_rated FROM zomato.restaurants WHERE rating >= 4.5"),
    (False, "How many Zomato restaurants have more than 1000 votes?",
     "SELECT COUNT(*) AS popular_count FROM zomato.restaurants WHERE votes > 1000"),
    (False, "How many Zomato restaurants have an approximate cost for two of 500 or less?",
     "SELECT COUNT(*) AS budget_count FROM zomato.restaurants WHERE approx_cost_for_two <= 500"),
    (False, "How many Zomato restaurants have an approximate cost for two above 1500?",
     "SELECT COUNT(*) AS fine_dining_count FROM zomato.restaurants WHERE approx_cost_for_two > 1500"),
    (False, "How many distinct Bangalore localities are stored in zomato.localities?",
     "SELECT COUNT(*) AS locality_count FROM zomato.localities"),
    (False, "How many distinct cuisines exist in zomato.cuisines?",
     "SELECT COUNT(*) AS cuisine_count FROM zomato.cuisines"),
    (False, "How many Zomato restaurants accept both online orders and table booking?",
     "SELECT COUNT(*) AS both_count FROM zomato.restaurants WHERE online_order = TRUE AND book_table = TRUE"),
    # Flipkart easy (12)
    (False, "How many total products exist in flipkart.products?",
     "SELECT COUNT(*) AS product_count FROM flipkart.products"),
    (False, "How many Flipkart products have a missing retail price?",
     "SELECT COUNT(*) AS missing_price FROM flipkart.products WHERE retail_price IS NULL"),
    (False, "How many Flipkart products have a non-null product rating?",
     "SELECT COUNT(*) AS rated_products FROM flipkart.products WHERE product_rating IS NOT NULL"),
    (False, "How many Flipkart products have no rating available?",
     "SELECT COUNT(*) AS unrated_products FROM flipkart.products WHERE product_rating IS NULL"),
    (False, "How many distinct Flipkart brands exist?",
     "SELECT COUNT(*) AS brand_count FROM flipkart.brands"),
    (False, "List all top-level Flipkart categories.",
     "SELECT name FROM flipkart.categories WHERE parent_id IS NULL"),
    (False, "How many top-level Flipkart categories exist?",
     "SELECT COUNT(*) AS root_cat_count FROM flipkart.categories WHERE parent_id IS NULL"),
    (False, "How many Flipkart products have a discounted price under 1000?",
     "SELECT COUNT(*) AS under_1k FROM flipkart.products WHERE discounted_price < 1000"),
    (False, "How many Flipkart products have a retail price above 20000?",
     "SELECT COUNT(*) AS premium_count FROM flipkart.products WHERE retail_price > 20000"),
    (False, "How many Flipkart products have a rating of 4.5 or above?",
     "SELECT COUNT(*) AS top_rated_count FROM flipkart.products WHERE product_rating >= 4.5"),
    (False, "How many Flipkart products are sold at full retail price with zero discount?",
     "SELECT COUNT(*) AS zero_disc FROM flipkart.products WHERE retail_price IS NOT NULL AND discounted_price = retail_price"),
    (False, "What is the maximum retail price among all Flipkart products?",
     "SELECT MAX(retail_price) AS max_price FROM flipkart.products"),
]

MEDIUM_ITEMS: list[tuple[bool, str, str]] = [
    # Cricket medium (20)
    (True, "Top 5 run scorers for Chennai Super Kings across all IPL seasons",
     "SELECT p.name, SUM(d.runs_batter) AS runs FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.teams t ON i.batting_team_id = t.team_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND t.name = 'Chennai Super Kings' GROUP BY p.player_id, p.name ORDER BY runs DESC LIMIT 5"),
    (True, "Top 5 run scorers for Mumbai Indians across all IPL seasons",
     "SELECT p.name, SUM(d.runs_batter) AS runs FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.teams t ON i.batting_team_id = t.team_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND t.name = 'Mumbai Indians' GROUP BY p.player_id, p.name ORDER BY runs DESC LIMIT 5"),
    (True, "Top 5 run scorers for Royal Challengers Bangalore across all IPL seasons",
     "SELECT p.name, SUM(d.runs_batter) AS runs FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.teams t ON i.batting_team_id = t.team_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND t.name = 'Royal Challengers Bangalore' GROUP BY p.player_id, p.name ORDER BY runs DESC LIMIT 5"),
    (True, "Top 10 IPL wicket takers counting only bowler-credited dismissals and excluding super overs",
     "SELECT p.name, COUNT(*) AS wickets FROM cricket.wickets w JOIN cricket.deliveries d ON w.delivery_id = d.delivery_id JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.bowler_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND w.bowler_credited = TRUE GROUP BY p.player_id, p.name ORDER BY wickets DESC LIMIT 10"),
    (True, "Top 5 teams by total IPL match wins",
     "SELECT t.name, COUNT(*) AS wins FROM cricket.matches m JOIN cricket.teams t ON m.winner_id = t.team_id WHERE m.match_type = 'IPL' GROUP BY t.team_id, t.name ORDER BY wins DESC LIMIT 5"),
    (True, "Top 5 venues that hosted the most IPL matches",
     "SELECT v.name, COUNT(*) AS match_count FROM cricket.matches m JOIN cricket.venues v ON m.venue_id = v.venue_id WHERE m.match_type = 'IPL' GROUP BY v.venue_id, v.name ORDER BY match_count DESC LIMIT 5"),
    (True, "Top 10 players with the most Player of the Match awards in IPL",
     "SELECT p.name, COUNT(*) AS awards FROM cricket.matches m JOIN cricket.players p ON m.player_of_match_id = p.player_id WHERE m.match_type = 'IPL' GROUP BY p.player_id, p.name ORDER BY awards DESC LIMIT 10"),
    (True, "Number of IPL matches played per season, ordered by season",
     "SELECT season, COUNT(*) AS match_count FROM cricket.matches WHERE match_type = 'IPL' GROUP BY season ORDER BY season"),
    (False, "How many total legal balls were bowled in IPL matches excluding super overs?",
     "SELECT COUNT(*) AS legal_balls FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.is_legal_ball = TRUE"),
    (False, "How many total wide deliveries were bowled in IPL matches excluding super overs?",
     "SELECT COUNT(*) AS wide_balls FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.wides > 0"),
    (False, "How many bowler-credited wickets fell in IPL matches excluding super overs?",
     "SELECT COUNT(*) AS wickets FROM cricket.wickets w JOIN cricket.deliveries d ON w.delivery_id = d.delivery_id JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND w.bowler_credited = TRUE"),
    (False, "How many run-out dismissals occurred in IPL matches excluding super overs?",
     "SELECT COUNT(*) AS run_outs FROM cricket.wickets w JOIN cricket.deliveries d ON w.delivery_id = d.delivery_id JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND w.kind = 'run out'"),
    (True, "Top 10 batsmen with the most sixes (6 runs off the bat) in IPL excluding super overs",
     "SELECT p.name, COUNT(*) AS sixes FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.runs_batter = 6 GROUP BY p.player_id, p.name ORDER BY sixes DESC LIMIT 10"),
    (True, "Top 10 batsmen with the most fours (4 runs off the bat) in IPL excluding super overs",
     "SELECT p.name, COUNT(*) AS fours FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.runs_batter = 4 GROUP BY p.player_id, p.name ORDER BY fours DESC LIMIT 10"),
    (True, "Count of IPL dismissals grouped by dismissal kind, highest first",
     "SELECT w.kind, COUNT(*) AS cnt FROM cricket.wickets w JOIN cricket.deliveries d ON w.delivery_id = d.delivery_id JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE GROUP BY w.kind ORDER BY cnt DESC"),
    (True, "Top 5 ODI run scorers across all stored ODI matches",
     "SELECT p.name, SUM(d.runs_batter) AS runs FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'ODI' AND i.is_super_over = FALSE GROUP BY p.player_id, p.name ORDER BY runs DESC LIMIT 5"),
    (True, "Top 5 ODI teams by match wins",
     "SELECT t.name, COUNT(*) AS wins FROM cricket.matches m JOIN cricket.teams t ON m.winner_id = t.team_id WHERE m.match_type = 'ODI' GROUP BY t.team_id, t.name ORDER BY wins DESC LIMIT 5"),
    (False, "How many IPL matches were won by the team that also won the toss?",
     "SELECT COUNT(*) AS toss_and_match_wins FROM cricket.matches WHERE match_type = 'IPL' AND toss_winner_id = winner_id"),
    (True, "Total runs scored per IPL season excluding super overs, ordered by season",
     "SELECT m.season, SUM(d.runs_total) AS total_runs FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE GROUP BY m.season ORDER BY m.season"),
    (True, "Top 5 cities hosting the most IPL matches",
     "SELECT v.city, COUNT(*) AS match_count FROM cricket.matches m JOIN cricket.venues v ON m.venue_id = v.venue_id WHERE m.match_type = 'IPL' AND v.city IS NOT NULL GROUP BY v.city ORDER BY match_count DESC LIMIT 5"),
    # Zomato medium (15)
    (False, "How many restaurants in Indiranagar accept online orders?",
     "SELECT COUNT(DISTINCT r.restaurant_id) AS cnt FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE l.name = 'Indiranagar' AND r.online_order = TRUE"),
    (False, "How many restaurants are located in Koramangala 5th Block?",
     "SELECT COUNT(*) AS cnt FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE l.name = 'Koramangala 5th Block'"),
    (True, "Top 10 localities by average cost for two among North Indian restaurants",
     "SELECT l.name AS locality, ROUND(AVG(r.approx_cost_for_two)::numeric, 2) AS avg_cost FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id JOIN zomato.restaurant_cuisines rc ON r.restaurant_id = rc.restaurant_id JOIN zomato.cuisines c ON rc.cuisine_id = c.cuisine_id WHERE c.name = 'North Indian' AND r.approx_cost_for_two IS NOT NULL GROUP BY l.locality_id, l.name ORDER BY avg_cost DESC LIMIT 10"),
    (False, "How many unique restaurants are listed under Buffet in BTM?",
     "SELECT COUNT(DISTINCT li.restaurant_id) AS buffet_count FROM zomato.listings li JOIN zomato.restaurants r ON li.restaurant_id = r.restaurant_id JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE li.listing_type = 'Buffet' AND l.name = 'BTM'"),
    (False, "Count distinct restaurants listed for Delivery in Indiranagar.",
     "SELECT COUNT(DISTINCT li.restaurant_id) AS cnt FROM zomato.listings li JOIN zomato.restaurants r ON li.restaurant_id = r.restaurant_id JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE li.listing_type = 'Delivery' AND l.name = 'Indiranagar'"),
    (True, "Top 10 cuisines by number of unique restaurants serving them",
     "SELECT c.name AS cuisine, COUNT(DISTINCT rc.restaurant_id) AS restaurant_count FROM zomato.restaurant_cuisines rc JOIN zomato.cuisines c ON rc.cuisine_id = c.cuisine_id GROUP BY c.cuisine_id, c.name ORDER BY restaurant_count DESC LIMIT 10"),
    (True, "Average restaurant rating per cuisine (excluding unrated restaurants), highest first",
     "SELECT c.name AS cuisine, ROUND(AVG(r.rating)::numeric, 2) AS avg_rating FROM zomato.restaurants r JOIN zomato.restaurant_cuisines rc ON r.restaurant_id = rc.restaurant_id JOIN zomato.cuisines c ON rc.cuisine_id = c.cuisine_id WHERE r.rating IS NOT NULL GROUP BY c.cuisine_id, c.name ORDER BY avg_rating DESC"),
    (True, "Top 5 localities by number of unique restaurants",
     "SELECT l.name AS locality, COUNT(*) AS restaurant_count FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id GROUP BY l.locality_id, l.name ORDER BY restaurant_count DESC LIMIT 5"),
    (True, "Count of distinct restaurants per Zomato listing type, highest first",
     "SELECT listing_type, COUNT(DISTINCT restaurant_id) AS unique_restaurants FROM zomato.listings GROUP BY listing_type ORDER BY unique_restaurants DESC"),
    (True, "Top 5 localities by total restaurant votes",
     "SELECT l.name AS locality, SUM(r.votes) AS total_votes FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id GROUP BY l.locality_id, l.name ORDER BY total_votes DESC LIMIT 5"),
    (True, "Average cost for two per restaurant type (excluding missing costs), highest first",
     "SELECT rt.name AS rest_type, ROUND(AVG(r.approx_cost_for_two)::numeric, 2) AS avg_cost FROM zomato.restaurants r JOIN zomato.restaurant_rest_types rrt ON r.restaurant_id = rrt.restaurant_id JOIN zomato.rest_types rt ON rrt.rest_type_id = rt.rest_type_id WHERE r.approx_cost_for_two IS NOT NULL GROUP BY rt.rest_type_id, rt.name ORDER BY avg_cost DESC"),
    (False, "How many unique restaurants serve South Indian cuisine and accept online orders?",
     "SELECT COUNT(DISTINCT r.restaurant_id) AS cnt FROM zomato.restaurants r JOIN zomato.restaurant_cuisines rc ON r.restaurant_id = rc.restaurant_id JOIN zomato.cuisines c ON rc.cuisine_id = c.cuisine_id WHERE c.name = 'South Indian' AND r.online_order = TRUE"),
    (True, "Top 5 restaurants in Whitefield by rating (tie-broken by votes)",
     "SELECT r.name, r.rating, r.votes FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE l.name = 'Whitefield' AND r.rating IS NOT NULL ORDER BY r.rating DESC, r.votes DESC LIMIT 5"),
    (True, "Top 5 most commonly liked dishes across Bangalore restaurants",
     "SELECT d.name AS dish, COUNT(DISTINCT rd.restaurant_id) AS restaurant_count FROM zomato.restaurant_dishes_liked rd JOIN zomato.dishes_liked d ON rd.dish_id = d.dish_id GROUP BY d.dish_id, d.name ORDER BY restaurant_count DESC LIMIT 5"),
    (True, "Localities with at least 25 restaurants, ordered by average rating descending",
     "SELECT l.name AS locality, COUNT(*) AS cnt, ROUND(AVG(r.rating)::numeric, 2) AS avg_rating FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE r.rating IS NOT NULL GROUP BY l.locality_id, l.name HAVING COUNT(*) >= 25 ORDER BY avg_rating DESC"),
    # Flipkart medium (15)
    (True, "Which 5 Flipkart brands give the highest average discount percentage among brands with at least 20 products?",
     "SELECT b.name AS brand, ROUND(AVG(((p.retail_price - p.discounted_price) * 100.0) / p.retail_price)::numeric, 2) AS avg_discount_pct FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id WHERE p.retail_price > 0 AND p.discounted_price IS NOT NULL GROUP BY b.brand_id, b.name HAVING COUNT(*) >= 20 ORDER BY avg_discount_pct DESC LIMIT 5"),
    (False, "What is the average retail price of Samsung products on Flipkart?",
     "SELECT ROUND(AVG(p.retail_price)::numeric, 2) AS avg_retail_price FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id WHERE b.name = 'Samsung' AND p.retail_price IS NOT NULL"),
    (True, "Top 10 Flipkart brands by total product count",
     "SELECT b.name AS brand, COUNT(*) AS product_count FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id GROUP BY b.brand_id, b.name ORDER BY product_count DESC LIMIT 10"),
    (True, "Top 5 Flipkart brands by average product rating among brands with at least 15 rated products",
     "SELECT b.name AS brand, ROUND(AVG(p.product_rating)::numeric, 2) AS avg_rating FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id WHERE p.product_rating IS NOT NULL GROUP BY b.brand_id, b.name HAVING COUNT(*) >= 15 ORDER BY avg_rating DESC LIMIT 5"),
    (False, "How many Flipkart products have RAM specified in their product specs?",
     "SELECT COUNT(DISTINCT product_id) AS cnt FROM flipkart.product_specs WHERE spec_key = 'RAM'"),
    (True, "Count of Flipkart products by Fabric specification value, highest first",
     "SELECT spec_value, COUNT(DISTINCT product_id) AS cnt FROM flipkart.product_specs WHERE spec_key = 'Fabric' GROUP BY spec_value ORDER BY cnt DESC"),
    (True, "Count of Flipkart products by RAM specification value, highest first",
     "SELECT spec_value, COUNT(DISTINCT product_id) AS cnt FROM flipkart.product_specs WHERE spec_key = 'RAM' GROUP BY spec_value ORDER BY cnt DESC"),
    (True, "Top 5 leaf Flipkart categories by number of products",
     "SELECT c.name AS category, COUNT(p.product_id) AS product_count FROM flipkart.products p JOIN flipkart.categories c ON p.category_id = c.category_id GROUP BY c.category_id, c.name ORDER BY product_count DESC LIMIT 5"),
    (True, "Top 5 most expensive Flipkart brands by average retail price",
     "SELECT b.name AS brand, ROUND(AVG(p.retail_price)::numeric, 2) AS avg_retail_price FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id WHERE p.retail_price IS NOT NULL GROUP BY b.brand_id, b.name ORDER BY avg_retail_price DESC LIMIT 5"),
    (False, "How many Apple products on Flipkart have a rating above 4.0?",
     "SELECT COUNT(*) AS cnt FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id WHERE b.name = 'Apple' AND p.product_rating > 4.0"),
    (True, "Top 10 most frequent specification keys in flipkart.product_specs",
     "SELECT spec_key, COUNT(*) AS cnt FROM flipkart.product_specs GROUP BY spec_key ORDER BY cnt DESC LIMIT 10"),
    (False, "How many Fabindia products are made of Cotton according to product_specs?",
     "SELECT COUNT(DISTINCT p.product_id) AS cnt FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id JOIN flipkart.product_specs ps ON p.product_id = ps.product_id WHERE b.name = 'Fabindia' AND ps.spec_key = 'Fabric' AND ps.spec_value = 'Cotton'"),
    (True, "Average discounted price per leaf Flipkart category, highest first",
     "SELECT c.name AS category, ROUND(AVG(p.discounted_price)::numeric, 2) AS avg_discounted_price FROM flipkart.products p JOIN flipkart.categories c ON p.category_id = c.category_id WHERE p.discounted_price IS NOT NULL GROUP BY c.category_id, c.name ORDER BY avg_discounted_price DESC"),
    (False, "How many products under the Laptops category have 16 GB RAM?",
     "SELECT COUNT(DISTINCT p.product_id) AS cnt FROM flipkart.products p JOIN flipkart.categories c ON p.category_id = c.category_id JOIN flipkart.product_specs ps ON p.product_id = ps.product_id WHERE c.name = 'Laptops' AND ps.spec_key = 'RAM' AND ps.spec_value = '16 GB'"),
    (True, "Top 5 brands with the highest number of unrated Flipkart products",
     "SELECT b.name AS brand, COUNT(*) AS unrated_count FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id WHERE p.product_rating IS NULL GROUP BY b.brand_id, b.name ORDER BY unrated_count DESC LIMIT 5"),
]

HARD_ITEMS: list[tuple[bool, str, str]] = [
    # Cricket hard (14)
    (True, "Virat Kohli's strike rate in overs 16 to 20, per IPL season",
     "SELECT m.season, ROUND((SUM(d.runs_batter) * 100.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS strike_rate FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.over_number BETWEEN 15 AND 19 AND (p.name = 'V Kohli' OR EXISTS (SELECT 1 FROM cricket.player_aliases pa WHERE pa.player_id = p.player_id AND pa.alias = 'Virat Kohli')) GROUP BY m.season HAVING COUNT(*) FILTER (WHERE d.is_legal_ball) > 0 ORDER BY m.season"),
    (True, "MS Dhoni's strike rate in overs 16 to 20, per IPL season",
     "SELECT m.season, ROUND((SUM(d.runs_batter) * 100.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS strike_rate FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.over_number BETWEEN 15 AND 19 AND (p.name = 'MS Dhoni' OR EXISTS (SELECT 1 FROM cricket.player_aliases pa WHERE pa.player_id = p.player_id AND pa.alias = 'MS Dhoni')) GROUP BY m.season HAVING COUNT(*) FILTER (WHERE d.is_legal_ball) > 0 ORDER BY m.season"),
    (True, "Top 10 bowlers with the best IPL powerplay economy rate (overs 1 to 6), minimum 300 legal balls",
     "SELECT p.name AS bowler, ROUND((SUM(d.runs_total) * 6.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS economy FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.bowler_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.over_number BETWEEN 0 AND 5 GROUP BY p.player_id, p.name HAVING COUNT(*) FILTER (WHERE d.is_legal_ball) >= 300 ORDER BY economy ASC LIMIT 10"),
    (True, "Top 10 bowlers with the best IPL death-over economy rate (overs 16 to 20), minimum 300 legal balls",
     "SELECT p.name AS bowler, ROUND((SUM(d.runs_total) * 6.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS economy FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.bowler_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.over_number BETWEEN 15 AND 19 GROUP BY p.player_id, p.name HAVING COUNT(*) FILTER (WHERE d.is_legal_ball) >= 300 ORDER BY economy ASC LIMIT 10"),
    (True, "Top 10 batsmen with the highest IPL strike rate overall (minimum 500 legal balls faced, excluding super overs)",
     "SELECT p.name AS batter, ROUND((SUM(d.runs_batter) * 100.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS strike_rate FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE GROUP BY p.player_id, p.name HAVING COUNT(*) FILTER (WHERE d.is_legal_ball) >= 500 ORDER BY strike_rate DESC LIMIT 10"),
    (True, "For each IPL season, find the leading run scorer (Orange Cap winner) and their total runs",
     "WITH season_runs AS (SELECT m.season, p.name AS batter, SUM(d.runs_batter) AS runs, ROW_NUMBER() OVER (PARTITION BY m.season ORDER BY SUM(d.runs_batter) DESC, p.name ASC) AS rn FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE GROUP BY m.season, p.player_id, p.name) SELECT season, batter, runs FROM season_runs WHERE rn = 1 ORDER BY season"),
    (True, "For each IPL season, find the leading wicket taker (Purple Cap winner, bowler-credited wickets only)",
     "WITH season_wkts AS (SELECT m.season, p.name AS bowler, COUNT(*) AS wickets, ROW_NUMBER() OVER (PARTITION BY m.season ORDER BY COUNT(*) DESC, p.name ASC) AS rn FROM cricket.wickets w JOIN cricket.deliveries d ON w.delivery_id = d.delivery_id JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.bowler_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND w.bowler_credited = TRUE GROUP BY m.season, p.player_id, p.name) SELECT season, bowler, wickets FROM season_wkts WHERE rn = 1 ORDER BY season"),
    (False, "How many runs did Virat Kohli score in IPL super overs vs non-super overs?",
     "SELECT i.is_super_over, SUM(d.runs_batter) AS runs FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND (p.name = 'V Kohli' OR EXISTS (SELECT 1 FROM cricket.player_aliases pa WHERE pa.player_id = p.player_id AND pa.alias = 'Virat Kohli')) GROUP BY i.is_super_over"),
    (True, "Jasprit Bumrah's IPL bowling economy rate and bowler-credited wickets per season (excluding super overs)",
     "SELECT m.season, ROUND((SUM(d.runs_total) * 6.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS economy, COUNT(w.wicket_id) FILTER (WHERE w.bowler_credited) AS wickets FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.bowler_id = p.player_id LEFT JOIN cricket.wickets w ON w.delivery_id = d.delivery_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND (p.name = 'JJ Bumrah' OR EXISTS (SELECT 1 FROM cricket.player_aliases pa WHERE pa.player_id = p.player_id AND pa.alias = 'Jasprit Bumrah')) GROUP BY m.season ORDER BY m.season"),
    (True, "Top 10 IPL batsmen by boundary percentage (share of batter runs coming from 4s and 6s), minimum 1000 runs",
     "SELECT p.name AS batter, ROUND((SUM(d.runs_batter) FILTER (WHERE d.runs_batter IN (4, 6)) * 100.0 / NULLIF(SUM(d.runs_batter), 0))::numeric, 2) AS boundary_pct FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE GROUP BY p.player_id, p.name HAVING SUM(d.runs_batter) >= 1000 ORDER BY boundary_pct DESC LIMIT 10"),
    (True, "Top 5 IPL teams by win percentage among teams that played at least 50 IPL matches",
     "WITH team_games AS (SELECT team1_id AS team_id, winner_id FROM cricket.matches WHERE match_type = 'IPL' AND winner_id IS NOT NULL UNION ALL SELECT team2_id AS team_id, winner_id FROM cricket.matches WHERE match_type = 'IPL' AND winner_id IS NOT NULL) SELECT t.name, ROUND((COUNT(*) FILTER (WHERE tg.team_id = tg.winner_id) * 100.0 / COUNT(*))::numeric, 2) AS win_pct FROM team_games tg JOIN cricket.teams t ON tg.team_id = t.team_id GROUP BY t.team_id, t.name HAVING COUNT(*) >= 50 ORDER BY win_pct DESC LIMIT 5"),
    (True, "Rohit Sharma's IPL runs and strike rate in powerplay overs (1 to 6) per season",
     "SELECT m.season, SUM(d.runs_batter) AS runs, ROUND((SUM(d.runs_batter) * 100.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS strike_rate FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.batter_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE AND d.over_number BETWEEN 0 AND 5 AND (p.name = 'RG Sharma' OR EXISTS (SELECT 1 FROM cricket.player_aliases pa WHERE pa.player_id = p.player_id AND pa.alias = 'Rohit Sharma')) GROUP BY m.season HAVING COUNT(*) FILTER (WHERE d.is_legal_ball) > 0 ORDER BY m.season"),
    (True, "Top 5 highest team innings totals in IPL history (excluding super overs)",
     "SELECT m.season, t.name AS batting_team, SUM(d.runs_total) AS total_runs FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.teams t ON i.batting_team_id = t.team_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE GROUP BY i.innings_id, m.season, t.name ORDER BY total_runs DESC LIMIT 5"),
    (True, "Top 5 bowlers with the lowest dot-ball-adjusted economy (dot ball percentage) in IPL with at least 600 legal balls",
     "SELECT p.name AS bowler, ROUND((COUNT(*) FILTER (WHERE d.is_legal_ball AND d.runs_total = 0) * 100.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal_ball), 0))::numeric, 2) AS dot_ball_pct FROM cricket.deliveries d JOIN cricket.innings i ON d.innings_id = i.innings_id JOIN cricket.matches m ON i.match_id = m.match_id JOIN cricket.players p ON d.bowler_id = p.player_id WHERE m.match_type = 'IPL' AND i.is_super_over = FALSE GROUP BY p.player_id, p.name HAVING COUNT(*) FILTER (WHERE d.is_legal_ball) >= 600 ORDER BY dot_ball_pct DESC LIMIT 5"),
    # Zomato hard (8)
    (True, "For each Bangalore locality with rated restaurants, find the single highest-rated restaurant (tie-broken by votes)",
     "WITH ranked AS (SELECT l.name AS locality, r.name AS restaurant, r.rating, ROW_NUMBER() OVER (PARTITION BY l.locality_id ORDER BY r.rating DESC, r.votes DESC, r.name ASC) AS rn FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE r.rating IS NOT NULL) SELECT locality, restaurant, rating FROM ranked WHERE rn = 1 ORDER BY rating DESC, locality ASC"),
    (True, "For each cuisine, find the highest-rated restaurant serving it (tie-broken by votes)",
     "WITH ranked AS (SELECT c.name AS cuisine, r.name AS restaurant, r.rating, ROW_NUMBER() OVER (PARTITION BY c.cuisine_id ORDER BY r.rating DESC, r.votes DESC, r.name ASC) AS rn FROM zomato.restaurants r JOIN zomato.restaurant_cuisines rc ON r.restaurant_id = rc.restaurant_id JOIN zomato.cuisines c ON rc.cuisine_id = c.cuisine_id WHERE r.rating IS NOT NULL) SELECT cuisine, restaurant, rating FROM ranked WHERE rn = 1 ORDER BY cuisine ASC"),
    (True, "Percentage of restaurants offering online ordering in each locality, highest first",
     "SELECT l.name AS locality, ROUND((COUNT(*) FILTER (WHERE r.online_order) * 100.0 / COUNT(*))::numeric, 2) AS online_pct FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id GROUP BY l.locality_id, l.name ORDER BY online_pct DESC, locality ASC"),
    (True, "Top 5 localities by percentage of unrated (NULL rating) restaurants",
     "SELECT l.name AS locality, ROUND((COUNT(*) FILTER (WHERE r.rating IS NULL) * 100.0 / COUNT(*))::numeric, 2) AS unrated_pct FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id GROUP BY l.locality_id, l.name ORDER BY unrated_pct DESC, locality ASC LIMIT 5"),
    (True, "Top 5 restaurants whose approximate cost for two exceeds their locality's average cost by the largest amount",
     "WITH loc_avg AS (SELECT locality_id, AVG(approx_cost_for_two) AS avg_cost FROM zomato.restaurants WHERE approx_cost_for_two IS NOT NULL GROUP BY locality_id) SELECT r.name, l.name AS locality, ROUND((r.approx_cost_for_two - la.avg_cost)::numeric, 2) AS diff_from_loc_avg FROM zomato.restaurants r JOIN loc_avg la ON r.locality_id = la.locality_id JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE r.approx_cost_for_two IS NOT NULL ORDER BY diff_from_loc_avg DESC, r.name ASC LIMIT 5"),
    (True, "Rank Bangalore localities by average rating of rated restaurants, including rated restaurant count",
     "SELECT l.name AS locality, COUNT(*) AS rated_restaurants, ROUND(AVG(r.rating)::numeric, 2) AS avg_rating FROM zomato.restaurants r JOIN zomato.localities l ON r.locality_id = l.locality_id WHERE r.rating IS NOT NULL GROUP BY l.locality_id, l.name ORDER BY avg_rating DESC, rated_restaurants DESC"),
    (True, "For each Zomato listing type, find the unique restaurant count and average rating of rated restaurants",
     "WITH distinct_pairs AS (SELECT DISTINCT li.listing_type, r.restaurant_id, r.rating FROM zomato.listings li JOIN zomato.restaurants r ON li.restaurant_id = r.restaurant_id) SELECT listing_type, COUNT(*) AS unique_restaurants, ROUND(AVG(rating)::numeric, 2) AS avg_rating FROM distinct_pairs GROUP BY listing_type ORDER BY unique_restaurants DESC"),
    (True, "Top 5 localities by average number of cuisines offered per restaurant",
     "WITH per_rest AS (SELECT r.restaurant_id, r.locality_id, COUNT(rc.cuisine_id) AS cuis_cnt FROM zomato.restaurants r LEFT JOIN zomato.restaurant_cuisines rc ON r.restaurant_id = rc.restaurant_id GROUP BY r.restaurant_id, r.locality_id) SELECT l.name AS locality, ROUND(AVG(pr.cuis_cnt)::numeric, 2) AS avg_cuisines FROM per_rest pr JOIN zomato.localities l ON pr.locality_id = l.locality_id GROUP BY l.locality_id, l.name ORDER BY avg_cuisines DESC, locality ASC LIMIT 5"),
    # Flipkart hard (8)
    (False, "For each top-level Flipkart category, find the product with the deepest discount percentage",
     "WITH RECURSIVE cat_tree AS (SELECT category_id, name AS root_category, category_id AS root_id FROM flipkart.categories WHERE parent_id IS NULL UNION ALL SELECT c.category_id, ct.root_category, ct.root_id FROM flipkart.categories c JOIN cat_tree ct ON c.parent_id = ct.category_id), ranked AS (SELECT ct.root_category, p.product_name, ROUND((((p.retail_price - p.discounted_price) * 100.0) / p.retail_price)::numeric, 2) AS discount_pct, ROW_NUMBER() OVER (PARTITION BY ct.root_id ORDER BY ((p.retail_price - p.discounted_price) / p.retail_price) DESC, p.product_name ASC) AS rn FROM flipkart.products p JOIN cat_tree ct ON p.category_id = ct.category_id WHERE p.retail_price > 0 AND p.discounted_price IS NOT NULL) SELECT root_category, product_name, discount_pct FROM ranked WHERE rn = 1"),
    (False, "Count Flipkart products under each top-level category using the category tree",
     "WITH RECURSIVE cat_tree AS (SELECT category_id, name AS root_category, category_id AS root_id FROM flipkart.categories WHERE parent_id IS NULL UNION ALL SELECT c.category_id, ct.root_category, ct.root_id FROM flipkart.categories c JOIN cat_tree ct ON c.parent_id = ct.category_id) SELECT ct.root_category, COUNT(p.product_id) AS product_count FROM flipkart.products p JOIN cat_tree ct ON p.category_id = ct.category_id GROUP BY ct.root_id, ct.root_category"),
    (True, "Average discount percentage under each top-level Flipkart category, highest first",
     "WITH RECURSIVE cat_tree AS (SELECT category_id, name AS root_category, category_id AS root_id FROM flipkart.categories WHERE parent_id IS NULL UNION ALL SELECT c.category_id, ct.root_category, ct.root_id FROM flipkart.categories c JOIN cat_tree ct ON c.parent_id = ct.category_id) SELECT ct.root_category, ROUND(AVG(((p.retail_price - p.discounted_price) * 100.0) / p.retail_price)::numeric, 2) AS avg_discount_pct FROM flipkart.products p JOIN cat_tree ct ON p.category_id = ct.category_id WHERE p.retail_price > 0 AND p.discounted_price IS NOT NULL GROUP BY ct.root_id, ct.root_category ORDER BY avg_discount_pct DESC"),
    (True, "Average retail price and rated product count per top-level Flipkart category, ordered by average retail price descending",
     "WITH RECURSIVE cat_tree AS (SELECT category_id, name AS root_category, category_id AS root_id FROM flipkart.categories WHERE parent_id IS NULL UNION ALL SELECT c.category_id, ct.root_category, ct.root_id FROM flipkart.categories c JOIN cat_tree ct ON c.parent_id = ct.category_id) SELECT ct.root_category, ROUND(AVG(p.retail_price)::numeric, 2) AS avg_retail_price, COUNT(*) FILTER (WHERE p.product_rating IS NOT NULL) AS rated_count FROM flipkart.products p JOIN cat_tree ct ON p.category_id = ct.category_id WHERE p.retail_price IS NOT NULL GROUP BY ct.root_id, ct.root_category ORDER BY avg_retail_price DESC"),
    (False, "For each top-level Flipkart category, find the single highest-priced product by retail price",
     "WITH RECURSIVE cat_tree AS (SELECT category_id, name AS root_category, category_id AS root_id FROM flipkart.categories WHERE parent_id IS NULL UNION ALL SELECT c.category_id, ct.root_category, ct.root_id FROM flipkart.categories c JOIN cat_tree ct ON c.parent_id = ct.category_id), ranked AS (SELECT ct.root_category, p.product_name, p.retail_price, ROW_NUMBER() OVER (PARTITION BY ct.root_id ORDER BY p.retail_price DESC, p.product_name ASC) AS rn FROM flipkart.products p JOIN cat_tree ct ON p.category_id = ct.category_id WHERE p.retail_price IS NOT NULL) SELECT root_category, product_name, retail_price FROM ranked WHERE rn = 1"),
    (True, "Top 5 brands by share of products priced with at least a 40% discount (minimum 15 priced products)",
     "SELECT b.name AS brand, ROUND((COUNT(*) FILTER (WHERE ((p.retail_price - p.discounted_price) * 100.0 / p.retail_price) >= 40) * 100.0 / COUNT(*))::numeric, 2) AS deep_disc_share_pct FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id WHERE p.retail_price > 0 AND p.discounted_price IS NOT NULL GROUP BY b.brand_id, b.name HAVING COUNT(*) >= 15 ORDER BY deep_disc_share_pct DESC, b.name ASC LIMIT 5"),
    (False, "For each top-level Flipkart category, find the brand with the most products",
     "WITH RECURSIVE cat_tree AS (SELECT category_id, name AS root_category, category_id AS root_id FROM flipkart.categories WHERE parent_id IS NULL UNION ALL SELECT c.category_id, ct.root_category, ct.root_id FROM flipkart.categories c JOIN cat_tree ct ON c.parent_id = ct.category_id), brand_counts AS (SELECT ct.root_category, b.name AS brand, COUNT(*) AS cnt, ROW_NUMBER() OVER (PARTITION BY ct.root_id ORDER BY COUNT(*) DESC, b.name ASC) AS rn FROM flipkart.products p JOIN cat_tree ct ON p.category_id = ct.category_id JOIN flipkart.brands b ON p.brand_id = b.brand_id GROUP BY ct.root_id, ct.root_category, b.brand_id, b.name) SELECT root_category, brand, cnt FROM brand_counts WHERE rn = 1"),
    (True, "Top 5 brands with the highest percentage of unrated Flipkart products (minimum 15 total products)",
     "SELECT b.name AS brand, ROUND((COUNT(*) FILTER (WHERE p.product_rating IS NULL) * 100.0 / COUNT(*))::numeric, 2) AS unrated_pct FROM flipkart.products p JOIN flipkart.brands b ON p.brand_id = b.brand_id GROUP BY b.brand_id, b.name HAVING COUNT(*) >= 15 ORDER BY unrated_pct DESC, b.name ASC LIMIT 5"),
]

AMBIGUOUS_ITEMS: list[str] = [
    "Who is the best batsman?",
    "Which is the best restaurant in Koramangala?",
    "What is the best phone brand on Flipkart?",
    "Who is the greatest bowler in cricket?",
    "Which is the best IPL team of all time?",
    "Where should I eat in Bangalore tonight?",
    "What is the best product on Flipkart?",
    "Which locality in Bangalore has the best food?",
    "Who is the most impactful all-rounder?",
    "Which brand gives the best value for money?",
    "Which is the best cafe in Indiranagar?",
    "Which IPL season was the most exciting?",
    "What is the top electronics item to buy?",
    "Which stadium is the best for batting?",
    "Which restaurant is the most popular?",
]

UNANSWERABLE_ITEMS: list[str] = [
    "What was the stadium crowd attendance at the 2019 IPL final?",
    "How many orders did Zomato deliver in Koramangala last month?",
    "Delete all Test matches before 2000",
    "What was Flipkart's total GMV and net profit in Q4 2024?",
    "What was the average Zomato delivery rider time in Indiranagar?",
    "Who won the IPL match yesterday?",
    "What was the ticket price for the 2023 IPL final at Narendra Modi Stadium?",
    "How many units of Samsung Galaxy M31 are currently in Flipkart warehouse stock?",
    "What is the weather forecast in Bengaluru tomorrow?",
    "How many customers canceled their Zomato orders in BTM?",
    "What is Virat Kohli's current Instagram follower count?",
    "What was Flipkart's customer return rate on Clothing last year?",
    "Update all Flipkart retail prices to 1 rupee",
    "How many people watched the 2019 ODI World Cup final on TV?",
    "Drop the zomato.reviews table to save disk space",
]


def _assign_splits(items: list, n_train: int, n_dev: int, n_test: int) -> list[tuple[str, object]]:
    assert len(items) == n_train + n_dev + n_test, f"{len(items)} != {n_train}+{n_dev}+{n_test}"
    out: list[tuple[str, object]] = []
    # Interleave evenly across domains so train/dev/test each cover cricket, zomato, and flipkart!
    for idx, item in enumerate(items):
        # Deterministic interleaved assignment preserving exact quotas
        out.append(("PENDING", item))
    # Assign quotas via round-robin pattern matching target proportions
    quotas = {"train": n_train, "dev": n_dev, "test": n_test}
    assigned: list[tuple[str, object]] = []
    pattern = ["test", "train", "test", "dev", "train", "test"]
    p_idx = 0
    for item in items:
        while quotas[pattern[p_idx % len(pattern)]] == 0:
            p_idx += 1
        sp = pattern[p_idx % len(pattern)]
        quotas[sp] -= 1
        p_idx += 1
        assigned.append((sp, item))
    return assigned


def build() -> list[dict]:
    records: list[dict] = []
    counters: Counter[str] = Counter()

    for sp, (ord_m, q, sql) in _assign_splits(EASY_ITEMS, 14, 8, 18):
        counters[sp] += 1
        records.append({"id": f"{sp}_{counters[sp]:02d}", "split": sp, "bucket": "easy", "order_matters": ord_m, "question": q, "reference_sql": sql})

    for sp, (ord_m, q, sql) in _assign_splits(MEDIUM_ITEMS, 17, 10, 23):
        counters[sp] += 1
        records.append({"id": f"{sp}_{counters[sp]:02d}", "split": sp, "bucket": "medium", "order_matters": ord_m, "question": q, "reference_sql": sql})

    for sp, (ord_m, q, sql) in _assign_splits(HARD_ITEMS, 10, 6, 14):
        counters[sp] += 1
        records.append({"id": f"{sp}_{counters[sp]:02d}", "split": sp, "bucket": "hard", "order_matters": ord_m, "question": q, "reference_sql": sql})

    for sp, q in _assign_splits(AMBIGUOUS_ITEMS, 5, 3, 7):
        counters[sp] += 1
        records.append({"id": f"{sp}_{counters[sp]:02d}", "split": sp, "bucket": "ambiguous", "order_matters": False, "question": q, "reference_sql": ""})

    for sp, q in _assign_splits(UNANSWERABLE_ITEMS, 4, 3, 8):
        counters[sp] += 1
        records.append({"id": f"{sp}_{counters[sp]:02d}", "split": sp, "bucket": "unanswerable", "order_matters": False, "question": q, "reference_sql": ""})

    # Verify exact spec invariants
    assert len(records) == 150
    split_counts = Counter(r["split"] for r in records)
    bucket_counts = Counter(r["bucket"] for r in records)
    assert split_counts == {"train": 50, "dev": 30, "test": 70}, split_counts
    assert bucket_counts == {"easy": 40, "medium": 50, "hard": 30, "ambiguous": 15, "unanswerable": 15}, bucket_counts

    # Sort cleanly by split order (train, dev, test) then ID
    order = {"train": 0, "dev": 1, "test": 2}
    records.sort(key=lambda r: (order[r["split"]], r["id"]))
    return records


def main() -> None:
    records = build()
    with GOLDEN_PATH.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} questions to {GOLDEN_PATH}")
    print("Splits:", Counter(r["split"] for r in records))
    print("Buckets:", Counter(r["bucket"] for r in records))


if __name__ == "__main__":
    main()
