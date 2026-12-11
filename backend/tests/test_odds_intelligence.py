import numpy as np
import pandas as pd
from app.collectors.the_odds_api import load_snapshot
from app.odds.intelligence import best_prices, book_margins, closing_line_value, consensus, movement, value_table
from app.processors import football_data_uk as fd
from app.processors.names import link_events, normalise


def test_consensus_prefers_pinnacle_closing(sample_csv):
    matches, odds = fd.load_file(sample_csv, "2324")
    c = consensus(odds, "closing")
    burnley = matches.iloc[0]["match_id"]
    x = c[(c.match_id == burnley) & (c.market == "1x2")]
    assert (x["consensus_source"] == "pinnacle").all()
    assert np.isclose(x["consensus_probability"].sum(), 1)


def test_best_prices_ignore_aggregates(sample_csv):
    _, odds = fd.load_file(sample_csv, "2324")
    b = best_prices(odds, "pre_match")
    assert not b["best_bookmaker"].isin(["market_max", "market_avg"]).any()
    one = b[(b.market == "1x2") & (b.selection == "home")].iloc[0]
    assert one["n_books"] >= 2


def test_margins_and_movement(sample_csv):
    _, odds = fd.load_file(sample_csv, "2324")
    mg = book_margins(odds)
    assert (mg["overround"] > 1).all()
    mv = movement(odds)
    assert {"delta", "significant_move"} <= set(mv.columns)
    assert np.allclose(mv.groupby(["match_id", "market", "line_key"])["delta"].sum(), 0, atol=1e-9)


def test_value_table_and_clv(sample_csv):
    matches, odds = fd.load_file(sample_csv, "2324")
    mid = matches.iloc[2]["match_id"]  # Bournemouth v West Ham
    model = pd.DataFrame([{"match_id": mid, "market": "1x2", "selection": "away", "line": None, "probability": 0.40}])
    v = value_table(model, odds)
    assert len(v) == 1
    assert np.isclose(v["ev_best"].iloc[0], 0.40 * v["best_odds"].iloc[0] - 1)
    assert v["edge"].iloc[0] > 0
    assert np.isclose(closing_line_value([2.2], [0.5])[0], 0.1)


def test_odds_api_parse_and_link(sample_csv):
    events, odds = load_snapshot(sample_csv.parent / "odds_api_sample.json")
    assert len(events) == 1 and len(odds) == 8
    assert not odds["available_at_estimated"].any()
    assert set(odds[odds.market == "1x2"].selection) == {"home", "draw", "away"}
    assert (odds["available_at"] < events["commence_at"].iloc[0]).all()
    matches, _ = fd.load_file(sample_csv, "2324")
    link = link_events(events, matches)
    assert link.iloc[0]["match_id"] == matches.iloc[1]["match_id"]  # Arsenal v Nott'm Forest


def test_normalise():
    assert normalise("Nott'm Forest") == normalise("Nottingham Forest FC")
    assert normalise("Man United") == normalise("Manchester United FC")
    assert normalise("Brighton & Hove Albion") == normalise("Brighton")
