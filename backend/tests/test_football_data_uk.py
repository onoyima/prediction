import numpy as np
import pandas as pd
from app.processors import football_data_uk as fd
from app.processors.validation import validate_matches, validate_odds


def test_parse_matches(sample_csv):
    matches, odds = fd.load_file(sample_csv, "2324")
    # the Everton row has no score and the trailing row is empty: both dropped
    assert list(matches["home_team"]) == ["Burnley", "Arsenal", "Bournemouth", "Brighton"]
    first = matches.iloc[0]
    # 20:00 UK summer time is 19:00 UTC
    assert first["kickoff_at"] == pd.Timestamp("2023-08-11 19:00", tz="UTC")
    assert first["kickoff_time_known"]
    assert first["result_available_at"] > first["kickoff_at"]
    assert first["home_shots"] == 6 and first["away_shots_on_target"] == 8
    # missing time -> unknown, result only assumed known at end of that UK day
    brighton = matches.iloc[3]
    assert not brighton["kickoff_time_known"]
    assert brighton["result_available_at"] == pd.Timestamp("2023-08-12 23:00", tz="UTC")
    assert matches["match_id"].is_unique


def test_parse_odds(sample_csv):
    matches, odds = fd.load_file(sample_csv, "2324")
    burnley = matches.iloc[0]["match_id"]
    o = odds[odds["match_id"] == burnley]
    pin_close = o[(o.bookmaker == "pinnacle") & (o.market == "1x2") & (o.snapshot_type == "closing")]
    assert dict(zip(pin_close.selection, pin_close.decimal_odds)) == {"home": 9.46, "draw": 5.88, "away": 1.34}
    ou = o[(o.bookmaker == "bet365") & (o.market == "ou") & (o.snapshot_type == "pre_match")]
    assert set(ou.selection) == {"over", "under"} and (ou.line == 2.5).all()
    ah = o[(o.bookmaker == "pinnacle") & (o.market == "ah") & (o.snapshot_type == "closing")]
    assert dict(zip(ah.selection, ah.line)) == {"home": 1.75, "away": -1.75}
    # every price is stamped no later than kick-off and flagged as an estimate
    assert (o["available_at"] <= matches.iloc[0]["kickoff_at"]).all()
    assert o["available_at_estimated"].all()


def test_validation_passes_on_clean_sample(sample_csv):
    matches, odds = fd.load_file(sample_csv, "2324")
    clean, rep = validate_matches(matches)
    assert rep.ok and len(clean) == 4
    assert rep.warnings.get("kickoff_time_unknown") == 1
    clean_o, rep_o = validate_odds(odds, clean)
    assert rep_o.ok and len(clean_o) == len(odds)


def test_validation_catches_errors(sample_csv):
    matches, odds = fd.load_file(sample_csv, "2324")
    bad = matches.copy()
    bad.loc[0, "hthg"] = 5  # more than the full-time score
    bad.loc[1, "away_team"] = bad.loc[1, "home_team"]
    bad = pd.concat([bad, bad.iloc[[2]]])  # duplicate
    clean, rep = validate_matches(bad.reset_index(drop=True))
    assert rep.errors["half_time_exceeds_full_time"] == 1
    assert rep.errors["same_team_both_sides"] == 1
    assert rep.errors["duplicate_match_id"] == 1
    assert len(clean) == 2

    o = odds.copy()
    o.loc[o.index[0], "decimal_odds"] = 0.9
    o.loc[o.index[1], "available_at"] = o.loc[o.index[1], "available_at"] + pd.Timedelta(hours=1)
    clean_o, rep_o = validate_odds(o, matches)
    assert rep_o.errors["odds_not_above_1"] == 1
    assert rep_o.errors["pre_match_odds_after_kickoff"] == 1


def test_legacy_column_names():
    df = pd.DataFrame(
        {
            "Div": ["E0"],
            "Date": ["15/08/15"],
            "HomeTeam": ["A"],
            "AwayTeam": ["B"],
            "FTHG": [1],
            "FTAG": [0],
            "BbMxH": [2.1],
            "BbMxD": [3.4],
            "BbMxA": [3.9],
            "BbAv>2.5": [1.9],
            "BbAv<2.5": [1.95],
        }
    )
    m = fd.parse_matches(df, "1516")
    o = fd.parse_odds(df, m)
    assert m.iloc[0]["kickoff_at"].date().isoformat() == "2015-08-14"  # midnight UK = 23:00 UTC previous day
    assert set(o["bookmaker"]) == {"market_max", "market_avg"}
    assert np.isclose(o[(o.bookmaker == "market_avg") & (o.selection == "over")]["decimal_odds"].iloc[0], 1.9)
