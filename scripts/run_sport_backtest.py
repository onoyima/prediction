"""Walk-forward backtests for the tennis and basketball engines, with ensemble + selection reports.

    python scripts/run_sport_backtest.py tennis --tour atp --from 2010 --to 2025 --test-from 2018-01-01
    python scripts/run_sport_backtest.py basketball --csv data/historical/nba_games.csv --test-from 2021-10-01
    python scripts/run_sport_backtest.py tennis --synthetic      # smoke test without downloads
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import pandas as pd  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.evaluation import basketball_backtest as bb  # noqa: E402
from app.evaluation import metrics  # noqa: E402
from app.evaluation import tennis_backtest as tb  # noqa: E402
from app.evaluation.backtest import apply_calibration, tier_report, tier_report_by_market  # noqa: E402
from app.predictions.engine import select  # noqa: E402
from app.processors import basketball_games  # noqa: E402
from app.processors.tennis_sackmann import load_files  # noqa: E402
from models.ensemble.stacking import stack  # noqa: E402


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sport", choices=["tennis", "basketball"])
    ap.add_argument("--tour", default="atp")
    ap.add_argument("--from", dest="first", type=int, default=2010)
    ap.add_argument("--to", dest="last", type=int, default=2025)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--test-from")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    settings = get_settings()
    lines: list[str] = []

    if args.sport == "tennis":
        if args.synthetic:
            matches = tb.simulate_tour(n_players=120, years=6, seed=0)
        else:
            raw = settings.raw_dir / "tennis-sackmann" / args.tour
            matches = load_files([raw / f"{args.tour}_matches_{y}.csv" for y in range(args.first, args.last + 1)],
                                 args.tour)
        if matches.empty:
            sys.exit("no data: run scripts/download_tennis.py first")
        test_from = args.test_from or matches["start_at"].quantile(0.5)
        preds = tb.predict_markets(matches, test_from)
        s = tb.summary(preds)
        cal = apply_calibration(preds, min_samples=1000)
        cal["n_home"], cal["n_away"] = preds["n_home"], preds["n_away"]
        cand = select(cal.rename(columns={"probability": "p"}), probability_col="p").rename(columns={"p": "probability"})
        lines += ["## Summary (Elo, uncalibrated)", "```json", json.dumps(s, indent=2, default=str), "```",
                  "## Tier hit rates after calibration and selection rules", md(tier_report(cand)),
                  "## Tier A composition", md(tier_report_by_market(cand, "A"))]
    else:
        if args.synthetic:
            games = basketball_games.parse_games(bb.simulate_season(seasons=4, seed=0))
        else:
            if not args.csv:
                sys.exit("--csv is required for basketball (see backend/app/processors/basketball_games.py)")
            games = basketball_games.load_csv(args.csv)
        test_from = args.test_from or games["tipoff_at"].quantile(0.4)
        preds = bb.walk_forward(games, test_from)
        s = bb.summary(preds)
        h2h = preds[preds["market"] == "h2h"]
        ens = stack(h2h)
        cand = select(ens)
        y = ens.loc[ens.selection == "home", "outcome"].astype(float)
        e = ens[ens.selection == "home"]
        s["winner_ensemble"] = {"brier": metrics.brier(e["ensemble"], y), "log_loss": metrics.log_loss(e["ensemble"], y),
                                "ece": metrics.expected_calibration_error(e["ensemble"], y)}
        cand = cand.rename(columns={"ensemble": "probability"})
        lines += ["## Summary", "```json", json.dumps(s, indent=2, default=str), "```",
                  "## Ensemble tier hit rates after selection rules", md(tier_report(cand)),
                  "## Rejection reasons", md(cand.explode("reasons")["reasons"].value_counts().rename_axis("reason")
                                             .reset_index())]
    name = f"{args.sport}_{'synthetic' if args.synthetic else 'real'}"
    out = settings.processed_dir / "backtests" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(f"# {args.sport} backtest ({name})\n\n" + "\n\n".join(lines))
    print("\n\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
