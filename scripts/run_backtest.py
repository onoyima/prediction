"""Walk-forward Dixon-Coles backtest with calibration and market-benchmark reporting.

    python scripts/run_backtest.py --source football-data --divisions E0 --from 2015 --to 2024 --test-from 2019-07-01
    python scripts/run_backtest.py --source openfootball --leagues en.1 --from 2015 --to 2024 --test-from 2019-07-01

Writes predictions.csv, summary.json and report.md under data/processed/backtests/<name>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import pandas as pd  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.evaluation import metrics  # noqa: E402
from app.evaluation.backtest import (  # noqa: E402
    BacktestConfig,
    apply_calibration,
    attach_market,
    paper_betting,
    summary,
    tier_report,
    tier_report_by_market,
    walk_forward,
)
from app.processors.datasets import load_football_data_uk, load_openfootball  # noqa: E402


def fmt(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f") if hasattr(df, "to_markdown") else df.to_string(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["football-data", "openfootball"], default="football-data")
    ap.add_argument("--divisions", nargs="+", default=["E0"])
    ap.add_argument("--leagues", nargs="+", default=["en.1"])
    ap.add_argument("--from", dest="first", type=int, default=2015)
    ap.add_argument("--to", dest="last", type=int, default=2024)
    ap.add_argument("--test-from", required=True, help="first prediction date, e.g. 2019-07-01")
    ap.add_argument("--window-days", type=int, default=3 * 365)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-calibration", action="store_true", help="skip walk-forward isotonic calibration")
    args = ap.parse_args()

    raw = get_settings().raw_dir
    if args.source == "football-data":
        matches, odds, notes = load_football_data_uk(raw, args.divisions, args.first, args.last)
    else:
        matches, _, notes = load_openfootball(raw, args.leagues, args.first, args.last)
        odds = None
    for n in notes:
        print(n)
    if matches.empty:
        sys.exit("no data: run scripts/download_football.py first")

    cfg = BacktestConfig(window_days=args.window_days)
    preds = walk_forward(matches, args.test_from, config=cfg)
    raw_p = attach_market(preds, odds, cfg)
    if not args.no_calibration:
        preds = apply_calibration(preds)
    p = attach_market(preds, odds, cfg)
    s = summary(p, preds)
    s_raw = summary(raw_p, preds)
    tiers_raw = tier_report(raw_p, only_selected=False)
    tiers_all = tier_report(p, only_selected=False)
    tier_a_markets = tier_report_by_market(p, "A")
    tiers_sel = tier_report(p, only_selected=True)
    bets = paper_betting(p) if odds is not None else {"bets": 0, "note": "no odds in this source"}
    rel = metrics.reliability_table(p["probability"], p["outcome"].astype(float), 10)
    rel_raw = metrics.reliability_table(raw_p["probability"], raw_p["outcome"].astype(float), 10)

    comps = args.divisions if args.source == "football-data" else args.leagues
    name = args.name or f"{args.source}_{'-'.join(comps)}_{args.test_from}"
    calib = "none" if args.no_calibration else "walk-forward isotonic per market (fit on earlier settled results only)"
    out = get_settings().processed_dir / "backtests" / name
    out.mkdir(parents=True, exist_ok=True)
    p.to_csv(out / "predictions.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "summary": s,
                "summary_raw": s_raw,
                "paper_betting": bets,
                "config": {"window_days": cfg.window_days, "step_days": cfg.step_days, "rules": cfg.rules.__dict__},
            },
            indent=2,
            default=str,
        )
    )
    report = [
        f"# Backtest: {name}",
        "",
        f"Model: Dixon-Coles, refit every {cfg.step_days} days on a {cfg.window_days}-day window, "
        f"predictions from {args.test_from}.",
        "",
        f"Calibration: {calib}.",
        "",
        "Caveat: hit-rate intervals treat predictions as independent. Several markets come from the same",
        "match, so the true uncertainty is wider than shown.",
        "",
        "## Headline metrics (calibrated)",
        "```json",
        json.dumps(s, indent=2, default=str),
        "```",
        "",
        "## Headline metrics (raw Dixon-Coles)",
        "```json",
        json.dumps(s_raw, indent=2, default=str),
        "```",
        "",
        "## Tier hit rates, raw model, all predictions",
        fmt(tiers_raw),
        "",
        "## Tier hit rates, calibrated, all predictions (no selection rules)",
        fmt(tiers_all),
        "",
        "## Tier hit rates, after selection rules",
        fmt(tiers_sel),
        "",
        "## What Tier A is made of (selected, calibrated)",
        fmt(tier_a_markets),
        "",
        "## Reliability, raw model (all markets)",
        fmt(rel_raw),
        "",
        "## Reliability, calibrated (all markets)",
        fmt(rel),
        "",
        "## Paper betting (flat 1 unit, EV >= 3%, decision-book pre-match odds)",
        "```json",
        json.dumps(bets, indent=2),
        "```",
    ]
    (out / "report.md").write_text("\n".join(report))
    print("\n" + "\n".join(report))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
