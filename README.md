# Sports Intelligence (private research system)

A local-first, multi-sport prediction research platform. This first slice covers
**Milestone 1 (data foundation)** and the start of the **football engine** from the
project blueprint.

> The 90–98% "Tier A" figure is a **research objective**, not a claim. Tiers are model
> probability bands. Whether a band actually wins at its stated rate is measured by
> chronological backtests (see `docs/backtests/`), and a high hit rate on its own does
> not mean profit. The system never places bets.

## What is here

| Area | Path | Notes |
|---|---|---|
| Collectors | `backend/app/collectors/` | football-data.co.uk (results, stats, odds incl. closing) and openfootball (CC0 results). Raw files are cached immutably with a SHA-256 sidecar. |
| Processing & validation | `backend/app/processors/` | Canonical match + long-format odds frames; validation drops impossible rows and reports suspicious ones. |
| Schema | `backend/app/database/models.py` | PostgreSQL (SQLite for quick runs/tests): sources, raw-file lineage, competitions, seasons, teams, fixtures, results, stats, bookmakers, odds snapshots, model versions, prediction runs, predictions, paper bets. |
| Leakage guard | `backend/app/features/asof.py` | Every time-dependent record has an `available_at`; models only see rows with `available_at <= prediction time`. |
| Odds maths | `backend/app/odds/margin.py` | Implied probability, margin removal (proportional, power, Shin), EV, closing-line value. |
| Football model | `backend/models/football/` | Dixon-Coles with time decay; derives 1X2, double chance, O/U 0.5–4.5, BTTS and team-goals markets from the score matrix. |
| Evaluation | `backend/app/evaluation/` | Walk-forward backtest, walk-forward isotonic calibration, Brier, log loss, ECE, reliability tables, tier hit rates with Wilson CIs, market benchmark, flat-stake paper betting. |
| Selection rules | `backend/app/predictions/selection.py` | Tiers A/B/C and rejection reasons (thin history, model–market disagreement, extreme probabilities). |
| Odds intelligence | `backend/app/odds/intelligence.py`, `backend/app/collectors/the_odds_api.py` | Best price per selection, margin-free consensus (Pinnacle first), per-book margins, pre-match→closing movement, EV, closing-line value. The Odds API collector stores timestamped snapshots (needs `ODDS_API_KEY`). Name matching across sources in `processors/names.py`. |
| Tennis engine | `backend/models/tennis/`, `backend/app/evaluation/tennis_backtest.py` | Sackmann ATP/WTA loader, surface-adjusted Elo (experience-based K), set-score distributions → match winner, first set, total sets, set handicap, correct set score. |
| Basketball engine | `backend/models/basketball/`, `backend/app/evaluation/basketball_backtest.py` | Generic game CSV loader, Elo with margin-of-victory and season regression, offence/defence points ratings → winner, spread and total probabilities. |
| Ensemble | `backend/models/ensemble/stacking.py` | Walk-forward logistic stacking on model logits (weights learned from earlier settled predictions), plus model disagreement. |
| Selection engine | `backend/app/predictions/engine.py` | Applies rejection rules (thin history, models disagree, market disagrees, no value, extreme probability) and explains every decision. |
| API | `backend/app/main.py` | FastAPI: `GET /health`, `GET /football/competitions`, `POST /football/predict` (supports `as_of` to reproduce a past prediction). |

Still to come: ML models (XGBoost/LightGBM) and a second football model for the
ensemble, lineups/injuries and the LLM news module, MLflow, live models and the dashboard.

### Tennis and basketball

```bash
python scripts/download_tennis.py --tour atp --from 2010 --to 2025
python scripts/run_sport_backtest.py tennis --tour atp --from 2010 --to 2025 --test-from 2018-01-01
# Basketball needs a games CSV (see backend/app/processors/basketball_games.py for the columns)
python scripts/run_sport_backtest.py basketball --csv data/historical/nba_games.csv --test-from 2021-10-01
# Either sport without any downloads (synthetic data, for a smoke test only):
python scripts/run_sport_backtest.py tennis --synthetic
```

## Quick start (MacBook)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt

# 1. Download free data (cached in data/raw, re-run is free)
python scripts/download_football.py --source football-data --divisions E0 SP1 D1 I1 F1 --from 2015 --to 2025
python scripts/download_football.py --source openfootball --leagues en.1 --from 2014 --to 2024

# 2. Walk-forward backtest (writes data/processed/backtests/<name>/report.md)
python scripts/run_backtest.py --source football-data --divisions E0 --from 2015 --to 2025 --test-from 2019-07-01

# 3. Optional: database + API
cp .env.example .env
docker compose up -d db
export DATABASE_URL=postgresql+psycopg://sports:sports@localhost:5432/sports
python scripts/ingest_football.py --divisions E0 --from 2015 --to 2025
cd backend && uvicorn app.main:app --reload    # http://localhost:8000/docs
```

Tests: `cd backend && pytest`

With the football-data.co.uk source the backtest also compares the model with the
de-margined closing market (Pinnacle where available) and runs a paper-betting
simulation on pre-match average odds.

## Leakage rules

* A result is usable from `result_available_at` (kick-off + 2.5 h, or the end of the
  match day when the kick-off time is unknown).
* football-data.co.uk "pre-match" odds were collected on the Friday/Tuesday before a
  game and "closing" odds at kick-off. Neither has an exact timestamp, so both are
  stamped with kick-off time (the latest they could have been seen) and flagged
  `available_at_estimated`.
* The walk-forward backtest refits every 7 days using only results known before that
  date, and a test asserts no training row is from the future.
* Calibration is also walk-forward: each week's calibrator only uses earlier, settled
  predictions.

## First result

`docs/backtests/epl-openfootball-2017-2025.md`: Premier League, 8 seasons predicted
out-of-sample (3,015 matches). Calibration is good overall (ECE ≈ 0.009 after
isotonic). Tier A selections won 93.3% of the time against a mean predicted 93.5%,
but they are almost all "over 0.5 goals" and similar markets with fair odds around
1.07, so the tier target is reachable mainly where there is little value. That is
the baseline later models and the odds layer must beat.

## Data sources and terms

* football-data.co.uk: free for personal research; check the site's terms before any
  other use. Be polite: files are cached and only re-fetched with `--refresh`.
* openfootball/football.json: CC0.
* Jeff Sackmann tennis_atp / tennis_wta: CC BY-NC-SA 4.0 (non-commercial, attribute).
* The Odds API: licensed odds via API key; respect your plan's credit limits.
* Paid providers (Sportmonks, API-SPORTS, Sportradar, The Odds API) are not wired yet.
  Bookmaker odds must come from permitted APIs, not scraping.
