# NYC Eviction Risk Predictor

Flags NYC residential buildings (3+ units) likely to see a marshal-executed eviction
in the next two quarters, so legal aid and tenant organizers can reach households
before a case reaches housing court. Every score comes with the factors behind it.

**Live app:** https://nyc-eviction-risk.onrender.com · API docs at [/docs](https://nyc-eviction-risk.onrender.com/docs) (free instance: the first visit after a while can take about a minute to wake up)

## Status (final)

| Stage | State |
|---|---|
| Data pipeline (DOI evictions, 311 HPD complaints, HPD violations, PLUTO) | done |
| Building x quarter feature panel, time-based split | done |
| Baselines: size only, hand rule, logistic regression | done |
| XGBoost + SHAP explanations (deployed model) | done |
| PyTorch MLP comparison | done (ties XGBoost; trees kept for explanations) |
| Per-unit Poisson model (size-fair ranking) | done |
| Scoring API (FastAPI) + web app (search, building page, map, outreach list) | done |
| Docker image + Render blueprint | done |
| ACS rent burden | code ready, needs `CENSUS_API_KEY` |
| ACRIS ownership changes, DOB permits | not done (future work) |

## Results (held-out test year, 2025Q2–2026Q1)

690k building-quarters, positive rate 2.5%. Precision@k is computed per quarter
(the top-k list an outreach team would get) and averaged.

| Model | AUC-ROC | Avg precision | Precision@100 | Precision@500 |
|---|---|---|---|---|
| Size only (rank by units) | 0.856 | 0.180 | 0.650 | 0.445 |
| Hand rule (past evictions + violations + heat) | 0.855 | 0.220 | 0.560 | 0.446 |
| Logistic regression | 0.902 | 0.311 | 0.880 | 0.658 |
| MLP (PyTorch, 2 hidden layers) | 0.908 | 0.332 | 0.890 | 0.718 |
| **XGBoost (deployed)** | **0.908** | **0.332** | **0.903** | **0.712** |
| XGBoost Poisson, expected count | 0.908 | 0.332 | 0.878 | 0.724 |

* 47% of test evictions are in buildings with **no eviction in the prior 2 years**.
  On those, XGBoost's top-500 precision is 20% vs 11% for size alone (base rate 1.2%).
* Within each size band (3–10, 11–50, 51+ units), XGBoost beats both baselines;
  in 3–10 unit buildings its top-200 precision is 8.1% vs a 0.6% base rate.
* Ranking by the per-unit model puts small buildings on the list and reaches about
  4x more evictions per apartment on the list (19 vs 5 per 1,000 units), at a lower
  hit rate per building.

Full numbers: `models/meta.json`, `models/analysis.json`, `models/final_results.json`;
figures in `reports/figures/`.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=src
.venv/bin/python -m eviction_risk.ingest      # ~10 min; optional: CENSUS_API_KEY, SOCRATA_APP_TOKEN
.venv/bin/python -m eviction_risk.features    # -> data/processed/panel.parquet
.venv/bin/python -m eviction_risk.train       # -> models/, reports/figures/
.venv/bin/python -m eviction_risk.analysis    # baselines, cold start, ablation
.venv/bin/python -m eviction_risk.final_models  # MLP + per-unit model -> models/
.venv/bin/python -m eviction_risk.score       # -> data/processed/scores_latest.parquet, scores_app.parquet
.venv/bin/uvicorn api.main:app --reload       # app at http://localhost:8000, docs at /docs
```

## Design

* **Unit of prediction:** building (BBL) x quarter. Features use only data up to the end of
  quarter t; label = any residential eviction executed in t+1..t+2.
* **Split:** train 2018Q4–2019Q2 and 2022Q2–2023Q4, validate 2024Q2–2024Q4, test
  2025Q2–2026Q1. Quarters whose label windows overlap the COVID moratorium are dropped,
  and each split starts two quarters after the last one ends so label windows never overlap.
* **Features:** trailing 1q/4q counts of 311 heat/hot water and other HPD complaints,
  HPD violations by class (A/B/C), per-unit intensities, past evictions (4q/8q),
  census-tract eviction/complaint/violation rates, building attributes from PLUTO
  (units, year built, class, assessed value per unit, LLC owner, owner portfolio size),
  season.
* **Explanations:** per-building SHAP contributions from XGBoost, turned into short
  sentences (`src/eviction_risk/score.py`).

## Web app and API

`web/` is a plain HTML/JS frontend (Leaflet map, vendored) served by the FastAPI app.

| Endpoint | What it returns |
|---|---|
| `GET /api/buildings/{bbl}` | score, percentile, band, per-unit rate, owner, top reasons |
| `GET /api/search?q=...` | address (or BBL) search |
| `GET /api/top?borough=2&size=small&rank_by=per_unit` | outreach list |
| `GET /api/top.csv?...` | same list as CSV |
| `GET /api/map?min_band=high` | compact points for the map |
| `GET /api/stats`, `GET /api/model` | citywide summary; splits, metrics, features |

## Deploy

The image only needs `api/`, `web/`, three JSON files in `models/` and
`data/processed/scores_app.parquet` (about 280 MB RAM at runtime).

```bash
docker build -t eviction-risk . && docker run -p 8000:8000 eviction-risk
```

On Render: push this repo to GitHub, then open
`https://render.com/deploy?repo=<repo URL>`; `render.yaml` sets up a free Docker web service.

## Known limitations

* The label is **executed** evictions (DOI), not court filings. Filings are far more common
  but are not on NYC Open Data.
* Buildings with 1–2 units (about 23% of evictions) are out of scope: HPD complaint and
  violation data mainly cover multiple dwellings.
* The label is "any eviction in the building", so size is the strongest driver. The app offers
  a size filter and a per-unit ranking so small buildings are not crowded out.
* Ownership changes (ACRIS), building permits and Census rent burden are not in the model;
  they are the next data to add (the ACS code is in `ingest.py` and needs a Census key).
* Scores describe buildings, not people. They are for directing outreach and legal help,
  never for screening tenants.
* The 2022–2023 recovery after the moratorium sits in training and may understate the
  current base rate.
