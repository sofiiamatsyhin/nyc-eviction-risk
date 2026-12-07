"""Model-backed features for the web app.

* What-if: re-score a building with the trained XGBoost model after changing its own records
  (for example, no heat complaints in the last year), and explain the new score with SHAP.
* Similar buildings: nearest neighbours in the model's feature space (standardized, log-scaled
  building, complaint, violation, eviction-history and neighborhood features).

Both use data/processed/features_app.parquet (the model inputs for the latest quarter) and
models/xgb.json, loaded once on first use.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features_app.parquet"
MODEL = ROOT / "models" / "xgb.json"
META = ROOT / "models" / "meta.json"

# Scenario id -> (label, function that edits one feature row in place)
def _no_heat(r):
    for c in ["c311_heat_1q", "c311_heat_4q", "c311_heat_trend", "c311_heat_4q_per_unit"]:
        r[c] = 0.0

def _no_other(r):
    for c in ["c311_other_1q", "c311_other_4q", "c311_other_4q_per_unit"]:
        r[c] = 0.0

def _viol_total(r):
    units = max(float(r["unitsres"]), 1.0)
    r["viol_total_4q"] = float(r["viol_A_4q"] + r["viol_B_4q"] + r["viol_C_4q"] + r["viol_other_4q"])
    r["viol_total_4q_per_unit"] = r["viol_total_4q"] / units
    r["viol_C_4q_per_unit"] = r["viol_C_4q"] / units

def _no_hazard(r):
    for c in ["viol_B_1q", "viol_B_4q", "viol_C_1q", "viol_C_4q"]:
        r[c] = 0.0
    _viol_total(r)

def _no_viol(r):
    for k in "ABC":
        r[f"viol_{k}_1q"] = r[f"viol_{k}_4q"] = 0.0
    r["viol_other_1q"] = r["viol_other_4q"] = 0.0
    _viol_total(r)

SCENARIOS = {
    "heat": ("No heat or hot-water complaints in the last year", _no_heat, "c311_heat_4q"),
    "complaints": ("No other housing complaints in the last year", _no_other, "c311_other_4q"),
    "hazard": ("No hazardous (class B and C) violations in the last year", _no_hazard, None),
    "violations": ("No HPD violations at all in the last year", _no_viol, "viol_total_4q"),
}

# Features that describe a building's situation, for "similar buildings" (log-scaled, standardized).
SIMILAR = ["unitsres", "yearbuilt", "numfloors", "assess_per_unit", "owner_is_llc", "owner_portfolio_size",
           "c311_heat_4q_per_unit", "c311_other_4q_per_unit", "viol_total_4q_per_unit", "viol_C_4q_per_unit",
           "prior_evictions_8q_per_unit", "tract_eviction_rate_4q", "tract_heat_rate_4q", "tract_viol_rate_4q"]
WEIGHTS = {"unitsres": 2.0}


@lru_cache
def _state():
    import xgboost as xgb

    meta = json.loads(META.read_text())
    feats = pd.read_parquet(FEATURES)
    feats["bbl"] = feats["bbl"].astype("int64")
    row_of = pd.Series(np.arange(len(feats)), index=feats["bbl"].to_numpy())
    booster = xgb.Booster()
    booster.load_model(MODEL)
    booster.set_param({"nthread": 1})

    Z = np.log1p(np.clip(feats[SIMILAR].to_numpy(dtype="float64"), 0, None))
    med = np.nanmedian(Z, axis=0)
    Z = np.where(np.isnan(Z), med[None, :], Z)
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    Z = ((Z - mu) / sd).astype("float32")
    for c, w in WEIGHTS.items():
        Z[:, SIMILAR.index(c)] *= w
    return {"meta": meta, "feats": feats, "row_of": row_of, "booster": booster, "Z": Z}


def _frame(rows: pd.DataFrame, meta) -> pd.DataFrame:
    X = rows[meta["features"]].copy()
    for c in meta["categorical"]:
        X[c] = pd.Categorical(X[c], categories=meta["categories"][c])
    return X


def _predict(X: pd.DataFrame):
    import xgboost as xgb
    st = _state()
    dm = xgb.DMatrix(X, enable_categorical=True)
    return st["booster"].predict(dm), st["booster"].predict(dm, pred_contribs=True)[:, :-1]


def _row(bbl: int):
    st = _state()
    if bbl not in st["row_of"].index:
        return None
    return st["feats"].iloc[[int(st["row_of"][bbl])]].reset_index(drop=True)


def scenarios_for(bbl: int) -> list[dict]:
    """Scenarios that would change something for this building (it has the records to remove)."""
    row = _row(bbl)
    if row is None:
        return []
    r = row.iloc[0]
    out = []
    for key, (label, _, col) in SCENARIOS.items():
        has = (r["viol_B_4q"] + r["viol_C_4q"] > 0) if key == "hazard" else (r[col] > 0)
        out.append({"id": key, "label": label, "available": bool(has)})
    return out


def what_if(bbl: int, changes: list[str], describe, risk_sorted: np.ndarray, bands: tuple[float, float]):
    row = _row(bbl)
    if row is None:
        return None
    st = _state()
    meta = st["meta"]
    edited = row.copy()
    r = edited.iloc[0].copy()
    applied = []
    for key in changes:
        if key in SCENARIOS:
            SCENARIOS[key][1](r)
            applied.append(key)
    edited.iloc[0] = r
    X = _frame(pd.concat([row, edited], ignore_index=True), meta)
    p, contrib = _predict(X)
    base, new = float(p[0]), float(p[1])
    feats = np.array(meta["features"])
    reasons = [{"feature": feats[i], "text": describe(feats[i], X.iloc[1][feats[i]])}
               for i in np.argsort(-contrib[1])[:4] if contrib[1][i] > 0]
    hi, med = bands
    band = lambda v: "high" if v >= hi else "medium" if v >= med else "low"
    pct = lambda v: round(100.0 * np.searchsorted(risk_sorted, v, side="right") / len(risk_sorted), 1)
    return {"bbl": str(bbl), "changes": applied,
            "base": {"risk_score": round(base * 100, 1), "risk_band": band(base), "risk_percentile": pct(base)},
            "scenario": {"risk_score": round(new * 100, 1), "risk_band": band(new), "risk_percentile": pct(new),
                         "reasons": reasons},
            "change_points": round((new - base) * 100, 1),
            "note": "Re-scored by the same XGBoost model with only this building's own records changed; "
                    "its size, owner and neighborhood stay the same."}


def similar(bbl: int, k: int = 5) -> list[tuple[int, float]]:
    st = _state()
    if bbl not in st["row_of"].index:
        return []
    i = int(st["row_of"][bbl])
    Z = st["Z"]
    d = np.sqrt(((Z - Z[i]) ** 2).sum(1))
    d[i] = np.inf
    idx = np.argpartition(d, k)[:k]
    idx = idx[np.argsort(d[idx])]
    return [(int(st["feats"]["bbl"].iloc[j]), float(d[j])) for j in idx]
