"""Score every building for the latest quarter and attach plain-language reasons.

Writes data/processed/scores_latest.parquet, which the API serves.

Usage:
    python -m eviction_risk.score
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import LABEL_QUARTERS, MODELS, PROCESSED, RAW
from .reasons import describe

def risk_band(p: np.ndarray, high: float, medium: float) -> np.ndarray:
    return np.select([p >= high, p >= medium], ["high", "medium"], "low")


def main() -> None:
    meta = json.loads((MODELS / "meta.json").read_text())
    model = xgb.XGBClassifier()
    model.load_model(MODELS / "xgb.json")
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    latest = panel[panel["qid"] == panel["qid"].max()].copy()

    X = latest[meta["features"]].copy()
    for c in meta["categorical"]:
        X[c] = pd.Categorical(X[c], categories=meta["categories"][c])
    dm = xgb.DMatrix(X, enable_categorical=True)
    latest["risk"] = model.get_booster().predict(dm)
    contrib = model.get_booster().predict(dm, pred_contribs=True)[:, :-1]

    # Bands relative to the citywide distribution: top 2% high, next 8% medium.
    hi, med = np.quantile(latest["risk"], [0.98, 0.90])
    latest["band"] = risk_band(latest["risk"].to_numpy(), hi, med)
    latest["risk_percentile"] = latest["risk"].rank(pct=True).mul(100).round(1)

    feats = np.array(meta["features"])
    reasons = []
    for row_c, (_, row) in zip(contrib, latest.iterrows()):
        top = np.argsort(-row_c)[:4]
        reasons.append([{"feature": feats[i], "value": None if pd.isna(row[feats[i]]) else
                         (float(row[feats[i]]) if not isinstance(row[feats[i]], str) else row[feats[i]]),
                         "contribution": round(float(row_c[i]), 4),
                         "text": describe(feats[i], row[feats[i]])}
                        for i in top if row_c[i] > 0])
    latest["reasons"] = [json.dumps(r) for r in reasons]

    # Size band and percentile within it, so small buildings can be compared fairly.
    latest["size_band"] = pd.cut(latest["unitsres"], [0, 10, 50, np.inf],
                                 labels=["small", "medium", "large"]).astype(str)
    latest["size_band_percentile"] = (latest.groupby("size_band")["risk"].rank(pct=True)
                                      .mul(100).round(1))

    # Per-unit model (final_models.py): expected evictions and evictions per 100 units.
    rate_path = MODELS / "xgb_rate.json"
    if rate_path.exists():
        booster = xgb.Booster()
        booster.load_model(rate_path)
        units = latest["unitsres"].clip(lower=1).to_numpy(dtype="float64")
        drate = xgb.DMatrix(X, enable_categorical=True, base_margin=np.log(units))
        latest["expected_evictions"] = booster.predict(drate)
        latest["rate_per_100_units"] = 100 * latest["expected_evictions"] / units
        latest["rate_percentile"] = latest["rate_per_100_units"].rank(pct=True).mul(100).round(1)

    # Owner name for organizers (landlord-level outreach).
    pluto = pd.read_parquet(RAW / "pluto.parquet", columns=["bbl", "ownername"])
    pluto["bbl"] = pd.to_numeric(pluto["bbl"], errors="coerce").round().astype("Int64")
    owners = pluto.dropna(subset=["bbl"]).drop_duplicates("bbl").set_index("bbl")["ownername"]
    latest["owner"] = latest["bbl"].map(owners).fillna("")

    keep = ["bbl", "address", "zipcode", "boro", "tract", "unitsres", "latitude", "longitude",
            "period", "risk", "risk_percentile", "band", "reasons", "size_band",
            "size_band_percentile", "expected_evictions", "rate_per_100_units", "rate_percentile",
            "owner", "owner_portfolio_size", "prior_evictions_8q"]
    keep = [c for c in keep if c in latest]
    out = latest[keep].sort_values("risk", ascending=False)
    out.to_parquet(PROCESSED / "scores_latest.parquet", index=False)

    # Slim copy for the web app: reasons as plain sentences, no unused columns, so the
    # deployed API fits a 512 MB free-tier instance.
    app = out.drop(columns=["tract"]).copy()
    app["reasons"] = [json.dumps([x["text"] for x in json.loads(r)]) for r in app["reasons"]]
    app.to_parquet(PROCESSED / "scores_app.parquet", index=False)

    # Model inputs for the latest quarter, so the web app can re-score a building under a
    # "what if" scenario and find buildings with a similar profile.
    feats = latest[["bbl"] + meta["features"]].copy()
    for c in meta["numeric"]:
        feats[c] = feats[c].astype("float32")
    feats.to_parquet(PROCESSED / "features_app.parquet", index=False)
    print(f"scored {len(out):,} buildings as of {out['period'].iloc[0]} "
          f"(horizon: next {LABEL_QUARTERS} quarters); high>={hi:.3f}, medium>={med:.3f}")


if __name__ == "__main__":
    main()
