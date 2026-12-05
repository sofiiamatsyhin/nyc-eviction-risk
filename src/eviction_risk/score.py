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

# How each feature is described to an outreach worker. `{v}` is the raw value.
REASONS = {
    "prior_evictions_8q": "{v:.0f} eviction{s} executed here in the last 2 years",
    "prior_evictions_4q": "{v:.0f} eviction{s} executed here in the last year",
    "prior_evictions_8q_per_unit": "eviction history high for building size",
    "c311_heat_4q": "{v:.0f} heat/hot water complaints in the last year",
    "c311_heat_1q": "{v:.0f} heat/hot water complaints last quarter",
    "c311_heat_4q_per_unit": "heat/hot water complaints high for building size",
    "c311_heat_trend": "heat/hot water complaints rising",
    "c311_other_4q": "{v:.0f} other housing complaints in the last year",
    "c311_other_1q": "{v:.0f} other housing complaints last quarter",
    "c311_other_4q_per_unit": "housing complaints high for building size",
    "viol_C_4q": "{v:.0f} immediately hazardous (class C) violations in the last year",
    "viol_C_1q": "{v:.0f} class C violations last quarter",
    "viol_C_4q_per_unit": "hazardous violations high for building size",
    "viol_B_4q": "{v:.0f} hazardous (class B) violations in the last year",
    "viol_A_4q": "{v:.0f} non-hazardous (class A) violations in the last year",
    "viol_total_4q": "{v:.0f} HPD violations in the last year",
    "viol_total_4q_per_unit": "violations high for building size",
    "tract_eviction_rate_4q": "neighborhood eviction rate is elevated",
    "tract_heat_rate_4q": "neighborhood heat complaint rate is elevated",
    "tract_viol_rate_4q": "neighborhood violation rate is elevated",
    "acs_rent_burden_50": "{v:.0%} of renters in this tract pay 50%+ of income on rent",
    "owner_portfolio_size": "owner holds {v:.0f} buildings in the city",
    "owner_is_llc": "owned by an LLC",
    "unitsres": "large building ({v:.0f} apartments)",
    "yearbuilt": "built in {v:.0f} (older housing stock)",
    "numfloors": "{v:.0f}-story building",
    "assess_per_unit": "low assessed value per unit (${v:,.0f})",
    "boro": "borough-level eviction pattern",
    "bldg_class_group": "building type (walk-up / elevator / mixed-use)",
    "owner_is_public": "public housing ownership",
    "quarter_of_year": "seasonal pattern for this quarter",
    "viol_other_4q": "{v:.0f} other HPD violations in the last year",
}


def risk_band(p: np.ndarray, high: float, medium: float) -> np.ndarray:
    return np.select([p >= high, p >= medium], ["high", "medium"], "low")


def describe(feature: str, value) -> str:
    tmpl = REASONS.get(feature, feature.replace("_", " "))
    try:
        return tmpl.format(v=value, s="" if value == 1 else "s")
    except (ValueError, TypeError):
        return tmpl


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
    print(f"scored {len(out):,} buildings as of {out['period'].iloc[0]} "
          f"(horizon: next {LABEL_QUARTERS} quarters); high>={hi:.3f}, medium>={med:.3f}")


if __name__ == "__main__":
    main()
