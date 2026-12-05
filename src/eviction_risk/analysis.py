"""Midterm diagnostics: is the model doing more than re-flagging big buildings
and buildings that already had evictions?

  * size baseline       - rank purely by residential units
  * cold-start subset   - buildings with no eviction in the prior 2 years
  * ablation            - XGBoost retrained without eviction-history features
  * size bands          - precision@k within small / medium / large buildings

Usage:
    python -m eviction_risk.analysis
"""
import json

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb

from .config import FIGURES, MODELS, PROCESSED
from .train import (CATEGORICAL, evaluate, feature_columns, heuristic_score, precision_at_k,
                    split, to_xgb_frame)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HISTORY = ["prior_evictions_4q", "prior_evictions_8q", "prior_evictions_8q_per_unit",
           "tract_eviction_rate_4q"]
SIZE_BANDS = [(3, 10, "3-10 units"), (11, 50, "11-50 units"), (51, 10**6, "51+ units")]


def fit_xgb(train, valid, cols):
    m = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=6, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
        enable_categorical=True, eval_metric="aucpr", early_stopping_rounds=100, n_jobs=-1)
    m.fit(to_xgb_frame(train, cols), train["label"],
          eval_set=[(to_xgb_frame(valid, cols), valid["label"])], verbose=False)
    return m


def main() -> None:
    meta = json.loads((MODELS / "meta.json").read_text())
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    num_cols = feature_columns(panel)
    train, valid, test = split(panel)

    model = xgb.XGBClassifier()
    model.load_model(MODELS / "xgb.json")
    full = model.predict_proba(to_xgb_frame(test, num_cols))[:, 1]

    no_hist_cols = [c for c in num_cols if c not in HISTORY]
    ablated = fit_xgb(train, valid, no_hist_cols)
    abl = ablated.predict_proba(to_xgb_frame(test, no_hist_cols))[:, 1]

    scores = {"size only (units)": test["unitsres"].fillna(0).to_numpy(),
              "heuristic": heuristic_score(test),
              "xgboost, no eviction history": abl,
              "xgboost (full)": full}
    out = {"all_test": {k: evaluate(test, s) for k, s in scores.items()}}

    cold = (test["prior_evictions_8q"] == 0).to_numpy()
    out["cold_start_share_of_positives"] = float(test.loc[cold, "label"].sum() / test["label"].sum())
    out["cold_start"] = {k: evaluate(test[cold], s[cold]) for k, s in scores.items()}

    bands = {}
    for lo, hi, name in SIZE_BANDS:
        m = test["unitsres"].between(lo, hi).to_numpy()
        bands[name] = {"base_rate": float(test.loc[m, "label"].mean()),
                       **{k: precision_at_k(test[m], s[m], 200) for k, s in scores.items()}}
    out["precision_at_200_by_size"] = bands

    (MODELS / "analysis.json").write_text(json.dumps(out, indent=2))

    # Figure: precision@500 overall vs cold start, per model.
    names = list(scores)
    p_all = [out["all_test"][n]["precision_at_500"] for n in names]
    p_cold = [out["cold_start"][n]["precision_at_500"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    y = np.arange(len(names))
    ax.barh(y + 0.2, p_all, 0.4, label="all buildings", color="#3b6ea5")
    ax.barh(y - 0.2, p_cold, 0.4, label="no eviction in prior 2 years", color="#e08a3c")
    ax.set_yticks(y, names)
    ax.set_xlabel("Precision of top-500 list per quarter (test)")
    ax.legend(loc="lower right")
    for yi, v in zip(y + 0.2, p_all):
        ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=9)
    for yi, v in zip(y - 0.2, p_cold):
        ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES / "baselines_cold_start.png", dpi=160)
    plt.close(fig)

    t = pd.DataFrame({k: {m: v["precision_at_500"] for m, v in out[k].items()}
                      for k in ["all_test", "cold_start"]})
    print("precision@500\n", t.round(3).to_string())
    print("\ncold-start share of test positives:", round(out["cold_start_share_of_positives"], 3))
    print("\nprecision@200 within size bands\n", pd.DataFrame(bands).round(3).to_string())
    print("\nAUC all:", {k: round(v["auc_roc"], 3) for k, v in out["all_test"].items()})
    print("AUC cold:", {k: round(v["auc_roc"], 3) for k, v in out["cold_start"].items()})


if __name__ == "__main__":
    main()
