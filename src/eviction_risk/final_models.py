"""Final-round models, added after the midterm.

  * mlp      - small PyTorch neural net on the same features as logistic regression,
               to check whether a neural model beats gradient-boosted trees here
  * per-unit - XGBoost Poisson model of the eviction *count* with log(units) as exposure,
               so buildings can be ranked by evictions per unit and small buildings
               are not crowded out by large ones

Writes models/final_results.json, models/mlp.pt, models/mlp_pre.joblib,
models/xgb_rate.json and figures in reports/figures/.

Usage:
    python -m eviction_risk.final_models
"""
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score
from torch import nn

from .config import FIGURES, MODELS, PROCESSED
from .train import (CATEGORICAL, evaluate, feature_columns, heuristic_score, make_logreg,
                    precision_at_k, signed_log1p, split, to_xgb_frame)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZE_BANDS = [(3, 10, "3-10 units"), (11, 50, "11-50 units"), (51, 10**6, "51+ units")]
SEED = 0


# ---------------------------------------------------------------- MLP (PyTorch)

class MLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def to_tensor(pre, df, cols) -> torch.Tensor:
    X = pre.transform(df[cols + CATEGORICAL])
    X = X.toarray() if hasattr(X, "toarray") else X
    return torch.tensor(np.asarray(X, dtype="float32"))


def predict_mlp(model, X: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(X[i:i + 65536]))
                          for i in range(0, len(X), 65536)]).numpy()


def train_mlp(train, valid, cols, max_epochs: int = 25, patience: int = 4):
    torch.manual_seed(SEED)
    # Same negative subsampling as logistic regression; ranking metrics are unaffected.
    sub = pd.concat([train[train.label == 1],
                     train[train.label == 0].sample(frac=0.3, random_state=SEED)])
    pre = make_logreg(cols).named_steps["pre"].fit(sub[cols + CATEGORICAL])
    Xtr, ytr = to_tensor(pre, sub, cols), torch.tensor(sub["label"].to_numpy(dtype="float32"))
    Xva, yva = to_tensor(pre, valid, cols), valid["label"].to_numpy()

    model = MLP(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, bad, history = -1.0, None, 0, []
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(perm), 2048):
            idx = perm[i:i + 2048]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        ap = average_precision_score(yva, predict_mlp(model, Xva))
        history.append({"epoch": epoch + 1, "valid_ap": float(ap)})
        print(f"  mlp epoch {epoch + 1}: valid AP {ap:.4f} ({time.time() - t0:.0f}s)")
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, pre, history


# ----------------------------------------------------- per-unit model (Poisson)

def rate_dmatrix(df, cols, with_label=True) -> xgb.DMatrix:
    units = df["unitsres"].clip(lower=1).to_numpy(dtype="float64")
    return xgb.DMatrix(to_xgb_frame(df, cols), enable_categorical=True,
                       label=df["label_count"].to_numpy() if with_label else None,
                       base_margin=np.log(units))


def train_rate_model(train, valid, cols):
    params = {"objective": "count:poisson", "eta": 0.03, "max_depth": 6,
              "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8,
              "lambda": 2.0, "tree_method": "hist", "eval_metric": "poisson-nloglik",
              "seed": SEED, "nthread": -1}
    dtr, dva = rate_dmatrix(train, cols), rate_dmatrix(valid, cols)
    booster = xgb.train(params, dtr, num_boost_round=3000, evals=[(dva, "valid")],
                        early_stopping_rounds=100, verbose_eval=250)
    return booster


def predict_rate(booster, df, cols):
    """Expected evictions in the next two quarters, and the same per residential unit."""
    mu = booster.predict(rate_dmatrix(df, cols, with_label=False),
                         iteration_range=(0, booster.best_iteration + 1))
    return mu, mu / df["unitsres"].clip(lower=1).to_numpy()


# -------------------------------------------------------------- list analysis

def top_list_profile(df, score, k=500) -> dict:
    """What a quarterly top-k outreach list looks like: hit rate, size mix, households."""
    d = df[["qid", "label", "label_count", "unitsres"]].assign(score=score)
    top = d.sort_values("score", ascending=False).groupby("qid").head(k)
    per_q = top.groupby("qid").agg(precision=("label", "mean"),
                                   evictions=("label_count", "sum"),
                                   units=("unitsres", "sum"),
                                   small=("unitsres", lambda u: (u <= 10).mean()),
                                   mid=("unitsres", lambda u: u.between(11, 50).mean()))
    m = per_q.mean()
    return {"precision": float(m["precision"]),
            "evictions_caught_per_quarter": float(m["evictions"]),
            "units_per_quarter": float(m["units"]),
            "evictions_per_1000_units": float(1000 * per_q["evictions"].sum() / per_q["units"].sum()),
            "share_3_10_units": float(m["small"]),
            "share_11_50_units": float(m["mid"]),
            "median_units": float(top["unitsres"].median())}


def main() -> None:
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    cols = feature_columns(panel)
    train, valid, test = split(panel)
    del panel
    print(f"train {len(train):,} valid {len(valid):,} test {len(test):,}")

    clf = xgb.XGBClassifier()
    clf.load_model(MODELS / "xgb.json")
    import __main__  # logreg.joblib was pickled with train.py run as __main__
    __main__.signed_log1p = signed_log1p
    logreg = joblib.load(MODELS / "logreg.joblib")
    scores = {
        "size only": test["unitsres"].fillna(0).to_numpy(),
        "hand rule": heuristic_score(test),
        "logistic regression": logreg.predict_proba(test[cols + CATEGORICAL])[:, 1],
        "xgboost": clf.predict_proba(to_xgb_frame(test, cols))[:, 1],
    }

    print("training MLP")
    t0 = time.time()
    mlp, pre, history = train_mlp(train, valid, cols)
    mlp_secs = time.time() - t0
    scores["mlp (pytorch)"] = predict_mlp(mlp, to_tensor(pre, test, cols))
    torch.save(mlp.state_dict(), MODELS / "mlp.pt")
    joblib.dump(pre, MODELS / "mlp_pre.joblib")

    print("training per-unit Poisson model")
    booster = train_rate_model(train, valid, cols)
    booster.save_model(MODELS / "xgb_rate.json")
    mu, rate = predict_rate(booster, test, cols)
    scores["xgboost per-unit: expected count"] = mu
    rate_score = rate

    results = {"models": {k: evaluate(test, s) for k, s in scores.items()},
               "mlp": {"history": history, "train_seconds": mlp_secs,
                       "architecture": "inputs -> 128 -> 64 -> 1, ReLU, dropout 0.2, AdamW",
                       "params": int(sum(p.numel() for p in mlp.parameters()))},
               "rate_model": {"best_iteration": int(booster.best_iteration)}}

    # Size-fair view: building-level classifier vs per-unit ranking.
    lists = {"xgboost (any eviction)": scores["xgboost"],
             "xgboost per-unit rate": rate_score,
             "size only": scores["size only"]}
    results["top500_profile"] = {k: top_list_profile(test, s) for k, s in lists.items()}

    bands = {}
    for lo, hi, name in SIZE_BANDS:
        m = test["unitsres"].between(lo, hi).to_numpy()
        bands[name] = {"base_rate": float(test.loc[m, "label"].mean()),
                       **{k: precision_at_k(test[m], s[m], 200)
                          for k, s in {**scores, "xgboost per-unit rate": rate_score}.items()}}
    results["precision_at_200_by_size"] = bands

    cold = (test["prior_evictions_8q"] == 0).to_numpy()
    results["cold_start"] = {k: precision_at_k(test[cold], s[cold], 500)
                             for k, s in scores.items()}

    (MODELS / "final_results.json").write_text(json.dumps(results, indent=2))

    # Figure 1: precision@500 by model.
    order = ["size only", "hand rule", "logistic regression", "mlp (pytorch)", "xgboost"]
    vals = [results["models"][k]["precision_at_500"] for k in order]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = ["#9aa5b4", "#9aa5b4", "#7fa3c7", "#7fa3c7", "#c1612e"]
    ax.barh(order, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Precision of top-500 list per quarter (test year)")
    fig.tight_layout()
    fig.savefig(FIGURES / "final_model_comparison.png", dpi=160)
    plt.close(fig)

    # Figure 2: size mix of the top-500 list, any-eviction vs per-unit ranking.
    prof = results["top500_profile"]
    names = ["size only", "xgboost (any eviction)", "xgboost per-unit rate"]
    small = [prof[n]["share_3_10_units"] for n in names]
    mid = [prof[n]["share_11_50_units"] for n in names]
    large = [1 - s - m for s, m in zip(small, mid)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(names, small, color="#c1612e", label="3-10 units")
    ax.barh(names, mid, left=small, color="#7fa3c7", label="11-50 units")
    ax.barh(names, large, left=np.add(small, mid), color="#1b2a41", label="51+ units")
    ax.set_xlabel("Share of the top-500 list per quarter")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_size_mix.png", dpi=160)
    plt.close(fig)

    print(pd.DataFrame(results["models"]).T[["auc_roc", "avg_precision", "precision_at_100",
                                             "precision_at_500"]].round(3).to_string())
    print(pd.DataFrame(results["top500_profile"]).round(3).to_string())
    print(pd.DataFrame(bands).round(3).to_string())


if __name__ == "__main__":
    main()
