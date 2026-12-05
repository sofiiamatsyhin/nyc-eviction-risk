"""Train and evaluate eviction-risk models on a time-based split.

Models compared:
  * heuristic  - rule a caseworker could apply by hand (past evictions + heat complaints)
  * logreg     - logistic regression baseline on log-scaled features
  * xgboost    - gradient-boosted trees (main model)

Usage:
    python -m eviction_risk.train
"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import FIGURES, MODELS, PROCESSED, TEST_PERIOD, TRAIN_PERIODS, VALID_PERIOD
from .features import period_to_qid

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CATEGORICAL = ["boro", "bldg_class_group"]
NON_FEATURES = {"bbl", "qid", "period", "label", "label_count", "tract", "zipcode", "address",
                "latitude", "longitude"}
TOP_K = [100, 500, 1000]


def feature_columns(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c not in NON_FEATURES and c not in CATEGORICAL]


def in_periods(qid: pd.Series, periods) -> pd.Series:
    mask = pd.Series(False, index=qid.index)
    for a, b in periods:
        mask |= qid.between(period_to_qid(a), period_to_qid(b))
    return mask


def split(panel: pd.DataFrame):
    p = panel.dropna(subset=["label"])
    return (p[in_periods(p["qid"], TRAIN_PERIODS)],
            p[in_periods(p["qid"], [VALID_PERIOD])],
            p[in_periods(p["qid"], [TEST_PERIOD])])


def heuristic_score(df: pd.DataFrame) -> np.ndarray:
    return (df["prior_evictions_8q"] * 10 + df["viol_C_4q"].fillna(0)
            + df["c311_heat_4q"]).to_numpy()


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_logreg(num_cols):
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(signed_log1p)),
            ("scale", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=0.5))])


def to_xgb_frame(df: pd.DataFrame, num_cols) -> pd.DataFrame:
    X = df[num_cols + CATEGORICAL].copy()
    X["boro"] = X["boro"].astype("category")
    X["bldg_class_group"] = X["bldg_class_group"].astype("category")
    return X


def precision_at_k(df: pd.DataFrame, score: np.ndarray, k: int) -> float:
    """Mean over quarters of precision among the k highest-scored buildings.

    Mirrors deployment: each quarter an outreach team visits its top-k list.
    """
    d = df[["qid", "label"]].assign(score=score)
    top = d.sort_values("score", ascending=False).groupby("qid").head(k)
    return float(top.groupby("qid")["label"].mean().mean())


def evaluate(df: pd.DataFrame, score: np.ndarray) -> dict:
    y = df["label"].to_numpy()
    out = {"auc_roc": float(roc_auc_score(y, score)),
           "avg_precision": float(average_precision_score(y, score)),
           "base_rate": float(y.mean())}
    for k in TOP_K:
        out[f"precision_at_{k}"] = precision_at_k(df, score, k)
    out["lift_at_500"] = out["precision_at_500"] / out["base_rate"]
    return out


def plot_curves(test, scores: dict) -> None:
    y = test["label"].to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
        pr, rc, _ = precision_recall_curve(y, s)
        ax[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y, s):.3f})")
        ks = np.unique(np.geomspace(25, 5000, 30).astype(int))
        ax[2].plot(ks, [precision_at_k(test, s, k) for k in ks], label=name)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC (test)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].set(title="Precision-recall (test)", xlabel="Recall", ylabel="Precision")
    ax[2].axhline(y.mean(), color="k", ls="--", lw=0.8, label="base rate")
    ax[2].set(title="Precision of top-k list per quarter", xlabel="k buildings flagged",
              ylabel="Precision", xscale="log")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "test_curves.png", dpi=160)
    plt.close(fig)


def plot_importance(model: xgb.XGBClassifier, X: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per feature on a sample of the test set."""
    sample = X.sample(min(50_000, len(X)), random_state=0)
    contrib = model.get_booster().predict(
        xgb.DMatrix(sample, enable_categorical=True), pred_contribs=True)
    imp = pd.Series(np.abs(contrib[:, :-1]).mean(0), index=sample.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.tail(15).plot.barh(ax=ax, color="#3b6ea5")
    ax.set(title="XGBoost feature importance (mean |SHAP|, test)", xlabel="mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png", dpi=160)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def plot_rate_over_time(panel: pd.DataFrame) -> None:
    rate = panel.dropna(subset=["label"]).groupby("period")["label"].mean()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    rate.plot(ax=ax, marker="o", ms=3, color="#3b6ea5")
    ax.set(title="Share of 3+ unit buildings with an eviction in the next 2 quarters",
           xlabel="Scoring quarter", ylabel="Positive rate")
    ax.axvspan(list(rate.index).index("2019Q4") if "2019Q4" in rate.index else 0,
               list(rate.index).index("2022Q1") if "2022Q1" in rate.index else 0,
               color="grey", alpha=0.2, label="COVID moratorium (excluded)")
    ax.set_xticks(range(0, len(rate), 2))
    ax.set_xticklabels(rate.index[::2], rotation=45, fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "label_rate_over_time.png", dpi=160)
    plt.close(fig)


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    num_cols = feature_columns(panel)
    train, valid, test = split(panel)
    print(f"train {len(train):,} (pos {train.label.mean():.2%}), valid {len(valid):,} "
          f"(pos {valid.label.mean():.2%}), test {len(test):,} (pos {test.label.mean():.2%})")
    plot_rate_over_time(panel)

    results, test_scores = {}, {}

    s = heuristic_score(test)
    results["heuristic"] = {"valid": evaluate(valid, heuristic_score(valid)), "test": evaluate(test, s)}
    test_scores["heuristic"] = s

    logreg = make_logreg(num_cols)
    # Subsample negatives for logistic regression speed; ranking metrics are unaffected.
    lr_train = pd.concat([train[train.label == 1],
                          train[train.label == 0].sample(frac=0.3, random_state=0)])
    logreg.fit(lr_train[num_cols + CATEGORICAL], lr_train["label"])
    s = logreg.predict_proba(test[num_cols + CATEGORICAL])[:, 1]
    results["logreg"] = {
        "valid": evaluate(valid, logreg.predict_proba(valid[num_cols + CATEGORICAL])[:, 1]),
        "test": evaluate(test, s)}
    test_scores["logreg"] = s
    joblib.dump(logreg, MODELS / "logreg.joblib")

    Xtr, Xva, Xte = (to_xgb_frame(d, num_cols) for d in (train, valid, test))
    model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=6, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
        enable_categorical=True, eval_metric="aucpr", early_stopping_rounds=100, n_jobs=-1,
    )
    model.fit(Xtr, train["label"], eval_set=[(Xva, valid["label"])], verbose=200)
    s = model.predict_proba(Xte)[:, 1]
    results["xgboost"] = {"valid": evaluate(valid, model.predict_proba(Xva)[:, 1]),
                          "test": evaluate(test, s), "best_iteration": int(model.best_iteration)}
    test_scores["xgboost"] = s
    model.save_model(MODELS / "xgb.json")

    plot_curves(test, test_scores)
    imp = plot_importance(model, Xte)

    meta = {"features": num_cols + CATEGORICAL, "numeric": num_cols, "categorical": CATEGORICAL,
            "categories": {c: sorted(Xtr[c].cat.categories.tolist()) for c in CATEGORICAL},
            "splits": {"train": TRAIN_PERIODS, "valid": VALID_PERIOD, "test": TEST_PERIOD},
            "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
            "results": results, "importance": imp.round(5).to_dict()}
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    table = pd.DataFrame({m: r["test"] for m, r in results.items()}).T
    print("\nTEST (held-out", TEST_PERIOD, ")\n", table.round(4).to_string())


if __name__ == "__main__":
    main()
