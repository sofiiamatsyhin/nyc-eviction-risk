"""Build the building x quarter modeling table.

Each row is (bbl, quarter t). Features only use information available by the
end of quarter t; the label is whether the building has a residential
eviction executed in quarters t+1 .. t+LABEL_QUARTERS.

Usage:
    python -m eviction_risk.features
"""
import numpy as np
import pandas as pd

from .config import BORO_CODE, LABEL_QUARTERS, PLUTO_BORO, PROCESSED, RAW


def to_bbl(boro, block, lot) -> pd.Series:
    """Borough-Block-Lot as the standard 10-digit integer."""
    return (pd.to_numeric(boro) * 1_000_000_000
            + pd.to_numeric(block) * 10_000
            + pd.to_numeric(lot)).astype("int64")


def clean_bbl(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").round().astype("Int64")


def quarter_index(year, month) -> pd.Series:
    """Integer quarter id (year*4 + q-1) so lags are simple subtraction."""
    return pd.to_numeric(year).astype(int) * 4 + (pd.to_numeric(month).astype(int) - 1) // 3


def qid_to_period(q) -> pd.PeriodIndex:
    q = np.asarray(q)
    return pd.PeriodIndex.from_fields(year=q // 4, quarter=q % 4 + 1, freq="Q")


def period_to_qid(p: str) -> int:
    p = pd.Period(p, freq="Q")
    return p.year * 4 + p.quarter - 1


def load_buildings() -> pd.DataFrame:
    p = pd.read_parquet(RAW / "pluto.parquet")
    p["bbl"] = clean_bbl(p["bbl"])
    p = p.dropna(subset=["bbl"]).drop_duplicates("bbl")
    num = ["unitsres", "unitstotal", "yearbuilt", "numfloors", "assesstot", "latitude", "longitude"]
    p[num] = p[num].apply(pd.to_numeric, errors="coerce")
    p["boro"] = p["borough"].map(PLUTO_BORO)
    p["tract"] = p["bct2020"].astype(str)
    p["yearbuilt"] = p["yearbuilt"].where(p["yearbuilt"] > 1800)
    p["assess_per_unit"] = p["assesstot"] / p["unitstotal"].clip(lower=1)
    # Building class letter: C = walk-up, D = elevator, R = condo, S = mixed-use, ...
    p["bldg_class_group"] = p["bldgclass"].str[0]
    owner = p["ownername"].fillna("").str.upper()
    p["owner_is_llc"] = owner.str.contains(r"\bLLC\b|\bL\.L\.C\b").astype(int)
    p["owner_is_public"] = owner.str.contains("NYC HOUSING AUTH|HOUSING AUTHORITY").astype(int)
    p["owner_portfolio_size"] = p.groupby(owner)["bbl"].transform("count").where(owner != "", 1)
    return p


def monthly_to_quarterly(df: pd.DataFrame, bbl: pd.Series, col_of) -> pd.DataFrame:
    """Sum building-month counts into building-quarter columns."""
    out = pd.DataFrame({"bbl": bbl, "qid": quarter_index(df["y"], df["m"]),
                        "col": col_of(df), "n": df["n"]})
    out = out.dropna(subset=["bbl"])
    return out.pivot_table(index=["bbl", "qid"], columns="col", values="n",
                           aggfunc="sum", fill_value=0)


def load_counts() -> pd.DataFrame:
    c311 = pd.read_parquet(RAW / "311.parquet")
    heat = monthly_to_quarterly(
        c311, clean_bbl(c311["bbl"]),
        lambda d: np.where(d["complaint_type"].isin(["HEAT/HOT WATER", "HEAT", "HOT WATER"]),
                           "c311_heat", "c311_other"),
    )
    v = pd.read_parquet(RAW / "hpd_violations.parquet")
    viol = monthly_to_quarterly(
        v, to_bbl(v["boroid"], v["block"], v["lot"]),
        lambda d: "viol_" + d["class"].fillna("other").str.upper().where(
            d["class"].isin(["A", "B", "C"]), "other"),
    )
    ev = pd.read_parquet(RAW / "evictions.parquet")
    ev["bbl"] = clean_bbl(ev["bbl"])
    ev = ev.dropna(subset=["bbl"])
    ev["qid"] = quarter_index(ev["executed_date"].dt.year, ev["executed_date"].dt.month)
    evq = ev.groupby(["bbl", "qid"]).size().rename("evictions").to_frame()
    counts = heat.join(viol, how="outer").join(evq, how="outer").fillna(0)
    counts.index = counts.index.set_levels(counts.index.levels[0].astype("int64"), level=0)
    return counts


def grid(panel: pd.DataFrame, col: str, n_q: int) -> np.ndarray:
    """View a column of the complete (bbl, qid)-sorted panel as a buildings x quarters array."""
    return panel[col].to_numpy().reshape(-1, n_q)


def rolling_sum(panel: pd.DataFrame, col: str, window: int, n_q: int) -> np.ndarray:
    """Trailing sum over the last `window` quarters including the current one."""
    a = grid(panel, col, n_q)
    c = np.cumsum(a, axis=1, dtype="float64")
    c[:, window:] = c[:, window:] - c[:, :-window]
    return c.astype("float32").ravel()


def future_sum(panel: pd.DataFrame, col: str, horizon: int, n_q: int) -> np.ndarray:
    """Sum over quarters t+1..t+horizon; NaN where the window runs past the data."""
    a = grid(panel, col, n_q).astype("float32")
    out = np.full_like(a, np.nan)
    for t in range(n_q - horizon):
        out[:, t] = a[:, t + 1:t + 1 + horizon].sum(axis=1)
    return out.ravel()


def build_panel(q_start: str = "2018Q1", q_end: str | None = None) -> pd.DataFrame:
    bldg = load_buildings()
    counts = load_counts()
    counts = counts[counts.index.get_level_values("bbl").isin(bldg["bbl"].astype("int64"))]

    # Stop at the last complete quarter: a partial quarter undercounts everything.
    today = pd.Timestamp.today()
    last_complete_q = today.year * 4 + (today.month - 1) // 3 - 1
    q0 = period_to_qid(q_start) - 8  # warm-up history for the 8-quarter windows
    q1 = period_to_qid(q_end) if q_end else last_complete_q
    bbls = bldg["bbl"].astype("int64").to_numpy()
    qids = np.arange(q0, q1 + 1)
    idx = pd.MultiIndex.from_product([bbls, qids], names=["bbl", "qid"])
    panel = counts.reindex(idx, fill_value=0).astype("float32").reset_index()
    panel = panel.sort_values(["bbl", "qid"], kind="stable").reset_index(drop=True)

    n_q = len(qids)
    cols = [c for c in counts.columns if c != "evictions"]
    for c in cols:
        panel[f"{c}_1q"] = panel[c]
        panel[f"{c}_4q"] = rolling_sum(panel, c, 4, n_q)
    panel["c311_heat_trend"] = panel["c311_heat_1q"] - panel["c311_heat_4q"] / 4
    panel["viol_total_4q"] = panel[[f"{c}_4q" for c in cols if c.startswith("viol_")]].sum(axis=1)
    panel["prior_evictions_4q"] = rolling_sum(panel, "evictions", 4, n_q)
    panel["prior_evictions_8q"] = rolling_sum(panel, "evictions", 8, n_q)

    # Label: any eviction in the next LABEL_QUARTERS quarters (NaN past the data).
    future = future_sum(panel, "evictions", LABEL_QUARTERS, n_q)
    panel["label"] = np.where(np.isnan(future), np.nan, (future > 0)).astype("float32")
    # Eviction count in the same window, for the per-unit (Poisson) model.
    panel["label_count"] = future
    panel = panel.drop(columns=cols + ["evictions"])

    # Building attributes.
    attrs = ["bbl", "boro", "tract", "zipcode", "address", "unitsres", "yearbuilt", "numfloors",
             "assess_per_unit", "bldg_class_group", "owner_is_llc", "owner_is_public",
             "owner_portfolio_size", "latitude", "longitude"]
    b = bldg[attrs].copy()
    b["bbl"] = b["bbl"].astype("int64")
    panel = panel.merge(b, on="bbl", how="left")

    # Per-unit intensity: a 200-unit building naturally gets more complaints.
    units = panel["unitsres"].clip(lower=1)
    for c in ["c311_heat_4q", "c311_other_4q", "viol_total_4q", "viol_C_4q", "prior_evictions_8q"]:
        if c in panel:
            panel[f"{c}_per_unit"] = panel[c] / units

    # Neighborhood (census tract) context from city data: trailing eviction and
    # complaint rates per residential unit across the tract.
    tract = panel.groupby(["tract", "qid"]).agg(
        t_units=("unitsres", "sum"), t_ev=("prior_evictions_4q", "sum"),
        t_heat=("c311_heat_4q", "sum"), t_viol=("viol_total_4q", "sum"))
    tract["tract_eviction_rate_4q"] = tract["t_ev"] / tract["t_units"].clip(lower=1)
    tract["tract_heat_rate_4q"] = tract["t_heat"] / tract["t_units"].clip(lower=1)
    tract["tract_viol_rate_4q"] = tract["t_viol"] / tract["t_units"].clip(lower=1)
    panel = panel.merge(tract.filter(like="tract_").reset_index(), on=["tract", "qid"], how="left")

    acs_path = RAW / "acs.parquet"
    if acs_path.exists():
        acs = pd.read_parquet(acs_path)
        boro_of_county = {"061": 1, "005": 2, "047": 3, "081": 4, "085": 5}
        acs["tract"] = acs["county"].map(boro_of_county).astype(str) + acs["tract"]
        acs = acs.apply(pd.to_numeric, errors="ignore")
        acs["acs_rent_burden_50"] = acs["B25070_010E"] / acs["B25070_001E"].clip(lower=1)
        acs["acs_median_income"] = acs["B19013_001E"].where(acs["B19013_001E"] > 0)
        acs["acs_median_rent"] = acs["B25064_001E"].where(acs["B25064_001E"] > 0)
        acs["tract"] = acs["tract"].astype(str)
        panel = panel.merge(acs[["tract", "acs_rent_burden_50", "acs_median_income",
                                 "acs_median_rent"]], on="tract", how="left")

    panel["quarter_of_year"] = panel["qid"] % 4 + 1
    panel["period"] = qid_to_period(panel["qid"]).astype(str)
    panel = panel[panel["qid"] >= period_to_qid(q_start)].reset_index(drop=True)
    return panel


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    out = PROCESSED / "panel.parquet"
    panel.to_parquet(out, index=False)
    lab = panel["label"].dropna()
    print(f"panel: {len(panel):,} rows, {panel['bbl'].nunique():,} buildings, "
          f"{panel['period'].min()}..{panel['period'].max()}, positive rate {lab.mean():.3%}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
