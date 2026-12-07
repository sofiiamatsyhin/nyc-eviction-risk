"""Scoring API + web app.

Serves precomputed scores (data/processed/scores_latest.parquet) under /api and the
static frontend in web/ at /.

Run locally:
    uvicorn api.main:app --reload        # http://localhost:8000  (API docs at /docs)
"""
import io
import sys
from contextlib import asynccontextmanager
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eviction_risk.reasons import describe  # noqa: E402

from api import ai  # noqa: E402
SCORES = Path(os.environ.get("SCORES_PATH", ROOT / "data" / "processed" / "scores_app.parquet"))
META = ROOT / "models" / "meta.json"
FINAL = ROOT / "models" / "final_results.json"
ANALYSIS = ROOT / "models" / "analysis.json"
WEB = ROOT / "web"
BORO_NAMES = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}
SIZE_BANDS = {"small": (3, 10), "medium": (11, 50), "large": (51, 10**7)}
COLUMNS = ["bbl", "address", "zipcode", "boro", "unitsres", "latitude", "longitude", "period",
           "risk", "risk_percentile", "band", "reasons", "size_band", "size_band_percentile",
           "expected_evictions", "rate_per_100_units", "rate_percentile", "owner",
           "owner_portfolio_size", "prior_evictions_8q"]
TEXT = ["address", "zipcode", "owner", "reasons"]
BAND_ORDER = {"high": ["high"], "medium": ["high", "medium"], "low": ["high", "medium", "low"]}

@asynccontextmanager
async def lifespan(_app):
    scores()  # load once at startup so the first visitor doesn't wait
    risk_context()
    yield


app = FastAPI(title="NYC Eviction Risk API", version="1.0.0", lifespan=lifespan,
              description="Eviction risk scores for NYC residential buildings with 3+ units. "
                          "Each score is the model's probability that the building sees a "
                          "marshal-executed residential eviction in the next two quarters.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1000)
api = APIRouter(prefix="/api")


@lru_cache
def risk_context():
    """Sorted citywide risks and the band cut-offs, for scoring what-if results the same way."""
    df = scores()
    r = np.sort(df["risk"].to_numpy())
    hi = float(df.loc[df["band"] == "high", "risk"].min())
    med = float(df.loc[df["band"] == "medium", "risk"].min())
    return r, (hi, med)


@lru_cache
def scores() -> pd.DataFrame:
    # Text columns stay as Arrow strings: about a third of the memory of Python objects,
    # which keeps the app inside a 512 MB free-tier instance.
    table = pq.read_table(SCORES, columns=COLUMNS)
    df = table.to_pandas(types_mapper={pa.string(): pd.StringDtype("pyarrow")}.get,
                         self_destruct=True, split_blocks=True)
    del table
    for c in TEXT:
        if c in df:
            df[c] = df[c].fillna("").astype("string[pyarrow]")
    for c in ["period", "band", "size_band"]:
        df[c] = df[c].astype("category")
    df["address_norm"] = (df["address"].str.upper().str.replace(r"\s+", " ", regex=True)
                          .astype("string[pyarrow]"))
    _release_memory()
    return df


def _release_memory() -> None:
    """Hand freed load-time buffers back to the OS (glibc keeps them otherwise)."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # not glibc (e.g. macOS); nothing to do
        pass


def _num(v, cast=float, nd=None):
    if v is None or pd.isna(v):
        return None
    v = cast(v)
    return round(v, nd) if nd is not None else v


def to_record(row, with_reasons: bool = True) -> dict:
    get = row.get if isinstance(row, dict) else (lambda k, d=None: row[k] if k in row else d)
    rec = {
        "bbl": str(get("bbl")),
        "address": str(get("address")),
        "borough": BORO_NAMES.get(get("boro")),
        "zipcode": str(get("zipcode")),
        "units": _num(get("unitsres"), int),
        "owner": str(get("owner", "")),
        "owner_portfolio_size": _num(get("owner_portfolio_size"), int),
        "as_of_quarter": str(get("period")),
        "risk_score": round(float(get("risk")) * 100, 1),
        "risk_percentile": float(get("risk_percentile")),
        "risk_band": str(get("band")),
        "size_band": str(get("size_band")),
        "size_band_percentile": _num(get("size_band_percentile"), float, 1),
        "expected_evictions": _num(get("expected_evictions"), float, 3),
        "per_unit_rate": _num(get("rate_per_100_units"), float, 2),
        "per_unit_percentile": _num(get("rate_percentile"), float, 1),
        "prior_evictions_8q": _num(get("prior_evictions_8q"), int),
        "lat": _num(get("latitude")),
        "lon": _num(get("longitude")),
    }
    if with_reasons:
        rec["reasons"] = [{"text": t} for t in json.loads(str(get("reasons")) or "[]")]
    return rec


def filtered(borough: int | None, zipcode: str | None, size: str | None,
             min_band: str | None = None) -> pd.DataFrame:
    df = scores()
    if borough:
        df = df[df["boro"] == borough]
    if zipcode:
        df = df[df["zipcode"] == zipcode]
    if size in SIZE_BANDS:
        lo, hi = SIZE_BANDS[size]
        df = df[df["unitsres"].between(lo, hi)]
    if min_band:
        df = df[df["band"].isin(BAND_ORDER.get(min_band, ["high", "medium"]))]
    return df


@api.get("/health")
def health():
    df = scores()
    return {"status": "ok", "buildings": len(df), "as_of_quarter": str(df["period"].iloc[0])}


@api.get("/buildings/{bbl}")
def building(bbl: int):
    df = scores()
    hit = df[df["bbl"] == bbl]
    if hit.empty:
        raise HTTPException(404, "BBL not in the 3+ unit residential building universe")
    return to_record(hit.iloc[0])


@api.get("/buildings/{bbl}/whatif")
def what_if(bbl: int, change: str = Query("", description="comma-separated: heat, complaints, hazard, violations")):
    """Re-score this building with the XGBoost model after removing some of its own records."""
    changes = [c for c in change.split(",") if c]
    res = ai.what_if(bbl, changes, describe, *risk_context())
    if res is None:
        raise HTTPException(404, "BBL not in the 3+ unit residential building universe")
    res["scenarios"] = ai.scenarios_for(bbl)
    return res


@api.get("/buildings/{bbl}/similar")
def similar_buildings(bbl: int, k: int = Query(5, ge=1, le=20)):
    """Buildings with the most similar profile in the model's feature space."""
    df = scores()
    pairs = ai.similar(bbl, k)
    if not pairs:
        raise HTTPException(404, "BBL not in the 3+ unit residential building universe")
    rows = {int(r["bbl"]): r for r in df[df["bbl"].isin([b for b, _ in pairs])].to_dict("records")}
    out = []
    for b, dist in pairs:
        if b in rows:
            rec = to_record(rows[b], with_reasons=True)
            rec["similarity_distance"] = round(dist, 2)
            out.append(rec)
    return out


@api.get("/search")
def search(q: str = Query(..., min_length=2), borough: int | None = None,
           limit: int = Query(10, le=50)):
    """Address search. Matches the start of the address first, then anywhere."""
    df = scores()
    qn = " ".join(q.upper().split())
    if qn.isdigit() and len(qn) == 10:
        hit = df[df["bbl"] == int(qn)]
    else:
        starts = df["address_norm"].str.startswith(qn)
        hit = pd.concat([df[starts], df[~starts & df["address_norm"].str.contains(qn, regex=False)]])
    if borough:
        hit = hit[hit["boro"] == borough]
    return [to_record(r, with_reasons=False) for r in hit.head(limit).to_dict("records")]


@api.get("/top")
def top(borough: int | None = None, zipcode: str | None = None,
        size: str | None = Query(None, pattern="^(small|medium|large)$"),
        rank_by: str = Query("risk", pattern="^(risk|per_unit)$"),
        limit: int = Query(50, le=1000)):
    """Outreach list, highest risk first. rank_by=per_unit ranks by expected evictions per unit."""
    df = filtered(borough, zipcode, size)
    key = "risk" if rank_by == "risk" else "rate_per_100_units"
    return [to_record(r, with_reasons=True) for r in df.nlargest(limit, key).to_dict("records")]


@api.get("/top.csv")
def top_csv(borough: int | None = None, zipcode: str | None = None,
            size: str | None = Query(None, pattern="^(small|medium|large)$"),
            rank_by: str = Query("risk", pattern="^(risk|per_unit)$"),
            limit: int = Query(200, le=5000)):
    rows = top(borough, zipcode, size, rank_by, limit)
    for r in rows:
        r["reasons"] = "; ".join(x["text"] for x in r["reasons"])
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=outreach_list.csv"})


@api.get("/map")
def map_points(borough: int | None = None, min_band: str = "medium",
               size: str | None = Query(None, pattern="^(small|medium|large)$")):
    """Compact points for the map layer: [bbl, lat, lon, score, band, address, units, borough]."""
    df = filtered(borough, None, size, min_band).dropna(subset=["latitude"])
    units = df["unitsres"].fillna(0).astype(int)
    return {"fields": ["bbl", "lat", "lon", "risk_score", "band", "address", "units", "boro"],
            "points": [[str(b), round(la, 5), round(lo, 5), round(r * 100, 1), str(bd), str(a), int(u), int(bo)]
                       for b, la, lo, r, bd, a, u, bo in zip(
                           df["bbl"], df["latitude"], df["longitude"], df["risk"], df["band"],
                           df["address"], units, df["boro"])]}


@api.get("/stats")
def stats():
    """Citywide summary for the landing view."""
    df = scores()
    by_boro = (df.groupby("boro").agg(buildings=("bbl", "size"),
                                      high=("band", lambda b: int((b == "high").sum())),
                                      medium=("band", lambda b: int((b == "medium").sum())))
               .reset_index())
    by_boro["borough"] = by_boro["boro"].map(BORO_NAMES)
    return {"as_of_quarter": str(df["period"].iloc[0]), "buildings": len(df),
            "high": int((df["band"] == "high").sum()), "medium": int((df["band"] == "medium").sum()),
            "expected_evictions": round(float(df["expected_evictions"].sum()), 0)
            if "expected_evictions" in df else None,
            "by_borough": by_boro.drop(columns="boro").to_dict("records")}


@api.get("/model")
def model_info():
    meta = json.loads(META.read_text())
    out = {"splits": meta["splits"], "rows": meta.get("rows"), "results": meta["results"],
           "top_features": dict(list(meta["importance"].items())[:12])}
    if FINAL.exists():
        out["final"] = json.loads(FINAL.read_text())
    if ANALYSIS.exists():
        out["analysis"] = json.loads(ANALYSIS.read_text())
    return out


app.include_router(api)
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
