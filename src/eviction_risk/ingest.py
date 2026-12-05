"""Pull raw public datasets from NYC Open Data (Socrata) and the Census API.

Large sources (311, HPD violations) are aggregated server-side to
building x month counts so we never download tens of millions of raw rows.

Usage:
    python -m eviction_risk.ingest            # all sources
    python -m eviction_risk.ingest 311 pluto  # selected sources
"""
import os
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import pandas as pd
import requests

from .config import DATASETS, MIN_RES_UNITS, RAW, SOCRATA, START_DATE

PAGE = 50_000


def socrata(dataset: str, params: dict) -> pd.DataFrame:
    """Page through a SoQL query and return all rows as a DataFrame."""
    url = f"{SOCRATA}/{DATASETS[dataset]}.json"
    headers = {}
    if token := os.environ.get("SOCRATA_APP_TOKEN"):
        headers["X-App-Token"] = token
    frames, offset = [], 0
    while True:
        q = {**params, "$limit": PAGE, "$offset": offset}
        for attempt in range(5):
            try:
                r = requests.get(url, params=q, headers=headers, timeout=300)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                if attempt == 4:
                    raise
                print(f"  retry {attempt + 1} after error: {e}")
                time.sleep(5 * (attempt + 1))
        rows = r.json()
        if not rows:
            break
        frames.append(pd.DataFrame(rows))
        offset += len(rows)
        if len(rows) == PAGE:
            print(f"  {dataset}: page {offset // PAGE} ({offset:,} rows)")
        if len(rows) < PAGE:
            break
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pull_evictions() -> pd.DataFrame:
    df = socrata("evictions", {
        "$select": "court_index_number, docket_number, eviction_address, eviction_apt_num, "
                   "executed_date, borough, eviction_zip, bbl, bin, census_tract, nta, "
                   "latitude, longitude, eviction_possession",
        "$where": "residential_commercial_ind = 'Residential'",
        "$order": "executed_date, docket_number",
    })
    df["executed_date"] = pd.to_datetime(df["executed_date"])
    return df


def years() -> range:
    return range(int(START_DATE[:4]), pd.Timestamp.today().year + 1)


def by_year(dataset: str, date_col: str, params: dict, span: range | None = None) -> pd.DataFrame:
    """Run a grouped query per quarter, several in parallel.

    Socrata re-runs the whole aggregation for every page, so small date chunks
    (usually a single page each) are far faster than one big paged query.
    """
    chunks = [pd.Period(f"{y}Q{q}", freq="Q") for y in (span or years()) for q in range(1, 5)]
    chunks = [p for p in chunks if p.start_time <= pd.Timestamp.today()]

    def run(p: pd.Period) -> pd.DataFrame:
        where = (f"{date_col} >= '{p.start_time:%Y-%m-%dT00:00:00}' AND "
                 f"{date_col} < '{(p + 1).start_time:%Y-%m-%dT00:00:00}'"
                 + (f" AND {params['$where']}" if "$where" in params else ""))
        df = socrata(dataset, {**params, "$where": where})
        print(f" {dataset} {p}: {len(df):,} rows")
        return df

    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = list(pool.map(run, chunks))
    df = pd.concat(frames, ignore_index=True)
    df["n"] = df["n"].astype(int)
    return df


def pull_311() -> pd.DataFrame:
    """HPD housing complaints per building per month, heat/hot water split out.

    311 is published as two datasets: a 2010-2019 archive and 2020 onward.
    """
    params = {
        "$select": "bbl, date_extract_y(created_date) AS y, date_extract_m(created_date) AS m, "
                   "complaint_type, count(*) AS n",
        "$where": "agency = 'HPD' AND bbl IS NOT NULL",
        "$group": "bbl, y, m, complaint_type",
        "$order": "bbl, y, m, complaint_type",
    }
    start = years().start
    return pd.concat([
        by_year("311_hist", "created_date", params, range(start, 2020)),
        by_year("311", "created_date", params, range(2020, years().stop)),
    ], ignore_index=True)


def pull_hpd_violations() -> pd.DataFrame:
    """HPD code violations per building per month by class (A/B/C = hazard level)."""
    return by_year("hpd_violations", "inspectiondate", {
        "$select": "boroid, block, lot, date_extract_y(inspectiondate) AS y, "
                   "date_extract_m(inspectiondate) AS m, class, count(*) AS n",
        "$group": "boroid, block, lot, y, m, class",
        "$order": "boroid, block, lot, y, m, class",
    })


def pull_pluto() -> pd.DataFrame:
    return socrata("pluto", {
        "$select": "bbl, borough, address, zipcode, bct2020, unitsres, unitstotal, yearbuilt, "
                   "numfloors, bldgclass, ownername, assesstot, latitude, longitude",
        "$where": f"unitsres >= {MIN_RES_UNITS}",
        "$order": "bbl",
    })


def pull_acs() -> pd.DataFrame:
    """ACS 5-year tract context. Needs a free key in CENSUS_API_KEY."""
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        print("  CENSUS_API_KEY not set; skipping ACS (features fall back to city data)")
        return pd.DataFrame()
    # B25070_001 total renter hh, _010 rent >= 50% of income; B19013 median hh income;
    # B25064 median gross rent.
    vars_ = "B25070_001E,B25070_010E,B19013_001E,B25064_001E"
    frames = []
    for county in ["005", "047", "061", "081", "085"]:
        r = requests.get(
            "https://api.census.gov/data/2022/acs/acs5",
            params={"get": vars_, "for": "tract:*", "in": f"state:36 county:{county}", "key": key},
            timeout=120,
        )
        r.raise_for_status()
        rows = r.json()
        frames.append(pd.DataFrame(rows[1:], columns=rows[0]))
    return pd.concat(frames, ignore_index=True)


PULLS = {
    "evictions": pull_evictions,
    "311": pull_311,
    "hpd_violations": pull_hpd_violations,
    "pluto": pull_pluto,
    "acs": pull_acs,
}


def main(names: list[str]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in names or PULLS:
        print(f"pulling {name}")
        df = PULLS[name]()
        if df.empty:
            continue
        out = RAW / f"{name}.parquet"
        df.to_parquet(out, index=False)
        print(f"  saved {len(df):,} rows -> {out.relative_to(RAW.parents[1])}")


if __name__ == "__main__":
    main(sys.argv[1:])
