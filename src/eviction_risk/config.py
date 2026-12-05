"""Shared paths and constants for the eviction risk pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

SOCRATA = "https://data.cityofnewyork.us/resource"
DATASETS = {
    "evictions": "6z8x-wfk4",      # DOI marshal-executed evictions (label)
    "311": "erm2-nwe9",            # 311 service requests 2020+ (HPD complaints)
    "311_hist": "76ig-c548",       # 311 service requests 2010-2019 archive
    "hpd_violations": "wvxf-dwi5", # HPD housing maintenance code violations
    "pluto": "64uk-42ks",          # MapPLUTO: building universe + attributes
}

# History pulled for features. Evictions start in 2017.
START_DATE = "2016-01-01T00:00:00"

# Only multiple dwellings (3+ units): HPD complaints/violations only exist for these.
MIN_RES_UNITS = 3

# Label: any residential eviction at the building in the next LABEL_QUARTERS quarters.
LABEL_QUARTERS = 2

# Time-based split on the scoring quarter (end of feature window).
# 2019Q3-2022Q1 are skipped: label windows overlap the COVID eviction moratorium.
# Training starts 2018Q4 so the 8-quarter eviction history (records begin 2017) is complete.
# Each split starts LABEL_QUARTERS after the previous one ends, so no label window
# of an earlier split overlaps a later split's quarters. Test = most recent labeled year.
TRAIN_PERIODS = [("2018Q4", "2019Q2"), ("2022Q2", "2023Q4")]
VALID_PERIOD = ("2024Q2", "2024Q4")
TEST_PERIOD = ("2025Q2", "2026Q1")

BORO_CODE = {"MANHATTAN": 1, "BRONX": 2, "BROOKLYN": 3, "QUEENS": 4, "STATEN ISLAND": 5}
PLUTO_BORO = {"MN": 1, "BX": 2, "BK": 3, "QN": 4, "SI": 5}
