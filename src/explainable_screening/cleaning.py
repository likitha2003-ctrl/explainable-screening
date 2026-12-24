"""Join and clean the NHANES files.

PROJECTS.md marks this module as "you write this". Variable meanings and missing-value
codes come from the CDC codebook page of each file, for example
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DPQ_L.htm
"""

from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

# The nine questions. DPQ100 (difficulty these problems cause) is not part of the score.
DPQ_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]
CUTOFF = 10

# Refused / don't know codes, straight from the codebooks.
MISSING_CODES: dict[str, set[int]] = {
    **{item: {7, 9} for item in DPQ_ITEMS},
    "DMDEDUC2": {7, 9},
    "DMDMARTZ": {77, 99},
    "PAD790Q": {7777, 9999},
    "PAD800": {7777, 9999},
    "PAD810Q": {7777, 9999},
    "PAD820": {7777, 9999},
    "PAD680": {7777, 9999},
    "SMQ020": {7, 9},
    "SMQ040": {7, 9},
    "ALQ111": {7, 9},
    "ALQ121": {77, 99},
    "ALQ130": {777, 999},
}

# ALQ121 answer code -> approximate drinking days per year.
DRINK_DAYS = {0: 0, 1: 365, 2: 300, 3: 182, 4: 104, 5: 52, 6: 30, 7: 12, 8: 9, 9: 4.5, 10: 1.5}
TIMES_PER_WEEK = {"D": 7.0, "W": 1.0, "M": 12 / 52, "Y": 1 / 52}

NUMERIC = [
    "age",
    "income_ratio",
    "household_size",
    "sleep_weekday",
    "sleep_weekend",
    "sleep_gap",
    "moderate_min_week",
    "vigorous_min_week",
    "sedentary_min_day",
    "drink_days_year",
    "drinks_per_day",
]
CATEGORICAL = ["sex", "education", "marital", "smoking"]
FEATURES = NUMERIC + CATEGORICAL


def fix_sas_zero(frame: pd.DataFrame) -> pd.DataFrame:
    """pandas reads a SAS zero as 5.4e-79. Turn those back into real zeros."""
    out = frame.copy()
    for col in out.select_dtypes("number"):
        out[col] = out[col].mask(out[col].abs() < 1e-70, 0.0)
    return out


def blank_missing_codes(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace refused and don't-know codes with NaN, column by column."""
    out = frame.copy()
    for col, codes in MISSING_CODES.items():
        if col in out:
            out[col] = out[col].mask(out[col].isin(codes))
    return out


def depression_score(frame: pd.DataFrame) -> pd.Series:
    """Sum the nine items. NaN unless all nine have a real answer from 0 to 3."""
    items = frame[DPQ_ITEMS]
    valid = items.where(items.isin([0, 1, 2, 3]))
    return valid.sum(axis=1, min_count=len(DPQ_ITEMS)).rename("dpq_score")


def weekly_minutes(times: pd.Series, unit: pd.Series, minutes: pd.Series) -> pd.Series:
    """Combine 'N times per D/W/M/Y' with 'minutes each time'. Zero times means zero minutes."""
    unit = unit.map(lambda u: u.decode() if isinstance(u, bytes) else u)
    result = times * unit.map(TIMES_PER_WEEK).astype(float) * minutes
    return result.mask(times == 0, 0.0)


def clean(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join on SEQN and return one row per adult with a complete questionnaire.

    Lifestyle gaps stay as NaN here. They are filled inside the model pipeline, using
    training data only.
    """
    prepared = [blank_missing_codes(fix_sas_zero(f)) for f in frames.values()]
    for frame in prepared:
        if frame["SEQN"].duplicated().any():
            raise ValueError("SEQN should be unique within every file")
    raw = reduce(lambda a, b: a.merge(b, on="SEQN", how="left"), prepared)

    out = pd.DataFrame({"SEQN": raw["SEQN"].astype(int)})
    out["dpq_score"] = depression_score(raw)
    out["age"] = raw["RIDAGEYR"]
    out["income_ratio"] = raw["INDFMPIR"]
    out["household_size"] = raw["DMDHHSIZ"]
    out["sex"] = raw["RIAGENDR"].map({1: "male", 2: "female"})
    out["education"] = raw["DMDEDUC2"].map(
        {1: "below 9th grade", 2: "9-11th grade", 3: "high school", 4: "some college", 5: "degree"}
    )
    out["marital"] = raw["DMDMARTZ"].map({1: "partnered", 2: "previously", 3: "never"})

    out["sleep_weekday"] = raw["SLD012"]
    out["sleep_weekend"] = raw["SLD013"]
    out["sleep_gap"] = (raw["SLD013"] - raw["SLD012"]).abs()

    out["moderate_min_week"] = weekly_minutes(raw["PAD790Q"], raw["PAD790U"], raw["PAD800"])
    out["vigorous_min_week"] = weekly_minutes(raw["PAD810Q"], raw["PAD810U"], raw["PAD820"])
    out["sedentary_min_day"] = raw["PAD680"]

    # SMQ040 is only asked if SMQ020 is yes, so "no" there means never smoked.
    out["smoking"] = np.select(
        [raw["SMQ020"] == 2, raw["SMQ040"].isin([1, 2]), raw["SMQ040"] == 3],
        ["never", "current", "former"],
        default="",
    )
    out["smoking"] = out["smoking"].replace("", np.nan)

    # People who never drank, or not this year, skip the later questions: that is zero, not missing.
    out["drink_days_year"] = raw["ALQ121"].map(DRINK_DAYS).mask(raw["ALQ111"] == 2, 0.0)
    not_drinking = (raw["ALQ111"] == 2) | (raw["ALQ121"] == 0)
    out["drinks_per_day"] = raw["ALQ130"].mask(not_drinking, 0.0)

    out = out[(out["age"] >= 18) & out["dpq_score"].notna()].copy()
    out["high_score"] = (out["dpq_score"] >= CUTOFF).astype(int)
    return out.reset_index(drop=True)


def load_raw(raw: Path = Path("data/raw")) -> dict[str, pd.DataFrame]:
    """Read the files. DEMO_L goes first because everyone appears in it."""
    names = ["DEMO_L", "DPQ_L", "SLQ_L", "PAQ_L", "SMQ_L", "ALQ_L"]
    return {n: pd.read_sas(raw / f"{n}.xpt", format="xport") for n in names}
