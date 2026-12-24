import numpy as np
import pandas as pd
import pytest

from explainable_screening.cleaning import (
    DPQ_ITEMS,
    blank_missing_codes,
    clean,
    depression_score,
    fix_sas_zero,
    weekly_minutes,
)


def answers(**changes) -> pd.DataFrame:
    return pd.DataFrame([{**dict.fromkeys(DPQ_ITEMS, 1.0), **changes}])


def test_total_of_nine_answers():
    assert depression_score(answers()).iloc[0] == 9


@pytest.mark.parametrize("item", DPQ_ITEMS)
@pytest.mark.parametrize("code", [7.0, 9.0, np.nan])
def test_refused_dont_know_and_blank_never_reach_the_score(item, code):
    assert np.isnan(depression_score(answers(**{item: code})).iloc[0])
    assert np.isnan(depression_score(blank_missing_codes(answers(**{item: code}))).iloc[0])


def test_difficulty_question_is_not_counted():
    assert depression_score(answers(DPQ100=3.0)).iloc[0] == 9


def test_sas_zero_becomes_zero():
    tiny = pd.DataFrame({"a": [5.397605346934028e-79, 2.0, np.nan]})
    fixed = fix_sas_zero(tiny)["a"]
    assert fixed.iloc[0] == 0 and fixed.iloc[1] == 2 and np.isnan(fixed.iloc[2])


def test_codes_are_only_blanked_in_their_own_column():
    out = blank_missing_codes(pd.DataFrame({"ALQ130": [7.0, 777.0], "RIDAGEYR": [77.0, 79.0]}))
    assert out["ALQ130"].iloc[0] == 7 and np.isnan(out["ALQ130"].iloc[1])
    assert out["RIDAGEYR"].tolist() == [77.0, 79.0]


def test_weekly_minutes():
    out = weekly_minutes(
        pd.Series([2.0, 3.0, 0.0, np.nan]),
        pd.Series([b"D", b"W", b"", b"W"]),
        pd.Series([10.0, 30.0, np.nan, 5.0]),
    )
    assert out.iloc[:3].tolist() == [140.0, 90.0, 0.0] and np.isnan(out.iloc[3])


def make_frames() -> dict[str, pd.DataFrame]:
    """Four people: complete adult, one refusal, a teenager, a never-drinker scoring 18."""
    ids = [1.0, 2.0, 3.0, 4.0]
    dpq = pd.DataFrame({"SEQN": ids, **{i: [1.0, 1.0, 1.0, 2.0] for i in DPQ_ITEMS}})
    dpq.loc[1, "DPQ050"] = 7.0
    col = lambda v: [v] * 4  # noqa: E731
    return {
        "DEMO_L": pd.DataFrame(
            {
                "SEQN": ids,
                "RIDAGEYR": [40.0, 40.0, 16.0, 70.0],
                "INDFMPIR": col(2.0),
                "DMDHHSIZ": col(3.0),
                "RIAGENDR": [1.0, 2.0, 1.0, 2.0],
                "DMDEDUC2": [5.0, 5.0, 5.0, 9.0],
                "DMDMARTZ": [1.0, 1.0, 3.0, 77.0],
            }
        ),
        "DPQ_L": dpq,
        "SLQ_L": pd.DataFrame({"SEQN": ids, "SLD012": col(7.0), "SLD013": col(9.0)}),
        "PAQ_L": pd.DataFrame(
            {
                "SEQN": ids,
                "PAD790Q": col(1.0),
                "PAD790U": col(b"W"),
                "PAD800": col(30.0),
                "PAD810Q": col(0.0),
                "PAD810U": col(b""),
                "PAD820": col(np.nan),
                "PAD680": [300.0, 300.0, 300.0, 9999.0],
            }
        ),
        "SMQ_L": pd.DataFrame(
            {"SEQN": ids, "SMQ020": [1.0, 2.0, 2.0, 2.0], "SMQ040": [3.0, np.nan, np.nan, np.nan]}
        ),
        "ALQ_L": pd.DataFrame(
            {
                "SEQN": ids,
                "ALQ111": [1.0, 1.0, 1.0, 2.0],
                "ALQ121": [5.0, 5.0, 5.0, np.nan],
                "ALQ130": [2.0, 2.0, 2.0, np.nan],
            }
        ),
    }


def test_clean_end_to_end():
    out = clean(make_frames()).set_index("SEQN")
    assert list(out.index) == [1, 4]
    assert out["high_score"].tolist() == [0, 1]
    assert out.loc[1, "smoking"] == "former" and out.loc[4, "smoking"] == "never"
    assert out.loc[4, "drink_days_year"] == 0 and out.loc[4, "drinks_per_day"] == 0
    assert np.isnan(out.loc[4, "sedentary_min_day"])
    assert pd.isna(out.loc[4, "education"]) and pd.isna(out.loc[4, "marital"])
    assert not set(DPQ_ITEMS) & set(out.columns)


def test_duplicate_people_are_rejected():
    frames = make_frames()
    frames["SLQ_L"] = pd.concat([frames["SLQ_L"], frames["SLQ_L"].iloc[[0]]])
    with pytest.raises(ValueError, match="unique"):
        clean(frames)
