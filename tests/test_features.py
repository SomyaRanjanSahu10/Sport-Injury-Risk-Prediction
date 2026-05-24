import pandas as pd

from sports_injury.features import add_engineered_features, classify_risk, summarize_columns


def test_add_engineered_features() -> None:
    df = pd.DataFrame(
        {
            "acute_workload": [600],
            "chronic_workload": [400],
            "matches_last_30_days": [6],
            "training_hours_week": [10],
            "recovery_score": [70],
            "fatigue_score": [55],
            "sleep_hours": [6],
        }
    )
    enriched = add_engineered_features(df)
    assert enriched.loc[0, "workload_ratio"] == 1.5
    assert enriched.loc[0, "high_workload_flag"] == 1
    assert enriched.loc[0, "poor_sleep_flag"] == 1


def test_classify_risk() -> None:
    assert classify_risk(0.1) == "Low"
    assert classify_risk(0.5) == "Medium"
    assert classify_risk(0.8) == "High"


def test_summarize_columns_uses_dictionary_comprehension() -> None:
    summary = summarize_columns(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}))
    assert summary["a"]["mean"] == 2.0
    assert summary["b"]["missing"] == 0.0
