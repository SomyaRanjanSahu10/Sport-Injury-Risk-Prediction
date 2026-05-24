from __future__ import annotations

import numpy as np
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create sports-science features used by the ML pipeline."""

    frame = df.copy()
    frame["workload_ratio"] = frame["acute_workload"] / frame["chronic_workload"].replace(0, np.nan)
    frame["match_density"] = frame["matches_last_30_days"] / 30
    frame["training_load_per_hour"] = frame["acute_workload"] / frame["training_hours_week"].replace(0, np.nan)
    frame["recovery_deficit"] = 100 - frame["recovery_score"]
    frame["fatigue_recovery_interaction"] = frame["fatigue_score"] * frame["recovery_deficit"]
    frame["high_workload_flag"] = (frame["workload_ratio"] > 1.35).astype(int)
    frame["poor_sleep_flag"] = (frame["sleep_hours"] < 6.5).astype(int)
    return frame.replace([np.inf, -np.inf], np.nan)


def classify_risk(probability: float, low: float = 0.33, medium: float = 0.66) -> str:
    if probability < low:
        return "Low"
    if probability < medium:
        return "Medium"
    return "High"


def summarize_columns(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    numeric_columns = df.select_dtypes(include="number").columns
    return {
        column: {
            "mean": float(df[column].mean()),
            "std": float(df[column].std()),
            "missing": float(df[column].isna().mean()),
        }
        for column in numeric_columns
    }
