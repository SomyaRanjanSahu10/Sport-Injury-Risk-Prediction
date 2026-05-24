from __future__ import annotations

import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("sports_injury")


REQUIRED_COLUMNS: set[str] = {
    "player_id",
    "age",
    "position",
    "training_hours_week",
    "matches_last_30_days",
    "sleep_hours",
    "recovery_score",
    "previous_injuries",
    "fatigue_score",
    "body_mass_index",
    "acute_workload",
    "chronic_workload",
    "injury_next_30_days",
}


def generate_sample_dataset(path: str | Path, rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic sports-science style dataset for offline execution."""

    rng = np.random.default_rng(seed)
    positions = np.array(["Goalkeeper", "Defender", "Midfielder", "Forward"])
    player_ids = [f"P{idx:04d}" for idx in range(1, rows + 1)]
    position = rng.choice(positions, rows, p=[0.12, 0.34, 0.34, 0.20])
    age = rng.integers(18, 36, rows)
    training_hours = np.clip(rng.normal(9.5, 2.4, rows), 3, 18)
    matches = rng.poisson(4, rows)
    sleep = np.clip(rng.normal(7.1, 0.9, rows), 4.5, 9.5)
    recovery = np.clip(rng.normal(72, 13, rows), 20, 100)
    previous = rng.poisson(1.2, rows)
    fatigue = np.clip(rng.normal(48, 18, rows), 1, 100)
    bmi = np.clip(rng.normal(23.2, 2.0, rows), 18, 31)
    chronic = np.clip(rng.normal(420, 95, rows), 150, 750)
    acute = np.clip(chronic * rng.normal(1.05, 0.25, rows), 100, 950)

    workload_ratio = acute / np.maximum(chronic, 1)
    position_risk = {"Goalkeeper": -0.25, "Defender": 0.15, "Midfielder": 0.08, "Forward": 0.20}
    logits = (
        -4.0
        + 0.08 * (age - 24)
        + 0.18 * previous
        + 0.036 * fatigue
        - 0.030 * recovery
        - 0.20 * (sleep - 7)
        + 1.25 * (workload_ratio > 1.35)
        + 0.18 * matches
        + np.array([position_risk[p] for p in position])
    )
    probabilities = 1 / (1 + np.exp(-logits))
    injury = rng.binomial(1, probabilities)

    df = pd.DataFrame(
        {
            "player_id": player_ids,
            "age": age,
            "position": position,
            "training_hours_week": training_hours.round(2),
            "matches_last_30_days": matches,
            "sleep_hours": sleep.round(2),
            "recovery_score": recovery.round(2),
            "previous_injuries": previous,
            "fatigue_score": fatigue.round(2),
            "body_mass_index": bmi.round(2),
            "acute_workload": acute.round(2),
            "chronic_workload": chronic.round(2),
            "injury_next_30_days": injury,
        }
    )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    LOGGER.info("Generated sample dataset at %s with %s rows", path, rows)
    return df


def load_dataset(path: str | Path, generate_if_missing: bool = True, rows: int = 1200) -> pd.DataFrame:
    """Load CSV data and validate expected columns."""

    data_path = Path(path)
    if not data_path.exists():
        if not generate_if_missing:
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        return generate_sample_dataset(data_path, rows=rows)

    try:
        df = pd.read_csv(data_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset is empty: {data_path}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to read dataset {data_path}: {exc}") from exc

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    duplicate_count = int(df.duplicated("player_id").sum())
    position_counts = Counter(df["position"])
    grouped_ids: dict[str, list[str]] = defaultdict(list)
    for row in df[["player_id", "position"]].itertuples(index=False):
        grouped_ids[row.position].append(row.player_id)
    LOGGER.info(
        "Loaded %s rows; duplicate player ids=%s; positions=%s",
        len(df),
        duplicate_count,
        dict(position_counts),
    )
    LOGGER.debug("Example grouped ids: %s", {k: v[:3] for k, v in grouped_ids.items()})
    return df
