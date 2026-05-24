from pathlib import Path

import pandas as pd
import pytest

from sports_injury.data_loader import REQUIRED_COLUMNS, generate_sample_dataset, load_dataset


def test_generate_sample_dataset_has_required_columns(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    df = generate_sample_dataset(path, rows=50, seed=7)
    assert path.exists()
    assert REQUIRED_COLUMNS.issubset(df.columns)
    assert len(df) == 50


def test_load_dataset_raises_for_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame({"player_id": ["P1"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path, generate_if_missing=False)


def test_load_dataset_missing_file_can_generate(tmp_path: Path) -> None:
    path = tmp_path / "generated.csv"
    df = load_dataset(path, generate_if_missing=True, rows=20)
    assert len(df) == 20
    assert path.exists()
