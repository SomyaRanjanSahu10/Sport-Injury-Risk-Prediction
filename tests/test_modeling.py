from pathlib import Path

from sports_injury.data_loader import generate_sample_dataset
from sports_injury.modeling import predict_risk, train_and_evaluate
from sports_injury.preprocessing import prepare_features


def test_prepare_features_returns_feature_groups(tmp_path: Path) -> None:
    df = generate_sample_dataset(tmp_path / "data.csv", rows=80, seed=1)
    split = prepare_features(df, target="injury_next_30_days")
    assert "position" in split.categorical_features
    assert "age" in split.numeric_features
    assert len(split.X) == len(split.y)


def test_train_and_predict_small_dataset(tmp_path: Path) -> None:
    df = generate_sample_dataset(tmp_path / "data.csv", rows=180, seed=3)
    result = train_and_evaluate(
        df,
        target="injury_next_30_days",
        id_column="player_id",
        model_dir=tmp_path,
        cv_folds=3,
    )
    assert Path(result["model_path"]).exists()
    predictions = predict_risk(result["model_path"], result["test_features"].head(5))
    assert {"injury_probability", "risk_class"}.issubset(predictions.columns)
    assert predictions["injury_probability"].between(0, 1).all()
