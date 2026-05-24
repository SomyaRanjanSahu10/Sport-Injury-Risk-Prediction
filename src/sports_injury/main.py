from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sports_injury.benchmarking import run_benchmarks
from sports_injury.config import AppConfig
from sports_injury.data_loader import load_dataset
from sports_injury.logging_config import configure_logging
from sports_injury.modeling import train_and_evaluate
from sports_injury.visualization import create_visualizations


def run_pipeline(config_path: str) -> None:
    config = AppConfig.from_yaml(config_path)
    logger = configure_logging(config.get("paths.log_file", "logs/sports_injury.log"))
    logger.info("Starting sports injury pipeline")

    df = load_dataset(
        config.get("paths.raw_data"),
        generate_if_missing=bool(config.get("data.generate_if_missing", True)),
        rows=int(config.get("data.sample_rows", 1200)),
    )
    processed_path = Path(config.get("paths.processed_data"))
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    logger.info("Saved processed dataset copy to %s", processed_path)

    training = train_and_evaluate(
        df=df,
        target=config.get("data.target"),
        id_column=config.get("data.id_column", "player_id"),
        model_dir=config.get("paths.model_dir"),
        random_state=config.random_state,
        test_size=float(config.get("model.test_size", 0.2)),
        cv_folds=int(config.get("model.cv_folds", 5)),
    )
    figures = create_visualizations(df, training["metrics"], config.get("paths.figure_dir"))
    benchmark = run_benchmarks(config.get("paths.figure_dir"))
    logger.info("Best model: %s", training["best_model"])
    logger.info("Created %s visual assets", len(figures))
    logger.info("Benchmark rows: %s", len(benchmark))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sports Injury Risk Prediction System")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        run_pipeline(parse_args().config)
    except Exception:
        logging.getLogger("sports_injury").exception("Pipeline failed")
        raise
