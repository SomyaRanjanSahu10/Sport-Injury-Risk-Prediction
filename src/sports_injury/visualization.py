from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns

from sports_injury.features import add_engineered_features


def create_visualizations(df: pd.DataFrame, metrics: dict, figure_dir: str | Path) -> list[str]:
    output = Path(figure_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    enriched = add_engineered_features(df)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(9, 5))
    sns.countplot(data=enriched, x="position", hue="injury_next_30_days")
    plt.title("Injury Outcomes by Playing Position")
    plt.tight_layout()
    path = output / "injury_by_position.png"
    plt.savefig(path, dpi=160)
    plt.close()
    paths.append(str(path))

    plt.figure(figsize=(9, 6))
    numeric = enriched.select_dtypes(include="number")
    sns.heatmap(numeric.corr(), cmap="vlag", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    path = output / "correlation_heatmap.png"
    plt.savefig(path, dpi=160)
    plt.close()
    paths.append(str(path))

    model_scores = [
        {"model": name, "metric": metric, "score": values[metric]}
        for name, values in metrics["models"].items()
        for metric in ("test_accuracy", "test_f1", "test_roc_auc")
    ]
    score_df = pd.DataFrame(model_scores)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=score_df, x="model", y="score", hue="metric")
    plt.ylim(0, 1)
    plt.title("Model Performance Comparison")
    plt.tight_layout()
    path = output / "model_comparison.png"
    plt.savefig(path, dpi=160)
    plt.close()
    paths.append(str(path))

    fig = px.scatter_3d(
        enriched,
        x="acute_workload",
        y="recovery_score",
        z="fatigue_score",
        color=enriched["injury_next_30_days"].astype(str),
        hover_data=["player_id", "position", "workload_ratio"],
        title="3D Injury Risk Space: Workload, Recovery, Fatigue",
    )
    path = output / "interactive_3d_risk_space.html"
    fig.write_html(path)
    paths.append(str(path))

    fig = px.box(
        enriched,
        x="injury_next_30_days",
        y="workload_ratio",
        color="position",
        title="Interactive Workload Ratio Distribution by Injury Outcome",
    )
    path = output / "interactive_workload_box.html"
    fig.write_html(path)
    paths.append(str(path))

    (output / "visualization_manifest.json").write_text(json.dumps(paths, indent=2), encoding="utf-8")
    return paths
