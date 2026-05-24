from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from sports_injury.features import classify_risk
from sports_injury.preprocessing import build_preprocessor, prepare_features

LOGGER = logging.getLogger("sports_injury")


def candidate_models(random_state: int) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    target: str,
    id_column: str,
    model_dir: str | Path,
    random_state: int = 42,
    test_size: float = 0.2,
    cv_folds: int = 5,
) -> dict[str, Any]:
    split = prepare_features(df, target=target, id_column=id_column)
    X_train, X_test, y_train, y_test = train_test_split(
        split.X,
        split.y,
        test_size=test_size,
        stratify=split.y,
        random_state=random_state,
    )
    preprocessor = build_preprocessor(split.numeric_features, split.categorical_features)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    results: dict[str, dict[str, Any]] = {}
    trained: dict[str, Pipeline] = {}
    for name, estimator in candidate_models(random_state).items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        cv_scores = cross_val_score(pipeline, X_train, y_train, scoring="f1", cv=cv, n_jobs=-1)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "cv_f1_mean": float(np.mean(cv_scores)),
            "cv_f1_std": float(np.std(cv_scores)),
            "test_accuracy": float(accuracy_score(y_test, predictions)),
            "test_f1": float(f1_score(y_test, predictions)),
            "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        }
        trained[name] = pipeline
        LOGGER.info("%s F1=%.3f ROC-AUC=%.3f", name, results[name]["test_f1"], results[name]["test_roc_auc"])

    best_name = max(results, key=lambda item: results[item]["test_f1"])
    best_model = trained[best_name]
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    model_path = Path(model_dir) / "best_injury_model.joblib"
    metrics_path = Path(model_dir) / "metrics.json"
    joblib.dump(best_model, model_path)
    metrics = {"best_model": best_name, "models": results}
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"best_model": best_name, "model_path": str(model_path), "metrics": metrics, "test_features": X_test}


def predict_risk(model_path: str | Path, records: pd.DataFrame, low: float = 0.33, medium: float = 0.66) -> pd.DataFrame:
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model: Pipeline = joblib.load(model_path)
    probabilities = model.predict_proba(records)[:, 1]
    return records.assign(
        injury_probability=probabilities,
        risk_class=[classify_risk(float(prob), low, medium) for prob in probabilities],
    )
