# Final Report: Sports Injury Risk Prediction System

This report accompanies the executable Python project. It follows the required 25-section structure in `README.md` and summarizes the academic contribution: a complete sports analytics workflow with preprocessing, feature engineering, statistical EDA, ML model comparison, static and interactive visualizations, concurrency benchmarking, TDD, logging, and deployment readiness.

## Dataset
Primary recommended dataset: Kaggle "University Football Injury Prediction Dataset" by yuanchunhong. Offline execution is supported through a deterministic sample-data generator that models realistic player workload, fatigue, recovery, and injury-history relationships.

## Statistical Analysis
The workflow uses descriptive statistics, missingness summaries, correlation analysis, class balance inspection, and grouped injury rates by player position.

## ML Analysis
Two classifiers are compared using stratified splitting, cross-validation, F1-score, accuracy, ROC-AUC, confusion matrix, and classification report. The best pipeline is serialized with `joblib`.

## Computational Analysis
Vectorized Pandas operations keep preprocessing linear in row count. Multiprocessing is evaluated for CPU-bound operations, while threading and AsyncIO are evaluated for IO-bound workloads.

## Submission Notes
Run the project before submission so generated metrics and plots reflect the evaluator's machine:

```bash
pip install -r requirements.txt
pip install -e .
python -m sports_injury.main --config configs/config.yaml
pytest
```
