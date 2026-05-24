# Sports Injury Risk Prediction System using Machine Learning

## 1. Project Title
Sports Injury Risk Prediction System using Machine Learning, Visual Analytics, Concurrency Benchmarks, and TDD.

## 2. Domain Selection
Sports Analytics. The system helps coaches, performance analysts, and medical teams classify player injury risk from workload, fatigue, recovery, sleep, age, position, and injury-history indicators.

## 3. Problem Statement
Sports teams collect training and wellness data, but injury-prevention decisions are often reactive. This project builds a reproducible Python workflow that predicts whether a football player is at risk of injury in the next 30 days and explains the computational trade-offs required for scaling predictions.

## 4. Dataset Source
Recommended source: Kaggle, "University Football Injury Prediction Dataset" by yuanchunhong, and related public sports injury prediction datasets. The repository also includes a deterministic generator in `sports_injury.data_loader.generate_sample_dataset` so the project runs without external credentials. Replace `data/raw/player_injury_data.csv` with the Kaggle CSV when available.

## 5. Objectives
- Build a complete data science pipeline from loading to model evaluation.
- Use advanced Python concepts: dataclasses, comprehensions, generators, collections, OOP-style configuration, exceptions, logging, and file operations.
- Engineer sports-science features such as acute:chronic workload ratio and fatigue-recovery interaction.
- Train and compare Logistic Regression and Random Forest classifiers.
- Produce static 2D charts and interactive Plotly 3D visual analytics.
- Benchmark threading, multiprocessing, and AsyncIO for CPU-bound and IO-bound tasks.
- Provide a pytest-based TDD mini framework with debugging and CI/CD readiness.

## 6. System Architecture
The architecture is layered:

- `configs/`: external YAML configuration.
- `src/sports_injury/`: reusable application package.
- `data/`: raw and processed CSV files.
- `outputs/models/`: trained model and metrics.
- `outputs/figures/`: static and interactive visualizations plus benchmark results.
- `tests/`: pytest tests for TDD.
- `scripts/` and `benchmarks/`: command-line automation.

## 7. Folder Structure
```text
DSF/
  configs/config.yaml
  data/raw/
  data/processed/
  outputs/figures/
  outputs/models/
  logs/
  src/sports_injury/
    config.py
    data_loader.py
    features.py
    preprocessing.py
    modeling.py
    visualization.py
    benchmarking.py
    main.py
  scripts/
    run_pipeline.py
    debug_preprocessing_demo.py
  benchmarks/run_concurrency_benchmark.py
  tests/
  README.md
  requirements.txt
  pyproject.toml
```

## 8. Full Source Code
All executable source code is in `src/sports_injury/`, with tests in `tests/`. Key modules:

- `config.py`: dataclass-backed YAML access.
- `logging_config.py`: file and console logging.
- `data_loader.py`: CSV loading, validation, advanced collections, and deterministic sample dataset generation.
- `features.py`: feature engineering and risk classification.
- `preprocessing.py`: scikit-learn preprocessing pipeline.
- `modeling.py`: model comparison, cross-validation, metrics, persistence, and prediction.
- `visualization.py`: Matplotlib, Seaborn, and Plotly visualizations.
- `benchmarking.py`: concurrency and parallelism experiments.
- `main.py`: command-line orchestrator.

## 9. Step-by-Step Explanation
1. Load config from `configs/config.yaml`.
2. Configure logging into `logs/sports_injury.log`.
3. Load `data/raw/player_injury_data.csv`; generate sample data if missing.
4. Validate required columns and save a processed copy.
5. Create engineered workload, recovery, fatigue, sleep, and match-density features.
6. Build a preprocessing pipeline with median imputation, scaling, and one-hot encoding.
7. Train candidate models with stratified train-test split and cross-validation.
8. Save best model and metrics.
9. Generate static and interactive visualizations.
10. Run concurrency benchmarks and save timing charts.

## 10. Data Preprocessing
Preprocessing uses scikit-learn `Pipeline` and `ColumnTransformer`:

- Numeric features: median imputation and standard scaling.
- Categorical features: mode imputation and one-hot encoding.
- Target: `injury_next_30_days`.
- Dropped identifier: `player_id`.

## 11. EDA
The project generates:

- Injury outcomes by player position.
- Correlation heatmap across numeric predictors.
- Workload-ratio distributions by injury outcome.
- Interactive 3D workload-recovery-fatigue risk space.

## 12. Machine Learning Model
Models compared:

- Logistic Regression: interpretable linear baseline with class weighting.
- Random Forest: non-linear ensemble robust to feature interactions.

Evaluation metrics:

- Accuracy
- F1-score
- ROC-AUC
- Confusion matrix
- Classification report
- Cross-validation F1 mean and standard deviation

## 13. Visualization Section
Outputs are written to `outputs/figures/`:

- `injury_by_position.png`
- `correlation_heatmap.png`
- `model_comparison.png`
- `interactive_3d_risk_space.html`
- `interactive_workload_box.html`
- `concurrency_benchmark.png`

## 14. Concurrency vs Parallelism Benchmark
The benchmark compares:

- Sequential execution
- Threading
- Multiprocessing
- AsyncIO

CPU-bound task: repeated prime-sum computation.  
IO-bound task: simulated waiting with `sleep` and `asyncio.sleep`.

Run:
```bash
python benchmarks/run_concurrency_benchmark.py
```

Results are saved to `outputs/figures/concurrency_benchmark_results.csv`.

## 15. GIL Explanation
The Global Interpreter Lock allows only one thread to execute Python bytecode at a time inside one CPython process. Because of this, threads often do not speed up CPU-heavy pure Python code. Multiprocessing creates separate Python processes, each with its own interpreter and GIL, so it is better for CPU-bound workloads. Threading and AsyncIO are preferred for IO-bound workloads where time is spent waiting for files, APIs, databases, or network responses.

## 16. TDD Framework
The TDD approach is:

1. Write failing tests for expected behavior.
2. Implement the smallest production code to pass.
3. Refactor while keeping tests green.

Test categories:

- Data loading and validation.
- Feature engineering.
- Preprocessing.
- Model training and prediction.
- Utility and exception behavior.
- Benchmark output generation.

## 17. Unit Tests
Run:
```bash
pytest
```

The tests use `tmp_path` fixtures to avoid polluting project data folders.

## 18. Debugging with pdb
Run:
```bash
python scripts/debug_preprocessing_demo.py
```

Useful pdb commands:

- `n`: next line
- `s`: step into function
- `p df.head()`: print dataframe preview
- `p split.numeric_features`: inspect generated feature groups
- `c`: continue

## 19. Computational Efficiency Analysis
- Pandas vectorization is used for feature engineering, avoiding slow row-by-row loops.
- Generator expressions appear in prime checking and reduce intermediate memory allocation.
- Sets validate required columns in O(1) average membership time.
- Dictionary comprehensions summarize numeric columns cleanly.
- Model persistence prevents retraining for every prediction call.
- Multiprocessing is used for CPU-bound work; AsyncIO/threading are used for IO-bound waiting.

## 20. Time & Space Complexity
- CSV loading: O(n * m), where n is rows and m is columns.
- Required-column validation: O(m).
- Feature engineering: O(n), vectorized over columns.
- One-hot encoding: O(n * c), where c is expanded categories.
- Random Forest training: approximately O(trees * samples * features * log(samples)).
- Prediction: approximately O(trees * tree_depth) per record for Random Forest.
- Space complexity: O(n * m) for DataFrame plus transformed feature matrix.

## 21. Results & Conclusion
Expected output includes trained models, metric JSON, charts, interactive dashboards, and benchmark tables. On the included generated dataset, Logistic Regression may win on F1 because the synthetic risk equation is partly linear and the positive class is intentionally scarce. The concurrency benchmark demonstrates that multiprocessing can help CPU-bound work when task size is large enough to overcome process overhead, while AsyncIO/threading excel for IO-bound tasks.

## 22. Future Scope
- Use real club GPS and wellness streams.
- Add SHAP explainability.
- Add temporal injury prediction with rolling windows.
- Deploy as a FastAPI service.
- Add a Streamlit dashboard.
- Add model monitoring for drift.

## 23. Setup and Execution
Create a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Run the full pipeline:
```bash
python -m sports_injury.main --config configs/config.yaml
```

Run tests:
```bash
pytest
```

## 24. requirements.txt
See `requirements.txt` in the project root.

## 25. Viva Questions with Answers
1. What is the target variable?  
   `injury_next_30_days`, a binary label indicating whether the player is expected to be injured in the next 30 days.

2. Why use acute:chronic workload ratio?  
   It captures sudden workload spikes relative to the athlete's usual training load, a common injury-risk indicator.

3. Why compare Logistic Regression and Random Forest?  
   Logistic Regression provides an interpretable baseline; Random Forest captures non-linear interactions.

4. Why use F1-score?  
   Injury datasets may be imbalanced, and F1 balances precision and recall.

5. What is the GIL?  
   It is CPython's lock that prevents multiple threads from executing Python bytecode simultaneously in one process.

6. When is multiprocessing better?  
   For CPU-bound tasks such as heavy computation or large-scale batch prediction.

7. When is AsyncIO better?  
   For IO-bound tasks such as API calls, database reads, and network waiting.

8. What makes the project modular?  
   Each responsibility is separated into focused modules: loading, features, preprocessing, modeling, visualization, benchmarking, and CLI orchestration.

9. How is exception handling implemented?  
   File, config, missing-column, empty-data, and missing-model errors are explicitly raised with meaningful messages.

10. How is deployment readiness addressed?  
    The project includes `requirements.txt`, `pyproject.toml`, CLI execution, logging, tests, and CI/CD-ready commands.
