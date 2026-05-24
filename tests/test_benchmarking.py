from sports_injury.benchmarking import average_prediction_latency, run_benchmarks


def test_average_prediction_latency_handles_empty() -> None:
    assert average_prediction_latency([]) == 0.0


def test_run_benchmarks_creates_expected_methods(tmp_path) -> None:
    df = run_benchmarks(tmp_path, repeats=3, cpu_n=400, delay=0.001)
    assert {"sequential", "threading", "multiprocessing", "asyncio"}.issubset(set(df["method"]))
    assert (tmp_path / "concurrency_benchmark_results.csv").exists()
