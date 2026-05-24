from sports_injury.benchmarking import run_benchmarks


if __name__ == "__main__":
    results = run_benchmarks("outputs/figures")
    print(results.to_string(index=False))
