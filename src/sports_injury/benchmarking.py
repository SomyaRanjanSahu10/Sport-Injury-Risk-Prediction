from __future__ import annotations

import asyncio
import math
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def cpu_bound_task(n: int) -> int:
    total = 0
    for value in range(2, n):
        root = int(math.sqrt(value)) + 1
        if all(value % divisor for divisor in range(2, root)):
            total += value
    return total


def io_bound_task(delay: float) -> float:
    time.sleep(delay)
    return delay


async def async_io_task(delay: float) -> float:
    await asyncio.sleep(delay)
    return delay


def _time_call(label: str, task_type: str, runner: Callable[[], object]) -> dict[str, float | str]:
    start = time.perf_counter()
    runner()
    elapsed = time.perf_counter() - start
    return {"method": label, "task_type": task_type, "seconds": elapsed}


async def _run_async_io(repeats: int, delay: float) -> list[float]:
    return await asyncio.gather(*(async_io_task(delay) for _ in range(repeats)))


def run_benchmarks(output_dir: str | Path, repeats: int = 12, cpu_n: int = 16000, delay: float = 0.08) -> pd.DataFrame:
    """Compare sequential, threading, multiprocessing and asyncio workloads."""

    rows: list[dict[str, float | str]] = []
    cpu_inputs = [cpu_n + idx * 7 for idx in range(repeats)]
    io_inputs = [delay for _ in range(repeats)]

    rows.append(_time_call("sequential", "CPU-bound", lambda: [cpu_bound_task(n) for n in cpu_inputs]))
    rows.append(
        _time_call(
            "threading",
            "CPU-bound",
            lambda: list(ThreadPoolExecutor().map(cpu_bound_task, cpu_inputs)),
        )
    )
    rows.append(
        _time_call(
            "multiprocessing",
            "CPU-bound",
            lambda: list(ProcessPoolExecutor().map(cpu_bound_task, cpu_inputs)),
        )
    )
    rows.append(_time_call("sequential", "IO-bound", lambda: [io_bound_task(d) for d in io_inputs]))
    rows.append(
        _time_call(
            "threading",
            "IO-bound",
            lambda: list(ThreadPoolExecutor().map(io_bound_task, io_inputs)),
        )
    )
    rows.append(_time_call("asyncio", "IO-bound", lambda: asyncio.run(_run_async_io(repeats, delay))))

    df = pd.DataFrame(rows)
    sequential_times = {
        row.task_type: row.seconds
        for row in df.itertuples(index=False)
        if row.method == "sequential"
    }
    summary = df.assign(
        speedup_vs_sequential=[
            sequential_times[str(row.task_type)] / float(row.seconds)
            for row in df.itertuples(index=False)
        ]
    ).sort_values(["task_type", "seconds"]).reset_index(drop=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "concurrency_benchmark_results.csv", index=False)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=summary, x="method", y="seconds", hue="task_type")
    plt.title("Concurrency vs Parallelism Benchmark")
    plt.tight_layout()
    plt.savefig(output / "concurrency_benchmark.png", dpi=160)
    plt.close()
    return summary


def average_prediction_latency(latencies: list[float]) -> float:
    return float(mean(latencies)) if latencies else 0.0
