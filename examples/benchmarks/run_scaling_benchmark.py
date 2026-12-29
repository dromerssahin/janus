#!/usr/bin/env python3
"""Controlled wall-clock and peak RSS (MB) scaling benchmark for Janus v0.2.0.

Fixes prior confounding:
- Holds `n_gen = 100` strictly constant across all N and D scaling runs.
- Separates pure-Rust and mixed (Rust + classical Python) suites without switching mid-series.
- Runs 3 repetitions per configuration and records median, mean, and sample SD.
- Isolates bare Python/PyTorch/ctgan/scipy/sklearn import overhead (wall time + peak RSS).
- Records CPU model, RAM, OS/kernel, rustc, and Python version metadata.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REPEATS = 3
FIXED_N_GEN = 100


def find_janus_cli() -> Path:
    for cand in (
        REPO / "target/release/janus-cli",
        REPO / "target/debug/janus-cli",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "janus-cli binary not found; run `cargo build --release --offline -p janus-cli` first"
    )


def detect_hardware_metadata() -> dict:
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram_gb = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gb = round(kb / (1024.0 * 1024.0), 2)
                break
    except OSError:
        pass
    rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()
    py_ver = subprocess.run(
        ["uv", "run", "--offline", "python", "--version"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "rustc_version": rustc,
        "python_version": py_ver,
        "repeats_per_config": REPEATS,
        "fixed_n_gen": FIXED_N_GEN,
    }


def gen_synthetic_csv(path: Path, n_rows: int, d_cols: int, seed: int = 123) -> None:
    rng = np.random.default_rng(seed)
    n_cat = max(1, d_cols // 5)
    n_num = d_cols - n_cat
    headers = [f"num_{j}" for j in range(n_num)] + [f"cat_{j}" for j in range(n_cat)]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for _ in range(n_rows):
            nums = [f"{rng.normal(0.0, 1.0):.4f}" if rng.random() > 0.1 else "NA" for _ in range(n_num)]
            cats = [str(rng.choice(["A", "B", "C", "NA"], p=[0.45, 0.30, 0.15, 0.10])) for _ in range(n_cat)]
            w.writerow(nums + cats)


def run_timed(cmd: list[str], cwd: Path) -> tuple[float, float | None]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, status, rusage = os.wait4(proc.pid, 0)
    elapsed = time.perf_counter() - t0
    _out = proc.stdout.read() if proc.stdout else ""
    err = proc.stderr.read() if proc.stderr else ""
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError(f"cmd failed (rc={rc}): {err[-800:]}")
    # On Linux, rusage.ru_maxrss is peak resident set size in KiB across child and descendants.
    rss_mb = round(rusage.ru_maxrss / 1024.0, 2) if rusage.ru_maxrss > 0 else None
    return round(elapsed, 3), rss_mb


def summarize_reps(times: list[float], rss_vals: list[float]) -> dict:
    return {
        "wall_seconds_runs": times,
        "wall_seconds_median": round(statistics.median(times), 3),
        "wall_seconds_mean": round(statistics.mean(times), 3),
        "wall_seconds_sd": round(statistics.stdev(times), 3) if len(times) >= 2 else 0.0,
        "peak_rss_mb_runs": rss_vals,
        "peak_rss_mb_median": round(statistics.median(rss_vals), 2) if rss_vals else None,
        "peak_rss_mb_mean": round(statistics.mean(rss_vals), 2) if rss_vals else None,
        "peak_rss_mb_sd": round(statistics.stdev(rss_vals), 2) if len(rss_vals) >= 2 else 0.0,
    }


def bench_case(cli: Path, n_rows: int, d_cols: int, cands: list[str], label: str) -> dict:
    times: list[float] = []
    rss_vals: list[float] = []
    for rep in range(REPEATS):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "synth_scale.csv"
            cfg = tdp / "cfg.yaml"
            out = tdp / "out"
            gen_synthetic_csv(src, n_rows, d_cols, seed=n_rows + d_cols + rep * 17)
            cfg.write_text(
                f"""schema_version: "2"
protocol_id: scaling-{label}-r{rep}
contract_id: scaling-v020
candidate_names: {json.dumps(cands)}
outer_split_seeds: [42]
train_proportion: 0.70
sample_count_per_draw: {FIXED_N_GEN}
inner_sample_seeds: [11]
min_count_suppression: 5
include_legacy_tvd: false
privacy_config:
  quasi_identifiers: [num_0, cat_0]
  exclude_derived_columns: []
""",
                encoding="utf-8",
            )
            secs, rss_mb = run_timed(
                [str(cli), "benchmark-suite", "--config", str(cfg), "--input", str(src), "--output", str(out)],
                cwd=REPO,
            )
            times.append(secs)
            if rss_mb is not None:
                rss_vals.append(rss_mb)
    entry = {
        "label": label,
        "n_rows": n_rows,
        "d_cols": d_cols,
        "n_gen": FIXED_N_GEN,
        "candidates": cands,
    }
    entry.update(summarize_reps(times, rss_vals))
    return entry


def bench_python_import_baseline() -> dict:
    times: list[float] = []
    rss_vals: list[float] = []
    cmd = [
        "uv",
        "run",
        "--offline",
        "python",
        "-c",
        "import numpy, pandas, scipy.stats, sklearn.tree, torch, ctgan",
    ]
    for _ in range(REPEATS):
        secs, rss_mb = run_timed(cmd, cwd=REPO)
        times.append(secs)
        if rss_mb is not None:
            rss_vals.append(rss_mb)
    entry = {"label": "python_bridge_import_overhead_only"}
    entry.update(summarize_reps(times, rss_vals))
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled scaling benchmark for Janus v0.2.0.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "janus_scaling_benchmark_v020.json",
        help="Destination JSON path (defaults to temporary directory).",
    )
    args = parser.parse_args()
    cli = find_janus_cli()

    rust_cands = ["marginal", "forest", "dag", "interaction-dag"]
    mixed_cands = ["marginal", "forest", "dag", "interaction-dag", "gaussian-copula", "cart-synthpop"]

    results = {
        "metadata": detect_hardware_metadata(),
        "python_import_baseline": bench_python_import_baseline(),
        "n_scaling_d25_rust": [],
        "n_scaling_d25_mixed": [],
        "d_scaling_n200_rust": [],
        "d_scaling_n200_mixed": [],
        "per_family_n126_d50": [],
    }
    print(results["metadata"], flush=True)
    print(results["python_import_baseline"], flush=True)

    for n in (100, 500, 2000, 10000):
        r = bench_case(cli, n, 25, rust_cands, f"n{n}_d25_rust")
        print(r, flush=True)
        results["n_scaling_d25_rust"].append(r)

    for n in (100, 500, 2000):
        r = bench_case(cli, n, 25, mixed_cands, f"n{n}_d25_mixed")
        print(r, flush=True)
        results["n_scaling_d25_mixed"].append(r)

    for d in (10, 25, 50, 100):
        r = bench_case(cli, 200, d, rust_cands, f"n200_d{d}_rust")
        print(r, flush=True)
        results["d_scaling_n200_rust"].append(r)

    for d in (10, 25, 50, 100):
        r = bench_case(cli, 200, d, mixed_cands, f"n200_d{d}_mixed")
        print(r, flush=True)
        results["d_scaling_n200_mixed"].append(r)

    for fam in (
        "marginal",
        "forest",
        "dag",
        "interaction-dag",
        "gaussian-copula",
        "cart-synthpop",
        "neural-ctgan",
        "neural-tvae",
        "neural-ctgan-tuned",
        "neural-tvae-tuned",
    ):
        r = bench_case(cli, 126, 50, [fam], f"fam_{fam}_n126_d50")
        print(r, flush=True)
        results["per_family_n126_d50"].append(r)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
