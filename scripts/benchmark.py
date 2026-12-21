#!/usr/bin/env python3
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {"c-pthreads": 48, "c-openmp": 48, "c-mpi": 112, "python-mpi": 112}
FIELDS = (
    "environment", "job_id", "timestamp_utc", "implementation", "case", "n", "iterations",
    "workers", "nodes", "repeat", "seconds", "wall_seconds", "update_inf", "residual_inf", "error_inf",
)


def worker_counts(spec, limit):
    if spec == "full":
        return list(range(1, limit + 1))
    points = set()
    for item in spec.split(","):
        ends = [int(value) for value in item.split("-")]
        if len(ends) not in (1, 2) or not 1 <= ends[0] <= ends[-1] <= limit:
            raise ValueError(f"worker counts must be within 1..{limit}: {item}")
        points.update(range(ends[0], ends[-1] + 1))
    return sorted(points)


def run(impl, workers, n, iterations, count=1):
    command = [
        "bash", str(ROOT / "scripts/launch.sh"), impl, str(workers),
        "--case", "sine", "--n", str(n), "--iters", str(iterations),
    ]
    start = time.monotonic()
    env = dict(os.environ, POISSON_MPI_RUNS=str(count))
    process = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    wall = time.monotonic() - start
    if process.returncode:
        raise RuntimeError(f"{impl} p={workers} exited with {process.returncode}\n{process.stdout}")
    try:
        results = [json.loads(line) for line in process.stdout.splitlines()]
    except ValueError as error:
        raise RuntimeError(f"Expected JSON results: {process.stdout!r}") from error
    if len(results) != count:
        raise ValueError(f"expected {count} results, got {len(results)}")
    for stats in results:
        validate(stats, impl, workers, n, iterations)
        stats["wall_seconds"] = wall / count
    return results


def validate(stats, impl, workers, n, iterations):
    expected = (impl, workers, n, iterations, "sine", "fixed")
    actual = tuple(stats[key] for key in ("implementation", "workers", "n", "iterations", "case", "state"))
    if actual != expected:
        raise ValueError(f"unexpected workload or launch size: {stats}")
    for key in ("seconds", "update_inf", "residual_inf", "error_inf"):
        if not math.isfinite(stats[key]) or stats[key] < 0:
            raise ValueError(f"invalid {key}: {stats}")
    if stats["seconds"] <= 0:
        raise ValueError(f"nonpositive solver time: {stats}")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("implementation", choices=LIMITS)
    parser.add_argument("--workers", default="full", help="full or comma-separated numbers/ranges, e.g. 1,4,8-16")
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        counts = worker_counts(args.workers, LIMITS[args.implementation])
    except ValueError as error:
        parser.error(str(error))
    if not 1 <= max(counts) <= args.n <= 8190 or not 1 <= args.iters <= 100_000_000:
        parser.error("need workers <= n <= 8190 and 1 <= iters <= 100000000")
    if args.repeats < 1 or args.warmups < 0:
        parser.error("need at least one repeat and zero or more warmups")

    job = os.environ.get("SLURM_JOB_ID", "")
    ranks_per_node = int(os.environ.get("RANKS_PER_NODE", "56"))
    if ranks_per_node <= 0:
        parser.error("RANKS_PER_NODE must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.csv")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    reference = None
    with partial.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        file.flush()
        for workers in counts:
            count = args.warmups + args.repeats
            workload = (args.implementation, workers, args.n, args.iters)
            if args.implementation.endswith("-mpi") and count <= 100:
                results = run(*workload, count)
            else:
                results = [run(*workload)[0] for _ in range(count)]
            times = []
            for repeat, stats in enumerate(results[args.warmups:], 1):
                metrics = tuple(stats[key] for key in ("update_inf", "residual_inf", "error_inf"))
                if reference is None:
                    reference = metrics
                elif any(not math.isclose(value, baseline, rel_tol=1e-10, abs_tol=1e-10)
                         for value, baseline in zip(metrics, reference)):
                    raise ValueError(f"metrics changed between runs: {metrics} vs {reference}")
                stats.update(
                    environment="slurm" if job else "local",
                    job_id=job,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    repeat=repeat,
                    nodes=math.ceil(workers / ranks_per_node) if job and args.implementation.endswith("-mpi") else 1,
                )
                writer.writerow(stats)
                file.flush()
                times.append(f"{stats['seconds']:.6f}")
            print(f"{args.implementation} p={workers}: {' '.join(times)} s", flush=True)
    partial.rename(args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
