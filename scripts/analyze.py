#!/usr/bin/env python3
"""Compute strong-scaling metrics from a set of raw CSV files."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median

from benchmark import LIMITS


def load(paths, min_repeats, full):
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("the same input file was provided more than once")
    samples = defaultdict(list)
    signatures = set()
    placements = defaultdict(set)
    reference = None
    for path in paths:
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                signatures.add(tuple(row[key] for key in ("environment", "case", "n", "iterations")))
                impl = row["implementation"]
                workers = int(row["workers"])
                elapsed = float(row["seconds"])
                if impl not in LIMITS or not 1 <= workers <= LIMITS[impl] or not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError(f"invalid benchmark row in {path}: {row}")
                metrics = tuple(float(row[key]) for key in ("update_inf", "residual_inf", "error_inf"))
                if not all(math.isfinite(value) and value >= 0 for value in metrics):
                    raise ValueError(f"invalid numerical metrics in {path}: {row}")
                if reference is None:
                    reference = metrics
                elif any(not math.isclose(value, baseline, rel_tol=1e-9, abs_tol=1e-9)
                         for value, baseline in zip(metrics, reference)):
                    raise ValueError(f"numerical metrics disagree across runs in {path}")
                key = (impl, workers)
                samples[key].append(elapsed)
                placements[key].add(int(row["nodes"]))
    if len(signatures) != 1:
        raise ValueError("expected a single environment, case, grid size and iteration count")
    if any(len(nodes) != 1 for nodes in placements.values()):
        raise ValueError("mixed node counts for the same implementation and worker count")
    if full:
        missing = [(impl, p) for impl, end in LIMITS.items() for p in range(1, end + 1)
                   if len(samples.get((impl, p), ())) < min_repeats]
        if missing:
            raise ValueError(f"{len(missing)} incomplete configurations, first 12: {missing[:12]}")

    rows = []
    for impl, workers in sorted(samples, key=lambda key: (list(LIMITS).index(key[0]), key[1])):
        values = samples[impl, workers]
        if len(values) < min_repeats or len(samples.get((impl, 1), ())) < min_repeats:
            raise ValueError(f"insufficient samples for {impl}, p={workers} or its p=1 baseline")
        seconds = median(values)
        speedup = median(samples[impl, 1]) / seconds
        rows.append({
            "implementation": impl, "workers": workers, "nodes": next(iter(placements[impl, workers])),
            "samples": len(values), "median_seconds": seconds, "min_seconds": min(values),
            "max_seconds": max(values), "speedup": speedup, "efficiency": speedup / workers,
        })
    return signatures.pop(), rows


def write_report(directory, signature, rows):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    environment, case, n, iterations = signature
    lines = [
        "# Масштабирование решения", "",
        f"Среда `{environment}`, задача `{case}`, сетка {n}×{n} внутренних узлов, {iterations} итераций.", "",
        "| Реализация | p | Узлы | Повторы | Медиана, с | Мин., с | Макс., с | Ускорение | Эффективность |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {implementation} | {workers} | {nodes} | {samples} | {median_seconds:.6f} | "
            "{min_seconds:.6f} | {max_seconds:.6f} | {speedup:.3f}× | {efficiency:.1%} |".format(**row)
        )
    lines.extend(["", "## Лучшее измеренное время", ""])
    for impl in LIMITS:
        subset = [row for row in rows if row["implementation"] == impl]
        if subset:
            best = min(subset, key=lambda row: row["median_seconds"])
            last = subset[-1]
            lines.append(
                f"- **{impl}** — минимум при p={best['workers']}, "
                f"{best['median_seconds']:.6f} с ({best['speedup']:.3f}×). "
                f"При p={last['workers']} эффективность {last['efficiency']:.1%}."
            )
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(directory, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specifications = (
        ("median_seconds", "Время, с"), ("speedup", "Ускорение T₁/Tₚ"), ("efficiency", "Эффективность, %"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, (key, label) in zip(axes, specifications):
        for impl in LIMITS:
            subset = [row for row in rows if row["implementation"] == impl]
            if subset:
                ax.plot([row["workers"] for row in subset],
                        [row[key] * (100 if key == "efficiency" else 1) for row in subset],
                        marker=".", markersize=3, label=impl)
        ax.set_xlabel("Число потоков / MPI-рангов")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].set_yscale("log")
    axes[0].legend()
    fig.savefig(directory / "scaling.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-repeats", type=int, default=1)
    parser.add_argument("--expect-full", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.min_repeats < 1:
        parser.error("--min-repeats must be positive")
    try:
        signature, rows = load(args.inputs, args.min_repeats, args.expect_full)
        write_report(args.out, signature, rows)
        if args.plot:
            plot(args.out, rows)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {len(rows)} configurations to {args.out}")


if __name__ == "__main__":
    main()
