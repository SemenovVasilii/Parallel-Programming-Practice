#!/usr/bin/env python3
"""Cross-check complete grids against independent scalar and linear-system references."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATIONS = ("c-pthreads", "c-openmp", "c-mpi", "python-mpi")


def problem(n, case):
    t = np.linspace(0.0, 1.0, n + 2)
    x, y = np.meshgrid(t, t)
    if case == "quadratic":
        return 1 + x + 2 * y + x**2 + y**2, np.full((n, n), -4.0)
    if case == "sine":
        exact = np.sin(np.pi * x) * np.sin(np.pi * y)
        return exact, (2.0 * np.pi**2) * exact[1:-1, 1:-1]
    return np.zeros_like(x), np.zeros((n, n))


def boundary_grid(exact, case):
    grid = np.zeros_like(exact)
    if case == "quadratic":
        grid[0], grid[-1] = exact[0], exact[-1]
        grid[:, 0], grid[:, -1] = exact[:, 0], exact[:, -1]
    return grid


def scalar_jacobi(n, case, iterations):
    exact, f = problem(n, case)
    grid = boundary_grid(exact, case)
    for _ in range(iterations):
        previous = grid.copy()
        for row in range(1, n + 1):
            for col in range(1, n + 1):
                grid[row, col] = (
                    previous[row - 1, col] + previous[row + 1, col]
                    + previous[row, col - 1] + previous[row, col + 1]
                    + f[row - 1, col - 1] / (n + 1)**2
                ) / 4
    return grid


def direct_solution(n, case):
    exact, f = problem(n, case)
    grid = boundary_grid(exact, case)
    matrix = np.zeros((n * n, n * n))
    rhs = (f / (n + 1)**2).ravel().copy()
    for row in range(n):
        for col in range(n):
            k = row * n + col
            matrix[k, k] = 4
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r, c = row + dr, col + dc
                if 0 <= r < n and 0 <= c < n:
                    matrix[k, r * n + c] = -1
                else:
                    rhs[k] += grid[r + 1, c + 1]
    grid[1:-1, 1:-1] = np.linalg.solve(matrix, rhs).reshape((n, n))
    return grid


def launch(impl, workers, *args, check=True):
    command = ["bash", "scripts/launch.sh", impl, str(workers), *map(str, args)]
    run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=180)
    if check and run.returncode != 0:
        raise AssertionError(f"{command} failed ({run.returncode})\n{run.stdout}\n{run.stderr}")
    return run


def verify_run(impl, workers, case, n, steps, path, tolerance=None, expected_state=None):
    args = ["--n", n, "--case", case, "--iters", steps, "--output", path]
    if tolerance is not None:
        args += ["--tol", tolerance]
    outcome = launch(impl, workers, *args)
    stats = json.loads(outcome.stdout)
    assert (stats["implementation"], stats["workers"], stats["n"], stats["case"]) == (impl, workers, n, case)
    assert stats["state"] == (expected_state or ("converged" if tolerance else "fixed")), stats
    assert math.isfinite(stats["seconds"]) and stats["seconds"] > 0
    assert 1 <= stats["iterations"] <= steps
    if tolerance is None or expected_state == "iteration_limit":
        assert stats["iterations"] == steps
    elif case == "zero":
        assert stats["iterations"] == 1
    else:
        assert stats["iterations"] < steps and stats["update_inf"] <= tolerance

    grid = np.loadtxt(path)
    assert grid.shape == (n + 2, n + 2)
    exact, f = problem(n, case)
    boundaries = boundary_grid(exact, case)
    np.testing.assert_allclose(grid[[0, -1]], boundaries[[0, -1]], rtol=0, atol=2e-14)
    np.testing.assert_allclose(grid[:, [0, -1]], boundaries[:, [0, -1]], rtol=0, atol=2e-14)
    interior = grid[1:-1, 1:-1]
    residual = (4 * interior - grid[:-2, 1:-1] - grid[2:, 1:-1]
                - grid[1:-1, :-2] - grid[1:-1, 2:]) * (n + 1)**2 - f
    np.testing.assert_allclose(stats["residual_inf"], np.max(np.abs(residual)), rtol=1e-12, atol=5e-12)
    np.testing.assert_allclose(stats["error_inf"], np.max(np.abs(interior - exact[1:-1, 1:-1])),
                               rtol=1e-12, atol=2e-14)
    if stats["state"] == "converged":
        assert stats["residual_inf"] <= 4 * (n + 1)**2 * tolerance + 5e-12
        np.testing.assert_allclose(grid, direct_solution(n, case), rtol=1e-11, atol=2e-10)
        if case == "quadratic":
            np.testing.assert_allclose(grid, exact, rtol=1e-11, atol=2e-10)
    else:
        np.testing.assert_allclose(grid, scalar_jacobi(n, case, steps), rtol=1e-12, atol=2e-14)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", action="append", choices=IMPLEMENTATIONS)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "grid.txt"
        for impl in args.impl or IMPLEMENTATIONS:
            verify_run(impl, 1, "sine", 1, 1, output)
            verify_run(impl, 3, "quadratic", 3, 2, output)
            verify_run(impl, 3, "quadratic", 7, 17, output)
            verify_run(impl, 4, "sine", 9, 4, output)
            verify_run(impl, 3, "quadratic", 7, 3000, output, 1e-12)
            verify_run(impl, 4, "sine", 9, 3000, output, 1e-12)
            verify_run(impl, 2, "zero", 3, 10, output, 1e-12)
            verify_run(impl, 2, "sine", 5, 2, output, 1e-14, "iteration_limit")
            for workers, options in ((2, ["--n", "1"]), (1, ["--tol", "nan"])):
                outcome = launch(impl, workers, *options, check=False)
                assert outcome.returncode != 0 and not outcome.stdout.strip(), outcome
            print(f"PASS {impl}: 8 численных тестов, 2 проверки ошибочных параметров", flush=True)
    e7 = np.max(np.abs(direct_solution(7, "sine") - problem(7, "sine")[0]))
    e15 = np.max(np.abs(direct_solution(15, "sine") - problem(15, "sine")[0]))
    assert 3.9 < e7 / e15 < 4.2, (e7, e15)
    print(f"PASS второй порядок: E(h)={e7:.6e}, E(h/2)={e15:.6e}, E(h)/E(h/2)={e7/e15:.4f}")


if __name__ == "__main__":
    main()
