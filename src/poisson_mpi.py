import argparse
import json
import math
import os
import sys

import numpy as np
from mpi4py import MPI


def bounded_int(limit):
    def parse(value):
        number = int(value)
        if not 1 <= number <= limit:
            raise argparse.ArgumentTypeError(f"expected an integer from 1 to {limit}")
        return number
    return parse


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def options_for(comm):
    if comm.rank == 0:
        parser = argparse.ArgumentParser()
        parser.add_argument("--n", type=bounded_int(8190), default=64)
        parser.add_argument("--iters", type=bounded_int(100_000_000), default=1000)
        parser.add_argument("--tol", type=positive_float, default=0.0)
        parser.add_argument("--case", choices=("sine", "quadratic", "zero"), default="sine")
        parser.add_argument("--output")
        try:
            options = parser.parse_args()
            if comm.size > options.n:
                parser.error("MPI ranks must not exceed n")
            if options.output == "":
                parser.error("--output must be a nonempty path")
            command = (0, options)
        except SystemExit as error:
            command = (error.code, None)
    else:
        command = None
    status, options = comm.bcast(command, root=0)
    if options is None:
        raise SystemExit(status)
    return options


def split(n, workers, rank):
    base, extra = divmod(n, workers)
    return 1 + rank * base + min(rank, extra), base + (rank < extra)


def exchange(comm, current, above, below):
    comm.Sendrecv(current[1], above, 0, current[-1], below, 0)
    comm.Sendrecv(current[-2], below, 1, current[0], above, 1)


def make_grid(n, first, rows, problem):
    h = 1.0 / (n + 1)
    current = np.zeros((rows + 2, n + 2), dtype=np.float64)
    x = np.arange(n + 2, dtype=np.float64)[None, :] * h
    y = np.arange(first - 1, first + rows + 1, dtype=np.float64)[:, None] * h
    if problem == "quadratic":
        exact = 1.0 + x + 2.0 * y + x * x + y * y
        current[:, 0], current[:, -1] = exact[:, 0], exact[:, -1]
        if first == 1:
            current[0] = exact[0]
        if first + rows == n + 1:
            current[-1] = exact[-1]
        rhs = np.full((rows, n), -4.0 * h * h)
    elif problem == "sine":
        exact = np.sin(np.pi * x) * np.sin(np.pi * y)
        rhs = (h * h * 2.0 * np.pi * np.pi) * exact[1:-1, 1:-1]
    else:
        exact = np.zeros_like(current)
        rhs = np.zeros((rows, n))
    return current, current.copy(), rhs, exact[1:-1, 1:-1]


def write_grid(comm, n, current, path):
    start = 0 if comm.rank == 0 else 1
    end = current.shape[0] if comm.rank == comm.size - 1 else current.shape[0] - 1
    if comm.rank == 0:
        stride = n + 2
        counts = [
            (split(n, comm.size, rank)[1] + (rank == 0) + (rank == comm.size - 1)) * stride
            for rank in range(comm.size)
        ]
        offsets = [0, *np.cumsum(counts[:-1], dtype=np.int64).tolist()]
        output = np.empty((stride, stride), dtype=np.float64)
        receive = [output, counts, offsets, MPI.DOUBLE]
    else:
        receive = None
    comm.Gatherv(current[start:end], receive, root=0)
    ok = True
    if comm.rank == 0:
        try:
            np.savetxt(path, output, fmt="%.17g")
        except OSError as error:
            print(error, file=sys.stderr)
            ok = False
    return comm.bcast(ok, root=0)


def solve(comm, options):
    first, rows = split(options.n, comm.size, comm.rank)
    above = comm.rank - 1 if comm.rank > 0 else MPI.PROC_NULL
    below = comm.rank + 1 if comm.rank + 1 < comm.size else MPI.PROC_NULL
    current, other, rhs, exact = make_grid(options.n, first, rows, options.case)
    scratch = np.empty_like(rhs)
    local_update = np.empty(1, dtype=np.float64)
    global_update = np.empty_like(local_update)

    comm.Barrier()
    start = MPI.Wtime()
    for step in range(1, options.iters + 1):
        exchange(comm, current, above, below)
        interior = other[1:-1, 1:-1]
        np.add(current[:-2, 1:-1], current[2:, 1:-1], out=interior)
        interior += current[1:-1, :-2]
        interior += current[1:-1, 2:]
        interior += rhs
        interior *= 0.25
        measure = options.tol > 0 or step == options.iters
        if measure:
            np.subtract(interior, current[1:-1, 1:-1], out=scratch)
            np.abs(scratch, out=scratch)
            local_update[0] = scratch.max()
            comm.Allreduce(local_update, global_update, op=MPI.MAX)
        current, other = other, current
        if options.tol > 0 and global_update[0] <= options.tol:
            break
    elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX, root=0)

    exchange(comm, current, above, below)
    interior = current[1:-1, 1:-1]
    defect = 4.0 * interior - current[:-2, 1:-1] - current[2:, 1:-1]
    defect -= current[1:-1, :-2]
    defect -= current[1:-1, 2:]
    defect -= rhs
    local_metrics = np.array([
        np.abs(defect).max() * (options.n + 1) ** 2,
        np.abs(interior - exact).max(),
    ])
    metrics = np.empty_like(local_metrics)
    comm.Reduce(local_metrics, metrics, op=MPI.MAX, root=0)
    if options.output and not write_grid(comm, options.n, current, options.output):
        return 1
    if comm.rank == 0:
        state = "fixed"
        if options.tol > 0:
            state = "converged" if global_update[0] <= options.tol else "iteration_limit"
        print(json.dumps({
            "implementation": "python-mpi", "case": options.case, "n": options.n,
            "workers": comm.size, "iterations": step, "state": state,
            "update_inf": float(global_update[0]), "residual_inf": float(metrics[0]),
            "error_inf": float(metrics[1]), "seconds": elapsed,
        }, allow_nan=False))
    return 0


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    options = options_for(comm)
    runs = int(os.getenv("POISSON_MPI_RUNS", "1"))
    if not 1 <= runs <= 100 or (runs > 1 and options.output):
        sys.exit("Invalid MPI batch size or output path")
    for _ in range(runs):
        if solve(comm, options):
            sys.exit(1)
