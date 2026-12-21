#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:?Specify an output directory}
mkdir -p "$output"

for impl in c-pthreads c-mpi python-mpi c-openmp; do
    command=(bash scripts/launch.sh "$impl" 4 --case quadratic --n 15 --iters 5000 --tol 1e-10
             --output "$output/$impl.txt")
    printf '+ %s\n' "${command[*]}"
    "${command[@]}" | tee "$output/$impl.json"
done

"${PYTHON:-python3}" - "$output" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np

directory = Path(sys.argv[1])
axis = np.linspace(0, 1, 17)
x, y = np.meshgrid(axis, axis)
expected = 1 + x + 2*y + x*x + y*y
for name in ("c-pthreads", "c-mpi", "python-mpi", "c-openmp"):
    result = json.loads((directory / (name + ".json")).read_text())
    if (result["implementation"], result["workers"], result["state"]) != (name, 4, "converged"):
        sys.exit(f"Invalid run: {result}")
    np.testing.assert_allclose(np.loadtxt(directory / (name + ".txt")), expected, rtol=0, atol=1e-8)
print("PASS: all four grids agree with the exact solution within 1e-8")
PY

export TMPDIR="$(cd "$output" && pwd)"
echo "+ make test"
make test PYTHON="${PYTHON:-python3}" | tee "$output/tests.out"
