#!/usr/bin/env bash
#SBATCH --job-name=poisson-bench
#SBATCH --output=runs/slurm/bench-%j.out
#SBATCH --error=runs/slurm/bench-%j.err
#SBATCH --time=02:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
impl=${1:?Pass an implementation}
shift
case "$impl" in
    c-pthreads|c-openmp|c-mpi|python-mpi) ;;
    *) echo "Unknown implementation: $impl" >&2; exit 2 ;;
esac
source slurm/setup.sh
mkdir -p runs/raw runs/metadata
{
    date -u +%FT%TZ
    printf 'Job=%s partition=%s nodes=%s CPUs=%s ranks_per_node=%s mpi_type=%s\n' \
        "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$SLURM_JOB_NUM_NODES" \
        "$SLURM_JOB_CPUS_PER_NODE" "$RANKS_PER_NODE" "$MPI_TYPE"
    git rev-parse HEAD 2>/dev/null || true
    "${CC:-cc}" --version | sed -n '1p'
    mpicc -show
    "$PYTHON" --version
    "$PYTHON" -c 'from mpi4py import MPI; import mpi4py, numpy; print(numpy.__version__, mpi4py.__version__, MPI.Get_library_version())'
    if type module >/dev/null 2>&1; then module list 2>&1; fi
    lscpu | awk '/^(Architecture:|Model name:|CPU\(s\):|Thread\(s\) per core:|Core\(s\) per socket:|Socket\(s\):)/'
} > "runs/metadata/$SLURM_JOB_ID.txt"
"$PYTHON" scripts/benchmark.py "$impl" --output "runs/raw/$impl-$SLURM_JOB_ID.csv" "$@"
