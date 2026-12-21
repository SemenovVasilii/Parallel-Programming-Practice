#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 2 || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 c-pthreads|c-openmp|c-mpi|python-mpi WORKERS [solver options]" >&2
    exit 2
fi
implementation=$1
workers=$2
shift 2

case "$implementation" in
    c-pthreads) command=(./build/poisson_pthreads --threads "$workers"); kind=threads ;;
    c-openmp) command=(./build/poisson_openmp --threads "$workers"); kind=threads ;;
    c-mpi) command=(./build/poisson_mpi); kind=mpi ;;
    python-mpi) command=("${PYTHON:-python3}" -m mpi4py src/poisson_mpi.py); kind=mpi ;;
    *) echo "Unknown implementation: $implementation" >&2; exit 2 ;;
esac

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    if [[ $kind == threads ]]; then
        export POISSON_PIN_THREADS=1 OMP_PLACES=threads OMP_PROC_BIND=close
        exec srun --nodes=1 --ntasks=1 --cpus-per-task="$workers" \
            --cpu-bind=threads --kill-on-bad-exit=1 "${command[@]}" "$@"
    fi
    ranks_per_node=${RANKS_PER_NODE:-56}
    if [[ ! $ranks_per_node =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid RANKS_PER_NODE: $ranks_per_node" >&2
        exit 2
    fi
    nodes=$(( (workers + ranks_per_node - 1) / ranks_per_node ))
    if [[ ${MPI_TYPE:-pmix} == mpirun ]]; then
        if (( workers > SLURM_NTASKS || nodes > SLURM_JOB_NUM_NODES )); then
            echo "Requested MPI size exceeds Slurm allocation" >&2
            exit 2
        fi
        exec mpirun -np "$workers" --use-hwthread-cpus --map-by slot --bind-to hwthread "${command[@]}" "$@"
    fi
    max_on_node=$(( (workers + nodes - 1) / nodes ))
    exec srun --exact --nodes="$nodes" --ntasks="$workers" --ntasks-per-node="$max_on_node" \
        --cpus-per-task=1 --distribution=block:cyclic --cpu-bind=threads \
        --mpi="${MPI_TYPE:-pmix}" --kill-on-bad-exit=1 "${command[@]}" "$@"
fi

if [[ $kind == threads ]]; then
    exec "${command[@]}" "$@"
fi
read -r -a mpi_launcher <<< "${MPIEXEC:-mpiexec}"
exec "${mpi_launcher[@]}" -n "$workers" "${command[@]}" "$@"
