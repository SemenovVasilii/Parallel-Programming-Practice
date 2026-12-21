#!/usr/bin/env bash
if [[ -f ./hpc-env.sh ]]; then
    source ./hpc-env.sh
fi
export PYTHON="${PYTHON:-python3}" MPI_TYPE="${MPI_TYPE:-pmix}" RANKS_PER_NODE="${RANKS_PER_NODE:-56}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
