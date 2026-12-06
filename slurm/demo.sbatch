#!/usr/bin/env bash
#SBATCH --job-name=poisson-demo
#SBATCH --output=runs/slurm/demo-%j.out
#SBATCH --error=runs/slurm/demo-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source slurm/setup.sh
make -j4
echo "Job ${SLURM_JOB_ID}; CPU allocation: ${SLURM_JOB_CPUS_PER_NODE}"
for impl in c-pthreads c-openmp c-mpi python-mpi; do
    echo "+ bash scripts/launch.sh $impl 4 --case quadratic --n 15 --iters 5000 --tol 1e-10"
    bash scripts/launch.sh "$impl" 4 --case quadratic --n 15 --iters 5000 --tol 1e-10
done
echo "+ make test"
make test PYTHON="$PYTHON"
