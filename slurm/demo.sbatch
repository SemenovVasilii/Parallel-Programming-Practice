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
make -B -j4
echo "Job ${SLURM_JOB_ID}; CPU allocation: ${SLURM_JOB_CPUS_PER_NODE}"
bash scripts/demo.sh "runs/demo-$SLURM_JOB_ID"
