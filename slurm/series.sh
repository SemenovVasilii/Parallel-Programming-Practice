#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/setup.sh
implementations=(c-pthreads c-openmp c-mpi python-mpi)

case ${1:-} in
    submit)
        partition=${2:?Specify the Slurm partition}
        if [[ ! $RANKS_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
            echo "Invalid RANKS_PER_NODE" >&2
            exit 2
        fi
        mkdir -p runs/slurm
        series=$(mktemp -d runs/series-XXXXXX)
        echo "Series: $series"
        nodes=$(( (112 + RANKS_PER_NODE - 1) / RANKS_PER_NODE ))
        for impl in "${implementations[@]}"; do
            resources=(-N 1 -n 1 -c 48)
            if [[ $impl == *-mpi ]]; then
                resources=(-N "$nodes" -n 112 -c 1 --ntasks-per-node="$RANKS_PER_NODE")
            fi
            id=$(sbatch --parsable -p "$partition" "${resources[@]}" slurm/benchmark.sbatch "$impl")
            id=${id%%;*}
            [[ $id =~ ^[0-9]+$ ]] || { echo "Unexpected job ID: $id" >&2; exit 1; }
            printf '%s %s\n' "$impl" "$id" | tee -a "$series/jobs.txt"
        done
        cp "$series/jobs.txt" runs/last-series.txt
        ;;
    report)
        manifest=${2:-runs/last-series.txt}
        files=()
        for impl in "${implementations[@]}"; do
            id=$(awk -v impl="$impl" '$1 == impl { print $2 }' "$manifest")
            [[ $id =~ ^[0-9]+$ ]] || { echo "Missing or invalid job ID for $impl" >&2; exit 1; }
            file="runs/raw/$impl-$id.csv"
            if [[ ! -f $file ]]; then
                echo "Missing $file. Check squeue and runs/slurm/bench-$id.err" >&2
                exit 1
            fi
            files+=("$file")
        done
        "$PYTHON" scripts/analyze.py "${files[@]}" --expect-full --min-repeats 3 --out runs/summary
        tail -n 4 runs/summary/summary.md
        ;;
    *)
        echo "Usage: bash slurm/series.sh submit PARTITION | report [jobs.txt]" >&2
        exit 2
        ;;
esac
