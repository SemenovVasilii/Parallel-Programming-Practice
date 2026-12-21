#include "common.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void exchange(const Grid *g, int parity, int above, int below)
{
    int w = g->stride;
    double *u = g->u[parity];
    MPI_Sendrecv(u + w, w, MPI_DOUBLE, above, 0,
                 u + (size_t)(g->rows + 1) * (size_t)w, w, MPI_DOUBLE, below, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(u + (size_t)g->rows * (size_t)w, w, MPI_DOUBLE, below, 1,
                 u, w, MPI_DOUBLE, above, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

static void abort_memory(int rank)
{
    fprintf(stderr, "Rank %d could not allocate grid or output buffer\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static int gather_output(const Options *o, const Grid *g, int parity, int workers, int rank)
{
    int start = rank == 0 ? 0 : 1;
    int local_rows = g->rows + (rank == 0) + (rank + 1 == workers);
    int w = g->stride;
    int *counts = NULL, *offsets = NULL;
    double *output = NULL;
    if (rank == 0) {
        counts = malloc((size_t)workers * sizeof(*counts));
        offsets = malloc((size_t)workers * sizeof(*offsets));
        output = malloc((size_t)w * (size_t)w * sizeof(*output));
        if (!counts || !offsets || !output)
            abort_memory(rank);
        int offset = 0;
        for (int i = 0; i < workers; ++i) {
            int first, rows;
            split_rows(o->n, workers, i, &first, &rows);
            counts[i] = (rows + (i == 0) + (i + 1 == workers)) * w;
            offsets[i] = offset;
            offset += counts[i];
        }
    }
    MPI_Gatherv(g->u[parity] + (size_t)start * (size_t)w, local_rows * w, MPI_DOUBLE,
                output, counts, offsets, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    int ok = 1;
    if (rank == 0)
        ok = write_grid(o->output, output, w);
    free(output);
    free(offsets);
    free(counts);
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return ok;
}

static int solve(Options options, int rank, int workers)
{
    int first, rows;
    split_rows(options.n, workers, rank, &first, &rows);
    Grid grid;
    if (!grid_create(&grid, &options, first, rows))
        abort_memory(rank);
    int above = rank == 0 ? MPI_PROC_NULL : rank - 1;
    int below = rank + 1 == workers ? MPI_PROC_NULL : rank + 1;

    double update = 0.0;
    int steps = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    for (int step = 0; step < options.iterations; ++step) {
        exchange(&grid, step % 2, above, below);
        steps = step + 1;
        int measure = options.tolerance > 0.0 || steps == options.iterations;
        double local = sweep(&grid, step % 2, 1, rows + 1, measure);
        if (measure)
            MPI_Allreduce(&local, &update, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (options.tolerance > 0.0 && update <= options.tolerance)
            break;
    }

    double elapsed = MPI_Wtime() - start;
    Result result = {.iterations = steps, .update = update};
    MPI_Reduce(&elapsed, &result.seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    int parity = steps % 2;
    exchange(&grid, parity, above, below);
    double local[2], metrics[2];
    grid_metrics(&grid, options.problem, parity, &local[0], &local[1]);
    MPI_Reduce(local, metrics, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    int ok = !options.output || gather_output(&options, &grid, parity, workers, rank);
    if (rank == 0 && ok) {
        result.residual = metrics[0];
        result.error = metrics[1];
        print_result("c-mpi", &options, workers, &result);
    }
    grid_free(&grid);
    return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, workers;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &workers);
    Options options;
    int parsed = 0;
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        if (rank == 0) parse_options(argc, argv, 0, &options);
        MPI_Finalize();
        return 0;
    }
    parsed = parse_options(argc, argv, 0, &options);
    if (parsed || workers > options.n) {
        if (rank == 0 && parsed < 0) fprintf(stderr, "Invalid options; see --help\n");
        if (rank == 0 && !parsed) fprintf(stderr, "MPI ranks must not exceed n\n");
        MPI_Finalize();
        return parsed == 1 ? 0 : 2;
    }

    const char *value = getenv("POISSON_MPI_RUNS");
    char *end = NULL;
    long runs = value ? strtol(value, &end, 10) : 1;
    int status = 0;
    if ((value && *end) || runs < 1 || runs > 100 || (runs > 1 && options.output)) {
        if (rank == 0) fprintf(stderr, "Invalid MPI batch size or output path\n");
        status = 2;
    }
    for (long i = 0; i < runs && !status; ++i)
        status = solve(options, rank, workers);
    MPI_Finalize();
    return status;
}
