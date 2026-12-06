#include "common.h"
#include <omp.h>
#include <stdio.h>

int main(int argc, char **argv)
{
    Options options;
    int parsed = parse_options(argc, argv, 1, &options);
    if (parsed) {
        if (parsed < 0) fprintf(stderr, "Invalid options; see --help\n");
        return parsed < 0 ? 2 : 0;
    }
    Grid grid;
    if (!grid_create(&grid, &options, 1, options.n)) {
        fprintf(stderr, "Could not allocate grid\n");
        return 1;
    }

    omp_set_dynamic(0);
    int workers = 0, steps = 0, stop = 0;
    double maximum = 0.0, update = 0.0;
    double start = omp_get_wtime();

    #pragma omp parallel num_threads(options.threads) default(none) \
        shared(grid, options, workers, steps, stop, maximum, update)
    {
        #pragma omp single nowait
        workers = omp_get_num_threads();

        for (int step = 0; step < options.iterations; ++step) {
            int last = step + 1 == options.iterations;
            if (options.tolerance > 0.0 || last) {
                #pragma omp for schedule(static) reduction(max:maximum)
                for (int row = 1; row <= grid.n; ++row) {
                    double local = sweep(&grid, step % 2, row, row + 1, 1);
                    if (local > maximum) maximum = local;
                }
                #pragma omp single
                {
                    update = maximum;
                    maximum = 0.0;
                    steps = step + 1;
                    stop = last || update <= options.tolerance;
                }
                if (stop)
                    break;
            } else {
                #pragma omp for schedule(static)
                for (int row = 1; row <= grid.n; ++row)
                    sweep(&grid, step % 2, row, row + 1, 0);
            }
        }
    }

    Result result = {.seconds = omp_get_wtime() - start, .iterations = steps, .update = update};
    if (workers != options.threads) {
        fprintf(stderr, "OpenMP started %d threads, requested %d\n", workers, options.threads);
        grid_free(&grid);
        return 1;
    }
    int parity = steps % 2;
    grid_metrics(&grid, options.problem, parity, &result.residual, &result.error);
    int ok = !options.output || write_grid(options.output, grid.u[parity], grid.stride);
    if (ok)
        print_result("c-openmp", &options, workers, &result);
    grid_free(&grid);
    return ok ? 0 : 1;
}
