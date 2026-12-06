#define _GNU_SOURCE
#include "common.h"
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    Grid *grid;
    const Options *options;
    pthread_barrier_t barrier;
    double *updates;
    double update;
    int iterations;
} Team;

typedef struct {
    Team *team;
    int rank, first, rows;
} Worker;

static void *solve(void *argument)
{
    Worker *worker = argument;
    Team *team = worker->team;
    const Options *o = team->options;

    for (int step = 0; step < o->iterations; ++step) {
        int last = step + 1 == o->iterations;
        int measure = o->tolerance > 0.0 || last;
        double update = sweep(team->grid, step % 2, worker->first, worker->first + worker->rows, measure);
        if (measure)
            team->updates[worker->rank] = update;
        if (last)
            break;
        pthread_barrier_wait(&team->barrier);
        if (o->tolerance > 0.0) {
            if (worker->rank == 0) {
                team->update = 0.0;
                for (int i = 0; i < o->threads; ++i)
                    if (team->updates[i] > team->update) team->update = team->updates[i];
                team->iterations = step + 1;
            }
            pthread_barrier_wait(&team->barrier);
            // Each worker reads the shared maximum before it can publish its next update.
            // The next reduction cannot run until all workers arrive at the next barrier.
            if (team->update <= o->tolerance)
                return NULL;
        }
    }
    return NULL;
}

static void fail_pthread(const char *operation, int status)
{
    if (status) {
        fprintf(stderr, "%s: %s\n", operation, strerror(status));
        exit(EXIT_FAILURE);
    }
}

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
    int workers = options.threads;
    pthread_t *threads = calloc((size_t)workers, sizeof(*threads));
    Worker *arguments = calloc((size_t)workers, sizeof(*arguments));
    double *updates = calloc((size_t)workers, sizeof(*updates));
    if (!threads || !arguments || !updates) {
        fprintf(stderr, "Could not allocate worker data\n");
        return 1;
    }
    Team team = {.grid = &grid, .options = &options, .updates = updates};
    fail_pthread("pthread_barrier_init", pthread_barrier_init(&team.barrier, NULL, (unsigned)workers));

    const char *pin_setting = getenv("POISSON_PIN_THREADS");
    int pin = pin_setting && strcmp(pin_setting, "1") == 0;
    cpu_set_t allowed;
    if (pin && (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 || CPU_COUNT(&allowed) < workers)) {
        fprintf(stderr, "CPU affinity mask has fewer CPUs than requested or could not be read\n");
        return 1;
    }
    pthread_attr_t attributes;
    fail_pthread("pthread_attr_init", pthread_attr_init(&attributes));
    int cpu = 0;
    double start = monotonic_seconds();
    for (int i = 0; i < workers; ++i) {
        arguments[i] = (Worker){.team = &team, .rank = i};
        split_rows(options.n, workers, i, &arguments[i].first, &arguments[i].rows);
        if (pin) {
            while (!CPU_ISSET(cpu, &allowed))
                ++cpu;
            cpu_set_t selected;
            CPU_ZERO(&selected);
            CPU_SET(cpu++, &selected);
            fail_pthread("pthread_attr_setaffinity_np",
                         pthread_attr_setaffinity_np(&attributes, sizeof(selected), &selected));
        }
        fail_pthread("pthread_create", pthread_create(&threads[i], &attributes, solve, &arguments[i]));
    }
    for (int i = 0; i < workers; ++i)
        fail_pthread("pthread_join", pthread_join(threads[i], NULL));
    double elapsed = monotonic_seconds() - start;
    pthread_attr_destroy(&attributes);
    pthread_barrier_destroy(&team.barrier);

    Result result = {
        .seconds = elapsed,
        .iterations = team.iterations && team.update <= options.tolerance ? team.iterations : options.iterations,
    };
    for (int i = 0; i < workers; ++i)
        if (updates[i] > result.update) result.update = updates[i];
    int parity = result.iterations % 2;
    grid_metrics(&grid, options.problem, parity, &result.residual, &result.error);
    int ok = !options.output || write_grid(options.output, grid.u[parity], grid.stride);
    if (ok)
        print_result("c-pthreads", &options, workers, &result);
    free(updates);
    free(arguments);
    free(threads);
    grid_free(&grid);
    return ok ? 0 : 1;
}
