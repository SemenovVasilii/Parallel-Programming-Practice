#define _POSIX_C_SOURCE 200809L
#include "common.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const double pi = 3.14159265358979323846;

static int integer(const char *value, int limit, int *result)
{
    char *end;
    errno = 0;
    long number = strtol(value, &end, 10);
    if (errno || end == value || *end || number < 1 || number > limit)
        return 0;
    *result = (int)number;
    return 1;
}

int parse_options(int argc, char **argv, int shared, Options *o)
{
    *o = (Options){.n = 64, .iterations = 1000, .threads = 1, .problem = SINE};
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        printf("Usage: %s [--n 1..8190] [--iters 1..100000000] [--tol positive]\n"
               "       [--case sine|quadratic|zero] [--output FILE]%s\n",
               argv[0], shared ? " [--threads 1..8190]" : "");
        return 1;
    }

    for (int i = 1; i < argc; i += 2) {
        const char *name = argv[i];
        if (i + 1 >= argc)
            return -1;
        const char *value = argv[i + 1];
        if (strcmp(name, "--n") == 0) {
            if (!integer(value, 8190, &o->n)) return -1;
        } else if (strcmp(name, "--iters") == 0) {
            if (!integer(value, 100000000, &o->iterations)) return -1;
        } else if (shared && strcmp(name, "--threads") == 0) {
            if (!integer(value, 8190, &o->threads)) return -1;
        } else if (strcmp(name, "--tol") == 0) {
            char *end;
            errno = 0;
            o->tolerance = strtod(value, &end);
            if (errno || end == value || *end || !isfinite(o->tolerance) || o->tolerance <= 0.0)
                return -1;
        } else if (strcmp(name, "--case") == 0) {
            if (strcmp(value, "sine") == 0) o->problem = SINE;
            else if (strcmp(value, "quadratic") == 0) o->problem = QUADRATIC;
            else if (strcmp(value, "zero") == 0) o->problem = ZERO;
            else return -1;
        } else if (strcmp(name, "--output") == 0 && *value) {
            o->output = value;
        } else {
            return -1;
        }
    }
    return shared && o->threads > o->n ? -1 : 0;
}

const char *problem_name(Problem problem)
{
    switch (problem) {
        case SINE: return "sine";
        case QUADRATIC: return "quadratic";
        case ZERO: return "zero";
    }
    return "unknown";
}

static double exact(Problem problem, double x, double y)
{
    switch (problem) {
        case SINE: return sin(pi * x) * sin(pi * y);
        case QUADRATIC: return 1.0 + x + 2.0 * y + x * x + y * y;
        case ZERO: return 0.0;
    }
    return 0.0;
}

void split_rows(int n, int parts, int rank, int *first, int *rows)
{
    int extra = n % parts;
    *rows = n / parts + (rank < extra);
    *first = 1 + rank * (n / parts) + (rank < extra ? rank : extra);
}

int grid_create(Grid *g, const Options *o, int first, int rows)
{
    *g = (Grid){.n = o->n, .rows = rows, .first = first, .stride = o->n + 2};
    size_t count = (size_t)(rows + 2) * (size_t)g->stride;
    g->u[0] = calloc(count, sizeof(double));
    g->u[1] = calloc(count, sizeof(double));
    g->rhs = calloc(count, sizeof(double));
    if (!g->u[0] || !g->u[1] || !g->rhs) {
        grid_free(g);
        return 0;
    }
    double h = 1.0 / (g->n + 1);
    for (int r = 0; r <= rows + 1; ++r) {
        int global = first + r - 1;
        for (int j = 0; j < g->stride; ++j) {
            size_t k = (size_t)r * (size_t)g->stride + (size_t)j;
            int boundary = global == 0 || global == g->n + 1 || j == 0 || j == g->n + 1;
            if (boundary) {
                double value = o->problem == SINE ? 0.0 : exact(o->problem, j * h, global * h);
                g->u[0][k] = g->u[1][k] = value;
            } else if (r >= 1 && r <= rows) {
                if (o->problem == SINE)
                    g->rhs[k] = (h * h * 2.0 * pi * pi) * exact(SINE, j * h, global * h);
                else if (o->problem == QUADRATIC)
                    g->rhs[k] = -4.0 * h * h;
            }
        }
    }
    return 1;
}

void grid_free(Grid *g)
{
    free(g->u[0]);
    free(g->u[1]);
    free(g->rhs);
}

void grid_metrics(const Grid *g, Problem problem, int parity, double *residual, double *error)
{
    size_t w = (size_t)g->stride;
    const double *u = g->u[parity];
    double h = 1.0 / (g->n + 1);
    *residual = *error = 0.0;
    for (int r = 1; r <= g->rows; ++r) {
        for (int j = 1; j <= g->n; ++j) {
            size_t k = (size_t)r * w + (size_t)j;
            double defect = fabs(4.0 * u[k] - u[k - w] - u[k + w] - u[k - 1] - u[k + 1] - g->rhs[k]);
            double difference = fabs(u[k] - exact(problem, j * h, (g->first + r - 1) * h));
            if (defect > *residual) *residual = defect;
            if (difference > *error) *error = difference;
        }
    }
    *residual /= h * h;
}

int write_grid(const char *path, const double *u, int stride)
{
    FILE *file = fopen(path, "w");
    if (!file) {
        perror(path);
        return 0;
    }
    for (int r = 0; r < stride; ++r) {
        for (int j = 0; j < stride; ++j)
            fprintf(file, "%.17g%c", u[(size_t)r * (size_t)stride + (size_t)j], j + 1 == stride ? '\n' : ' ');
    }
    int failed = ferror(file);
    if (fclose(file) != 0 || failed) {
        fprintf(stderr, "Could not write %s\n", path);
        return 0;
    }
    return 1;
}

double monotonic_seconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
}

void print_result(const char *impl, const Options *o, int workers, const Result *r)
{
    const char *state = !o->tolerance ? "fixed" : (r->update <= o->tolerance ? "converged" : "iteration_limit");
    printf("{\"implementation\":\"%s\",\"case\":\"%s\",\"n\":%d,\"workers\":%d,"
           "\"iterations\":%d,\"state\":\"%s\",\"update_inf\":%.17g,\"residual_inf\":%.17g,"
           "\"error_inf\":%.17g,\"seconds\":%.12g}\n",
           impl, problem_name(o->problem), o->n, workers, r->iterations, state,
           r->update, r->residual, r->error, r->seconds);
}
