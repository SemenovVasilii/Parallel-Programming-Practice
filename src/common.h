#ifndef POISSON_COMMON_H
#define POISSON_COMMON_H

#include <stddef.h>
#include <math.h>

typedef enum { SINE, QUADRATIC, ZERO } Problem;

typedef struct {
    int n, iterations, threads;
    double tolerance;
    Problem problem;
    const char *output;
} Options;

typedef struct {
    int n, rows, first, stride;
    double *u[2];
    double *rhs;
} Grid;

typedef struct {
    double update, residual, error, seconds;
    int iterations;
} Result;

int parse_options(int argc, char **argv, int shared, Options *options);
const char *problem_name(Problem problem);
void split_rows(int n, int parts, int rank, int *first, int *rows);
int grid_create(Grid *grid, const Options *options, int first, int rows);
void grid_free(Grid *grid);
void grid_metrics(const Grid *grid, Problem problem, int parity, double *residual, double *error);
int write_grid(const char *path, const double *values, int stride);
void print_result(const char *implementation, const Options *options, int workers, const Result *result);
double monotonic_seconds(void);

static inline double sweep(const Grid *grid, int parity, int begin, int end, int measure)
{
    const double *restrict old = grid->u[parity];
    double *restrict next = grid->u[1 - parity];
    const double *restrict rhs = grid->rhs;
    const size_t w = (size_t)grid->stride;
    double maximum = 0.0;

    for (int row = begin; row < end; ++row) {
        for (int col = 1; col <= grid->n; ++col) {
            size_t k = (size_t)row * w + (size_t)col;
            double value = 0.25 * (old[k - w] + old[k + w] + old[k - 1] + old[k + 1] + rhs[k]);
            next[k] = value;
            if (measure) {
                double difference = fabs(value - old[k]);
                if (difference > maximum)
                    maximum = difference;
            }
        }
    }
    return maximum;
}

#endif
