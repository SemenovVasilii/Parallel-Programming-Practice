ifeq ($(origin CC),default)
CC = gcc
endif
MPICC ?= mpicc
PYTHON ?= python3
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
LDLIBS ?= -lm

.PHONY: all clean test
all: build/poisson_pthreads build/poisson_mpi build/poisson_openmp

build:
	mkdir -p $@

build/poisson_pthreads: src/pthreads.c src/common.c src/common.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -pthread $(LDFLAGS) src/pthreads.c src/common.c $(LDLIBS) -o $@

build/poisson_mpi: src/mpi.c src/common.c src/common.h | build
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) src/mpi.c src/common.c $(LDLIBS) -o $@

build/poisson_openmp: src/openmp.c src/common.c src/common.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) $(LDFLAGS) src/openmp.c src/common.c $(LDLIBS) -o $@

test: all
	$(PYTHON) tests/check.py

clean:
	rm -f build/poisson_pthreads build/poisson_mpi build/poisson_openmp
