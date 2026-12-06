FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc make libopenmpi-dev openmpi-bin python3 python3-numpy python3-mpi4py \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /lab
ENV OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
