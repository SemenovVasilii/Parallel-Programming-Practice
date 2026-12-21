module load compiler/gcc/11 mpi/openmpi/4.1.6/gcc/11 python/3.9
export PYTHON=python3 MPI_TYPE=mpirun RANKS_PER_NODE=56
export PYTHONIOENCODING=utf-8
export OMPI_MCA_btl=self,vader,tcp
