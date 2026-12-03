# Portable Makefile for the OpenMP Fortran 90 Mukhanov-Sasaki solver.
# Override FC / CC if your environment uses prefixed compiler binaries, e.g.:
#   make FC=x86_64-conda-linux-gnu-gfortran CC=x86_64-conda-linux-gnu-gcc
# make predefines FC=f77 and CC=cc; replace those defaults, keep values set by the user.
ifeq ($(origin FC),default)
FC := $(shell command -v x86_64-conda-linux-gnu-gfortran || command -v gfortran)
endif
ifeq ($(origin CC),default)
CC := $(shell command -v x86_64-conda-linux-gnu-gcc || command -v gcc)
endif

OPT_FLAGS = -O3 -march=native -fopenmp -fopenmp-simd -ffast-math -funroll-loops
OMP_LDFLAGS = -fopenmp
MODULE = ms_solver_fort

.PHONY: all clean

all:
	FC='$(FC)' CC='$(CC)' LDFLAGS='$(OMP_LDFLAGS)' python -m numpy.f2py -c -m $(MODULE) ms_solver.f90 \
		--f90flags='$(OPT_FLAGS)' \
		--opt='-O3'

clean:
	rm -f $(MODULE)*.so $(MODULE)*.cpython*.so *.mod
