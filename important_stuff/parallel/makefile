# Parallel build: MPI (mpicxx) + OpenMP (-fopenmp).
CXX      = mpicxx
# OMPI_SKIP_MPICXX: we only use the C API; skips Open MPI's old C++ header, which warns.
CXXFLAGS = -O2 -Wall -Wextra -std=c++17 -fopenmp -DOMPI_SKIP_MPICXX

chess_parallel: main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f chess_parallel

.PHONY: clean
