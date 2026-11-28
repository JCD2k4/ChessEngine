# Serial build. For OpenMP add -fopenmp to CXXFLAGS; for MPI set CXX = mpicxx.
CXX      = g++
CXXFLAGS = -O2 -Wall -Wextra -std=c++17

chess: main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f chess

.PHONY: clean
