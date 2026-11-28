# UCI builds of the serial and parallel engines, for matches against each
# other and against other engines. The engines' own sources are included
# unchanged, so these rebuild whenever ../main.cpp or ../parallel/main.cpp change.
CXXFLAGS = -O2 -Wall -Wextra -std=c++17

all: chess_uci chess_uci_parallel

chess_uci: uci_serial.cpp uci.h ../main.cpp
	g++ $(CXXFLAGS) -o $@ $<

chess_uci_parallel: uci_parallel.cpp uci.h ../parallel/main.cpp
	mpicxx $(CXXFLAGS) -fopenmp -DOMPI_SKIP_MPICXX -o $@ $<

clean:
	rm -f chess_uci chess_uci_parallel

.PHONY: all clean
