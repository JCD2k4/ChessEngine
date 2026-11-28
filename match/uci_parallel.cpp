// Parallel engine (../parallel/main.cpp) with a UCI front end, for playing
// matches. ../parallel/main.cpp is included unchanged; its own main() is
// renamed out of the way. Threads per rank: the UCI "Threads" option or
// OMP_NUM_THREADS. Ranks: run it under mpirun (see run_match.sh).
#include <chrono>
#define main engine_cli_main
#include "../parallel/main.cpp"
#undef main

#define UCI_PARALLEL
#define UCI_ENGINE_NAME "chess_engine parallel"
#include "uci.h"

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    init_tables();
    uci_loop();
    MPI_Finalize();
    return 0;
}
