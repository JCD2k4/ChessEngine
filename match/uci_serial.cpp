// Serial engine (../main.cpp) with a UCI front end, for playing matches.
// ../main.cpp is included unchanged; its own main() is renamed out of the way.
#define main engine_cli_main
#include "../main.cpp"
#undef main

#define UCI_ENGINE_NAME "chess_engine serial"
#include "uci.h"

int main() {
    init_tables();
    uci_loop();
    return 0;
}
