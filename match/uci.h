// UCI front end shared by the serial and parallel match engines.
//
// It is included *after* the engine's own main.cpp, so it can use the
// engine's board, move generation and search_root() as they are. Nothing in
// the engine is changed: the only thing added here is the protocol and a
// clock, so the engine that plays games is exactly the engine that was
// benchmarked.
//
// Time control is iterative deepening on top of the unchanged fixed-depth
// search_root(): search depth 1, 2, 3, ... and start the next depth only if
// it is predicted to finish inside this move's time budget. search_root()
// cannot be stopped part-way (that would mean changing it), so the
// prediction is deliberately cautious.
//
// Define UCI_PARALLEL before including this file for the MPI + OpenMP engine.
// Then rank 0 talks to the GUI and broadcasts every input line, and every
// rank joins each search_root() call.

#pragma once

#include <chrono>
#include <cmath>
#include <string>
#include <sstream>
#include <vector>

#ifndef UCI_ENGINE_NAME
#define UCI_ENGINE_NAME "chess_engine"
#endif

static double uci_now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static bool uci_is_root() {
#ifdef UCI_PARALLEL
    return rank == 0;
#else
    return true;
#endif
}

// Only rank 0 writes. Every line is flushed: the GUI reads through a pipe,
// and an unflushed "bestmove" would look like the engine hanging.
#define UCI_OUT(...) do { if (uci_is_root()) { printf(__VA_ARGS__); fflush(stdout); } } while (0)

// Reads one command line. In the parallel engine rank 0 reads it and
// broadcasts it, so every rank sees the same commands in the same order.
static bool uci_read_line(std::string &line) {
    static char buf[1 << 16];
    int ok = 1;
    if (uci_is_root()) {
        ok = fgets(buf, sizeof buf, stdin) != nullptr;
        if (ok) buf[strcspn(buf, "\r\n")] = '\0';
        else buf[0] = '\0';
    }
#ifdef UCI_PARALLEL
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int len = ok ? (int)strlen(buf) + 1 : 1;
    MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(buf, len, MPI_CHAR, 0, MPI_COMM_WORLD);
#endif
    line = buf;
    return ok;
}

// rank 0 decides, everyone follows (all ranks must make the same number of
// search_root() calls, since it contains collectives).
static bool uci_agree(bool decision) {
#ifdef UCI_PARALLEL
    int d = decision;
    MPI_Bcast(&d, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return d;
#else
    return decision;
#endif
}

static bool uci_apply_move(Board &b, const std::string &text) {
    MoveList legal;
    generate_legal(b, legal);
    char s[6];
    for (int i = 0; i < legal.count; i++) {
        move_str(legal.moves[i], s);
        if (text == s) { make_move(b, legal.moves[i]); return true; }
    }
    return false;
}

// position startpos [moves ...]  |  position fen <fen> [moves ...]
static void uci_position(Board &b, std::istringstream &in) {
    std::string token, fen;
    in >> token;
    if (token == "startpos") {
        fen = START_FEN;
        in >> token;                         // "moves", if present
    } else if (token == "fen") {
        while (in >> token && token != "moves") fen += token + " ";
    } else {
        return;
    }
    parse_fen(b, fen.c_str());
    if (token != "moves") return;
    while (in >> token) {
        if (!uci_apply_move(b, token)) {
            UCI_OUT("info string illegal move in position command: %s\n", token.c_str());
            return;
        }
    }
}

static void uci_score(char *out, size_t n, int score) {
    if (std::abs(score) >= MATE - 1000) {
        int plies = MATE - std::abs(score);
        int moves = (plies + 1) / 2;
        snprintf(out, n, "mate %d", score > 0 ? moves : -moves);
    } else {
        snprintf(out, n, "cp %d", score);
    }
}

struct GoLimits {
    int wtime = -1, btime = -1, winc = 0, binc = 0, movestogo = 0;
    int movetime = -1, depth = -1;
    bool infinite = false;
};

// Seconds this move may use (soft limit), or -1 for no time limit.
static double uci_budget(const Board &b, const GoLimits &g) {
    const double overhead = 0.03;            // GUI / pipe / mpirun latency
    if (g.movetime >= 0) return std::max(0.005, g.movetime / 1000.0 - overhead);
    int mytime = b.side == WHITE ? g.wtime : g.btime;
    int myinc  = b.side == WHITE ? g.winc  : g.binc;
    if (mytime < 0) return -1;
    double t = mytime / 1000.0, inc = myinc / 1000.0;
    int moves_left = g.movestogo > 0 ? g.movestogo + 1 : 30;
    double alloc = t / moves_left + 0.75 * inc;
    alloc = std::min(alloc, t / 5);          // never bet a big slice of the clock on one move
    return std::max(0.005, alloc - overhead);
}

static void uci_go(const Board &b, std::istringstream &in) {
    GoLimits g;
    std::string token;
    while (in >> token) {
        if      (token == "wtime")     in >> g.wtime;
        else if (token == "btime")     in >> g.btime;
        else if (token == "winc")      in >> g.winc;
        else if (token == "binc")      in >> g.binc;
        else if (token == "movestogo") in >> g.movestogo;
        else if (token == "movetime")  in >> g.movetime;
        else if (token == "depth")     in >> g.depth;
        else if (token == "infinite")  g.infinite = true;
    }

    MoveList legal;
    generate_legal(b, legal);
    if (legal.count == 0) { UCI_OUT("bestmove 0000\n"); return; }

    double budget = uci_budget(b, g);
    int max_depth = g.depth > 0 ? g.depth : 64;
    if (budget < 0 && g.depth <= 0) max_depth = g.infinite ? 64 : 6;   // no limits given
    if (legal.count == 1 && budget >= 0) max_depth = 1;                // forced move: answer at once

    double start = uci_now(), prev_iter = 0, prev_ratio = 0;
    U64 total_nodes = 0;
    Move best = legal.moves[0];

    for (int depth = 1; depth <= max_depth; depth++) {
        double t0 = uci_now();
        SearchResult r = search_root(b, depth);
        double iter = uci_now() - t0, elapsed = uci_now() - start;
        total_nodes += r.nodes;
        best = r.best;

        char score[32], move[6];
        uci_score(score, sizeof score, r.score);
        move_str(r.best, move);
        UCI_OUT("info depth %d score %s nodes %llu time %d nps %llu pv %s\n", depth, score,
                (unsigned long long)total_nodes, (int)(elapsed * 1000),
                (unsigned long long)(elapsed > 0 ? total_nodes / elapsed : 0), move);

        bool more = depth < max_depth;
        if (std::abs(r.score) >= MATE - 1000) more = false;   // mate found: deeper won't change it
        if (more && budget >= 0 && iter > 0.001) {
            // Predict the next depth from how much the last iterations grew.
            // Alpha-beta without a transposition table grows by a factor that
            // alternates between odd and even depths, so take the larger of
            // the last two growth factors.
            double ratio = prev_iter > 0.0005 ? iter / prev_iter : 8;
            double growth = std::min(30.0, std::max({3.0, ratio, prev_ratio}));
            if (elapsed + iter * growth > budget) more = false;
            prev_ratio = ratio;
        }
        prev_iter = iter;
        if (!uci_agree(more)) break;
    }

    char move[6];
    move_str(best, move);
    UCI_OUT("bestmove %s\n", move);
}

static void uci_loop() {
    Board board;
    parse_fen(board, START_FEN);
    std::string line;
    while (uci_read_line(line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "uci") {
            UCI_OUT("id name %s\nid author Joshua D\n", UCI_ENGINE_NAME);
#ifdef UCI_PARALLEL
            UCI_OUT("option name Threads type spin default %d min 1 max 256\n", omp_get_max_threads());
#endif
            UCI_OUT("uciok\n");
        } else if (cmd == "isready") {
            UCI_OUT("readyok\n");
        } else if (cmd == "ucinewgame") {
            parse_fen(board, START_FEN);
        } else if (cmd == "position") {
            uci_position(board, in);
        } else if (cmd == "go") {
            uci_go(board, in);
        } else if (cmd == "setoption") {
#ifdef UCI_PARALLEL
            // setoption name Threads value N  (threads per MPI rank)
            std::string tok, name, value;
            while (in >> tok) {
                if (tok == "name") in >> name;
                else if (tok == "value") in >> value;
            }
            if (name == "Threads" && !value.empty()) omp_set_num_threads(std::max(1, atoi(value.c_str())));
#endif
        } else if (cmd == "d") {             // debugging aid: show the board
            if (uci_is_root()) { print_board(board); fflush(stdout); }
        } else if (cmd == "quit") {
            break;
        }
        // "stop" and "ponderhit" are ignored: every search is synchronous.
    }
}
