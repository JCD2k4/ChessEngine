// Simple serial chess engine: bitboard move generation, perft, and a
// fixed-depth alpha-beta search.
//
// There is no global mutable state. Boards are copied rather than
// made/unmade, and the lookup tables are read-only after init_tables(), so
// every subtree can be searched independently of the others.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using U64 = uint64_t;

// Square layout: bit 0 = h1, bit 7 = a1, bit 56 = h8, bit 63 = a8.
// Moving up a rank is +8, moving towards the a-file is +1.
const U64 FILE_A = 0x8080808080808080ULL;
const U64 FILE_H = 0x0101010101010101ULL;
const U64 RANK_1 = 0x00000000000000ffULL;
const U64 RANK_2 = 0x000000000000ff00ULL;
const U64 RANK_7 = 0x00ff000000000000ULL;
const U64 RANK_8 = 0xff00000000000000ULL;

#define set_bit(b, i)   ((b) |= (1ULL << (i)))
#define get_bit(b, i)   ((b) &  (1ULL << (i)))
#define clear_bit(b, i) ((b) &= ~(1ULL << (i)))
#define get_LSB(b)      (__builtin_ctzll(b))

enum Piece { WP, WN, WB, WR, WQ, WK,  BP, BN, BB, BR, BQ, BK, NO_PIECE };
enum PieceType { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };  // Piece = type + 6 * side
enum Side { WHITE, BLACK, BOTH };
enum Square { H1 = 0, E1 = 3, A1 = 7, H8 = 56, E8 = 59, A8 = 63 };
enum CastleRight { WHITE_OO = 1, WHITE_OOO = 2, BLACK_OO = 4, BLACK_OOO = 8 };
enum MoveFlag { NORMAL, DOUBLE_PUSH, EN_PASSANT, CASTLE };

const char *PIECE_CHARS = "PNBRQKpnbrqk";
const char *START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

inline int pop_LSB(U64 &b){
    int i = get_LSB(b);
    b &= b - 1;
    return i;
}

inline int rank_of(int sq) { return sq / 8; }                  // 0 = rank 1
inline int file_of(int sq) { return 7 - sq % 8; }              // 0 = a-file
inline int make_sq(int file, int rank) { return rank * 8 + (7 - file); }

struct Board {
    U64 pieces[12];
    U64 occupancy[3];   // WHITE, BLACK, BOTH
    int side;           // side to move
    int castling;       // bitmask of CastleRight
    int ep;             // en passant target square, or -1
};

struct Move {
    int from, to;
    int piece;          // the piece being moved
    int captured;       // the piece being captured, or NO_PIECE
    int promo;          // the piece a pawn promotes to, or NO_PIECE
    int flag;           // MoveFlag
};

struct MoveList {
    Move moves[256];
    int count;
};

// ---------------------------------------------------------------- attacks

U64 pawn_attacks[2][64];    // [side][square]
U64 knight_attacks[64];
U64 king_attacks[64];
int castle_mask[64];        // castling rights that survive a move touching this square

const int ROOK_DIRS[4][2]   = { {1, 0}, {-1, 0}, {0, 1}, {0, -1} };
const int BISHOP_DIRS[4][2] = { {1, 1}, {1, -1}, {-1, 1}, {-1, -1} };

static U64 square_bb(int file, int rank) {
    if (file < 0 || file > 7 || rank < 0 || rank > 7) return 0;
    return 1ULL << make_sq(file, rank);
}

void init_tables() {
    const int knight_steps[8][2] = { {1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2} };
    const int king_steps[8][2]   = { {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1} };

    for (int sq = 0; sq < 64; sq++) {
        U64 bb = 1ULL << sq;
        pawn_attacks[WHITE][sq] = ((bb & ~FILE_A) << 9) | ((bb & ~FILE_H) << 7);
        pawn_attacks[BLACK][sq] = ((bb & ~FILE_A) >> 7) | ((bb & ~FILE_H) >> 9);

        knight_attacks[sq] = king_attacks[sq] = 0;
        for (int i = 0; i < 8; i++) {
            knight_attacks[sq] |= square_bb(file_of(sq) + knight_steps[i][0], rank_of(sq) + knight_steps[i][1]);
            king_attacks[sq]   |= square_bb(file_of(sq) + king_steps[i][0],   rank_of(sq) + king_steps[i][1]);
        }
        castle_mask[sq] = WHITE_OO | WHITE_OOO | BLACK_OO | BLACK_OOO;
    }
    castle_mask[E1] &= ~(WHITE_OO | WHITE_OOO);
    castle_mask[H1] &= ~WHITE_OO;
    castle_mask[A1] &= ~WHITE_OOO;
    castle_mask[E8] &= ~(BLACK_OO | BLACK_OOO);
    castle_mask[H8] &= ~BLACK_OO;
    castle_mask[A8] &= ~BLACK_OOO;
}

// Walk outwards from sq in each direction until the edge or the first blocker.
static U64 slider_attacks(int sq, U64 occ, const int dirs[4][2]) {
    U64 attacks = 0;
    for (int d = 0; d < 4; d++) {
        int file = file_of(sq) + dirs[d][0], rank = rank_of(sq) + dirs[d][1];
        while (U64 bb = square_bb(file, rank)) {
            attacks |= bb;
            if (occ & bb) break;
            file += dirs[d][0];
            rank += dirs[d][1];
        }
    }
    return attacks;
}

static U64 piece_attacks(int type, int sq, U64 occ) {
    switch (type) {
        case KNIGHT: return knight_attacks[sq];
        case BISHOP: return slider_attacks(sq, occ, BISHOP_DIRS);
        case ROOK:   return slider_attacks(sq, occ, ROOK_DIRS);
        case QUEEN:  return slider_attacks(sq, occ, BISHOP_DIRS) | slider_attacks(sq, occ, ROOK_DIRS);
        default:     return king_attacks[sq];
    }
}

// Is sq attacked by any piece belonging to `by`?
bool attacked(const Board &b, int sq, int by) {
    const U64 *p = b.pieces + 6 * by;
    U64 occ = b.occupancy[BOTH];
    if (pawn_attacks[by ^ 1][sq] & p[PAWN]) return true;
    if (knight_attacks[sq] & p[KNIGHT]) return true;
    if (king_attacks[sq] & p[KING]) return true;
    if (slider_attacks(sq, occ, BISHOP_DIRS) & (p[BISHOP] | p[QUEEN])) return true;
    if (slider_attacks(sq, occ, ROOK_DIRS) & (p[ROOK] | p[QUEEN])) return true;
    return false;
}

bool in_check(const Board &b) {
    return attacked(b, get_LSB(b.pieces[KING + 6 * b.side]), b.side ^ 1);
}

// ------------------------------------------------------------------ board

static void update_occupancy(Board &b) {
    b.occupancy[WHITE] = b.occupancy[BLACK] = 0;
    for (int p = WP; p <= WK; p++) b.occupancy[WHITE] |= b.pieces[p];
    for (int p = BP; p <= BK; p++) b.occupancy[BLACK] |= b.pieces[p];
    b.occupancy[BOTH] = b.occupancy[WHITE] | b.occupancy[BLACK];
}

static int piece_on(const Board &b, int sq) {
    for (int p = WP; p <= BK; p++)
        if (get_bit(b.pieces[p], sq)) return p;
    return NO_PIECE;
}

void parse_fen(Board &b, const char *fen) {
    memset(&b, 0, sizeof b);

    // FEN lists squares a8..h8, a7..h7, ... which is bit 63 down to bit 0.
    int sq = 63;
    for (; *fen && *fen != ' '; fen++) {
        if (*fen >= '1' && *fen <= '8') {
            sq -= *fen - '0';
        } else if (const char *p = strchr(PIECE_CHARS, *fen)) {
            set_bit(b.pieces[p - PIECE_CHARS], sq);
            sq--;
        }
    }

    char side = 'w', castling[8] = "-", ep[8] = "-";
    sscanf(fen, " %c %7s %7s", &side, castling, ep);
    b.side = side == 'b' ? BLACK : WHITE;
    if (strchr(castling, 'K')) b.castling |= WHITE_OO;
    if (strchr(castling, 'Q')) b.castling |= WHITE_OOO;
    if (strchr(castling, 'k')) b.castling |= BLACK_OO;
    if (strchr(castling, 'q')) b.castling |= BLACK_OOO;
    b.ep = ep[0] == '-' ? -1 : make_sq(ep[0] - 'a', ep[1] - '1');
    update_occupancy(b);
}

void print_board(const Board &b) {
    printf("\n");
    for (int sq = 63; sq >= 0; sq--) {
        if (sq % 8 == 7) printf("%d  ", rank_of(sq) + 1);
        int p = piece_on(b, sq);
        printf("%c ", p == NO_PIECE ? '.' : PIECE_CHARS[p]);
        if (sq % 8 == 0) printf("\n");
    }
    printf("\n   a b c d e f g h\n\n");
}

// Writes the move in coordinate notation ("e2e4", "e7e8q"). out needs 6 bytes.
void move_str(const Move &m, char *out) {
    out[0] = 'a' + file_of(m.from);
    out[1] = '1' + rank_of(m.from);
    out[2] = 'a' + file_of(m.to);
    out[3] = '1' + rank_of(m.to);
    out[4] = m.promo == NO_PIECE ? '\0' : PIECE_CHARS[BP + m.promo % 6];
    out[5] = '\0';
}

// -------------------------------------------------------- move generation

static void add_move(MoveList &list, int from, int to, int piece, int captured, int promo, int flag) {
    list.moves[list.count++] = { from, to, piece, captured, promo, flag };
}

static void add_pawn_move(MoveList &list, int from, int to, int pawn, int captured) {
    if (get_bit(RANK_1 | RANK_8, to)) {
        for (int type = QUEEN; type >= KNIGHT; type--)
            add_move(list, from, to, pawn, captured, pawn + type, NORMAL);
    } else {
        add_move(list, from, to, pawn, captured, NO_PIECE, NORMAL);
    }
}

// Generates pseudo-legal moves: they obey how the pieces move but may leave
// the mover's own king in check. make_move() rejects those.
void generate_moves(const Board &b, MoveList &list) {
    list.count = 0;
    int us = b.side, them = us ^ 1;
    U64 own = b.occupancy[us], enemy = b.occupancy[them], all = b.occupancy[BOTH];

    // Pawns
    int pawn = PAWN + 6 * us;
    int up = us == WHITE ? 8 : -8;
    U64 start_rank = us == WHITE ? RANK_2 : RANK_7;
    U64 pawns = b.pieces[pawn];
    while (pawns) {
        int from = pop_LSB(pawns);
        int to = from + up;
        if (!get_bit(all, to)) {
            add_pawn_move(list, from, to, pawn, NO_PIECE);
            if (get_bit(start_rank, from) && !get_bit(all, to + up))
                add_move(list, from, to + up, pawn, NO_PIECE, NO_PIECE, DOUBLE_PUSH);
        }
        U64 captures = pawn_attacks[us][from] & enemy;
        while (captures) {
            int target = pop_LSB(captures);
            add_pawn_move(list, from, target, pawn, piece_on(b, target));
        }
        if (b.ep >= 0 && get_bit(pawn_attacks[us][from], b.ep))
            add_move(list, from, b.ep, pawn, PAWN + 6 * them, NO_PIECE, EN_PASSANT);
    }

    // Knights, bishops, rooks, queens, king
    for (int type = KNIGHT; type <= KING; type++) {
        int piece = type + 6 * us;
        U64 bb = b.pieces[piece];
        while (bb) {
            int from = pop_LSB(bb);
            U64 targets = piece_attacks(type, from, all) & ~own;
            while (targets) {
                int to = pop_LSB(targets);
                int captured = get_bit(enemy, to) ? piece_on(b, to) : NO_PIECE;
                add_move(list, from, to, piece, captured, NO_PIECE, NORMAL);
            }
        }
    }

    // Castling. With e = the king's home square: f = e-1, g = e-2, d = e+1,
    // c = e+2, b = e+3. The king may not castle out of or through check;
    // landing in check is caught by make_move() like any other move.
    int e = us == WHITE ? E1 : E8;
    int rights = (b.castling >> (2 * us)) & 3;
    if (rights && !attacked(b, e, them)) {
        if ((rights & 1) && !(all & (3ULL << (e - 2))) && !attacked(b, e - 1, them))
            add_move(list, e, e - 2, KING + 6 * us, NO_PIECE, NO_PIECE, CASTLE);
        if ((rights & 2) && !(all & (7ULL << (e + 1))) && !attacked(b, e + 1, them))
            add_move(list, e, e + 2, KING + 6 * us, NO_PIECE, NO_PIECE, CASTLE);
    }
}

// Plays m on b. Returns false if the move is illegal because it leaves the
// mover's king in check; callers work on a copy of the board and just throw
// the copy away in that case.
bool make_move(Board &b, const Move &m) {
    int us = b.side, them = us ^ 1;

    clear_bit(b.pieces[m.piece], m.from);
    if (m.captured != NO_PIECE) {
        int victim_sq = m.flag == EN_PASSANT ? m.to + (us == WHITE ? -8 : 8) : m.to;
        clear_bit(b.pieces[m.captured], victim_sq);
    }
    set_bit(b.pieces[m.promo != NO_PIECE ? m.promo : m.piece], m.to);

    if (m.flag == CASTLE) {
        U64 &rooks = b.pieces[ROOK + 6 * us];
        if (m.to < m.from) { clear_bit(rooks, m.to - 1); set_bit(rooks, m.to + 1); }   // kingside:  h -> f
        else               { clear_bit(rooks, m.to + 2); set_bit(rooks, m.to - 1); }   // queenside: a -> d
    }

    b.ep = m.flag == DOUBLE_PUSH ? (m.from + m.to) / 2 : -1;
    b.castling &= castle_mask[m.from] & castle_mask[m.to];
    b.side = them;
    update_occupancy(b);

    return !attacked(b, get_LSB(b.pieces[KING + 6 * us]), them);
}

static void generate_legal(const Board &b, MoveList &legal) {
    MoveList list;
    generate_moves(b, list);
    legal.count = 0;
    for (int i = 0; i < list.count; i++) {
        Board next = b;
        if (make_move(next, list.moves[i])) legal.moves[legal.count++] = list.moves[i];
    }
}

// ------------------------------------------------------------------ perft

// Counts the leaf positions reachable in exactly `depth` moves. The totals
// are known for standard positions, so this is both the correctness test for
// move generation and a search-free workload to parallelise.
U64 perft(const Board &b, int depth) {
    if (depth == 0) return 1;
    MoveList list;
    generate_moves(b, list);
    U64 nodes = 0;
    for (int i = 0; i < list.count; i++) {
        Board next = b;
        if (make_move(next, list.moves[i])) nodes += perft(next, depth - 1);
    }
    return nodes;
}

// ----------------------------------------------------------------- search

const int PIECE_VALUE[6] = { 100, 320, 330, 500, 900, 0 };
const int INF = 1000000;
const int MATE = 100000;

// A small nudge on top of material: minor pieces and pawns like the centre,
// pawns like to advance, and the king likes to stay tucked away.
static int positional(int type, int sq, int side) {
    int file = file_of(sq), rank = rank_of(sq);
    int centre = (file < 4 ? file : 7 - file) + (rank < 4 ? rank : 7 - rank);   // 0 = corner, 6 = centre
    int advance = side == WHITE ? rank - 1 : 6 - rank;
    switch (type) {
        case PAWN:   return 4 * advance + 3 * centre;
        case KNIGHT: return 6 * centre;
        case BISHOP: return 4 * centre;
        case QUEEN:  return centre;
        case KING:   return -8 * centre;
        default:     return 0;
    }
}

// Static score in centipawns from the point of view of the side to move.
int evaluate(const Board &b) {
    int score = 0;
    for (int p = WP; p <= BK; p++) {
        int side = p / 6, type = p % 6;
        U64 bb = b.pieces[p];
        while (bb) {
            int value = PIECE_VALUE[type] + positional(type, pop_LSB(bb), side);
            score += side == WHITE ? value : -value;
        }
    }
    return b.side == WHITE ? score : -score;
}

// Alpha-beta prunes far more when good moves are tried first, so try
// captures first: most valuable victim, least valuable attacker.
static int move_score(const Move &m) {
    int score = 0;
    if (m.captured != NO_PIECE) score += 10000 + 10 * PIECE_VALUE[m.captured % 6] - PIECE_VALUE[m.piece % 6];
    if (m.promo != NO_PIECE) score += PIECE_VALUE[m.promo % 6];
    return score;
}

static void order_moves(MoveList &list) {
    std::stable_sort(list.moves, list.moves + list.count,
                     [](const Move &a, const Move &b) { return move_score(a) > move_score(b); });
}

// Negamax with alpha-beta pruning. Returns the score of b for the side to
// move, searched `depth` plies deep. `ply` is the distance from the root, so
// that a quicker mate scores better than a slower one.
int search(const Board &b, int depth, int ply, int alpha, int beta, U64 &nodes) {
    nodes++;
    if (depth == 0) return evaluate(b);

    MoveList list;
    generate_moves(b, list);
    order_moves(list);

    int legal = 0;
    for (int i = 0; i < list.count; i++) {
        Board next = b;
        if (!make_move(next, list.moves[i])) continue;
        legal++;
        int score = -search(next, depth - 1, ply + 1, -beta, -alpha, nodes);
        if (score > alpha) alpha = score;
        if (alpha >= beta) break;
    }
    if (legal == 0) return in_check(b) ? -MATE + ply : 0;   // checkmate or stalemate
    return alpha;
}

struct SearchResult {
    Move best;      // best.from == best.to if there was no legal move
    int score;
    U64 nodes;
};

// Searches each root move in turn. Each iteration owns its own copy of the
// board; the only things carried from one iteration to the next are alpha
// (the best score so far, which tightens the window for later moves), the
// best move, and the node count.
SearchResult search_root(const Board &b, int depth) {
    SearchResult result = { {}, -INF, 0 };
    MoveList list;
    generate_moves(b, list);
    order_moves(list);

    for (int i = 0; i < list.count; i++) {
        Board next = b;
        if (!make_move(next, list.moves[i])) continue;
        int score = -search(next, depth - 1, 1, -INF, -result.score, result.nodes);
        if (score > result.score) {
            result.score = score;
            result.best = list.moves[i];
        }
    }
    return result;
}

// ------------------------------------------------------------------- main

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static void run_perft(const Board &b, int depth) {
    MoveList list;
    generate_moves(b, list);

    double start = now();
    U64 total = 0;
    for (int i = 0; i < list.count; i++) {
        Board next = b;
        if (!make_move(next, list.moves[i])) continue;
        U64 nodes = perft(next, depth - 1);
        total += nodes;
        char text[6];
        move_str(list.moves[i], text);
        printf("%-5s %llu\n", text, (unsigned long long)nodes);
    }
    double elapsed = now() - start;
    printf("\nperft(%d) = %llu   %.3f s   %.2f Mnps\n", depth, (unsigned long long)total,
           elapsed, total / elapsed / 1e6);
}

static void run_search(const Board &b, int depth) {
    double start = now();
    SearchResult result = search_root(b, depth);
    double elapsed = now() - start;

    if (result.best.from == result.best.to) {
        printf("no legal moves (%s)\n", in_check(b) ? "checkmate" : "stalemate");
        return;
    }
    char text[6];
    move_str(result.best, text);
    printf("bestmove %s   score %d   depth %d   nodes %llu   %.3f s   %.2f Mnps\n", text, result.score,
           depth, (unsigned long long)result.nodes, elapsed, result.nodes / elapsed / 1e6);
}

// You play white, the engine plays black.
static void play(Board b, int depth) {
    for (;;) {
        print_board(b);
        MoveList legal;
        generate_legal(b, legal);
        if (legal.count == 0) {
            if (!in_check(b)) printf("stalemate\n");
            else printf("checkmate, %s wins\n", b.side == WHITE ? "black" : "white");
            return;
        }

        Move move = {};
        char text[6];
        if (b.side == WHITE) {
            bool found = false;
            while (!found) {
                char line[64];
                printf("your move (e2e4, e7e8q, quit): ");
                if (!fgets(line, sizeof line, stdin) || !strncmp(line, "quit", 4)) return;
                line[strcspn(line, "\r\n")] = '\0';
                for (int i = 0; i < legal.count && !found; i++) {
                    move_str(legal.moves[i], text);
                    if (!strcmp(text, line)) { move = legal.moves[i]; found = true; }
                }
                if (!found) printf("not a legal move\n");
            }
        } else {
            SearchResult result = search_root(b, depth);
            move = result.best;
            move_str(move, text);
            printf("engine plays %s (score %d, %llu nodes)\n", text, result.score,
                   (unsigned long long)result.nodes);
        }
        make_move(b, move);
    }
}

int main(int argc, char **argv) {
    const char *command = argc > 1 ? argv[1] : "";
    int depth = argc > 2 ? atoi(argv[2]) : 5;
    const char *fen = argc > 3 ? argv[3] : START_FEN;

    bool known = !strcmp(command, "perft") || !strcmp(command, "search") || !strcmp(command, "play");
    if (!known || depth < 1) {
        fprintf(stderr, "usage: %s perft|search|play [depth] [\"fen\"]\n", argv[0]);
        return 1;
    }

    init_tables();
    Board board;
    parse_fen(board, fen);

    if (!strcmp(command, "perft")) run_perft(board, depth);
    else if (!strcmp(command, "search")) run_search(board, depth);
    else play(board, depth);
    return 0;
}
