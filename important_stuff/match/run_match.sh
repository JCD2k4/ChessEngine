#!/usr/bin/env bash
# Plays matches with fastchess. Results (PGN + log) go to games/.
#
#   ./run_match.sh threads   <T> [games] [tc]      parallel (1 rank x T threads) vs serial
#   ./run_match.sh mpi       <R> [games] [tc]      parallel (R ranks x 1 thread) vs serial
#   ./run_match.sh stockfish <level> [games] [tc] [engine]
#                            level = skill0..skill20, or an Elo 1320..3190
#                            engine = serial (default) or threadsT, e.g. threads8
#
# tc is fastchess syntax: "10+0.1" = 10 s per game + 0.1 s per move.
# Default: 200 games at 10+0.1. Games are played in pairs from the same
# opening with colours swapped, so the engine's determinism cannot bias it.
set -euo pipefail
cd "$(dirname "$0")"
make -s

FC=tools/fastchess/fastchess
SF=tools/stockfish/stockfish-bin
BOOK=tools/8moves_v3.pgn
[ -x "$FC" ] || { echo "run ./get_tools.sh first"; exit 1; }

mode=${1:?mode: threads | mpi | stockfish}
arg=${2:?missing argument}
games=${3:-200}
tc=${4:-10+0.1}
mkdir -p games
stamp=$(date +%Y%m%d_%H%M%S)

serial=(-engine cmd=./chess_uci name=serial)
parallel_threads() { echo "-engine cmd=./chess_uci_parallel name=par_${1}t option.Threads=$1"; }

concurrency=1   # a multithreaded engine needs the cores to itself
case "$mode" in
    threads)
        name="par${arg}t_vs_serial"
        engines=($(parallel_threads "$arg") "${serial[@]}")
        ;;
    mpi)
        name="mpi${arg}r_vs_serial"
        cat > games/mpi_${arg}.sh <<SH
#!/usr/bin/env bash
cd "$(pwd)"
OMP_NUM_THREADS=1 exec mpirun -np $arg --bind-to none --oversubscribe ./chess_uci_parallel
SH
        chmod +x games/mpi_${arg}.sh
        engines=(-engine cmd=games/mpi_${arg}.sh name=mpi_${arg}r "${serial[@]}")
        ;;
    stockfish)
        engine=${5:-serial}
        if [[ "$arg" == skill* ]]; then
            sf=(-engine cmd=$SF name=sf_$arg "option.Skill Level=${arg#skill}" option.Threads=1 option.Hash=16)
        else
            sf=(-engine cmd=$SF name=sf_elo$arg option.UCI_LimitStrength=true option.UCI_Elo=$arg option.Threads=1 option.Hash=16)
        fi
        if [ "$engine" = serial ]; then
            ours=("${serial[@]}"); concurrency=4
        else
            ours=($(parallel_threads "${engine#threads}"))
        fi
        name="${engine}_vs_sf_$arg"
        engines=("${ours[@]}" "${sf[@]}")
        ;;
    *) echo "unknown mode $mode"; exit 1 ;;
esac

rounds=$(( (games + 1) / 2 ))
out=${OUT:-games/${name}_${stamp}}
mkdir -p "$(dirname "$out")"
echo "== $name: $((rounds * 2)) games at tc $tc -> $out.pgn"
"$FC" "${engines[@]}" \
    -each proto=uci tc="$tc" \
    -openings file="$BOOK" format=pgn order=random \
    -rounds "$rounds" -games 2 -repeat \
    -concurrency "$concurrency" \
    -draw movenumber=40 movecount=8 score=10 \
    -resign movecount=4 score=1000 \
    -maxmoves 200 \
    -recover \
    -pgnout file="$out.pgn" \
    2>&1 | tee "$out.log"
