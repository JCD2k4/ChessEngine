#!/usr/bin/env bash
# The full match ladder for the report. Resumable: a finished match leaves
# games/ladder/<name>.done and is skipped on the next run. Writes
# games/ladder/summary.md at the end.
set -uo pipefail
cd "$(dirname "$0")"
TC=${TC:-10+0.1}
dir=games/ladder
mkdir -p "$dir"

matches=(
    "threads2   threads 2 200"
    "threads4   threads 4 200"
    "threads8   threads 8 200"
    "threads16  threads 16 200"
    "mpi4       mpi 4 200"
    "sf_skill0  stockfish skill0 100"
)

for m in "${matches[@]}"; do
    read -r name mode arg games <<< "$m"
    if [ -f "$dir/$name.done" ]; then echo "skip $name (done)"; continue; fi
    echo "[$(date +%H:%M:%S)] start $name"
    rm -f "$dir/$name.pgn" "$dir/$name.log"
    OUT="$dir/$name" ./run_match.sh "$mode" "$arg" "$games" "$TC" > /dev/null 2>&1
    if grep -q "Finished match" "$dir/$name.log"; then
        touch "$dir/$name.done"
        echo "[$(date +%H:%M:%S)] done  $name: $(grep -m1 '^Elo:' "$dir/$name.log")"
    else
        echo "[$(date +%H:%M:%S)] FAILED $name (see $dir/$name.log)"
    fi
done

{
    echo "# Match ladder (tc $TC)"
    echo
    echo "Elo is the first engine's rating relative to the second, with a 95% error bar."
    echo
    echo "| match | games | W / L / D | score | Elo |"
    echo "|---|---|---|---|---|"
    for m in "${matches[@]}"; do
        read -r name _ <<< "$m"
        log="$dir/$name.log"
        [ -f "$log" ] || continue
        res=$(grep '^Results of' "$log" | tail -1 | sed 's/Results of \(.*\) (.*/\1/')
        elo=$(grep '^Elo:' "$log" | tail -1 | sed 's/Elo: \([^,]*\),.*/\1/')
        g=$(grep '^Games:' "$log" | tail -1)
        n=$(sed 's/Games: \([0-9]*\),.*/\1/' <<< "$g")
        wld=$(sed 's/.*Wins: \([0-9]*\), Losses: \([0-9]*\), Draws: \([0-9]*\).*/\1 \/ \2 \/ \3/' <<< "$g")
        pts=$(sed 's/.*(\(.*\)).*/\1/' <<< "$g")
        echo "| $res | $n | $wld | $pts | $elo |"
    done
} > "$dir/summary.md"
echo "[$(date +%H:%M:%S)] ladder finished"
cat "$dir/summary.md"
