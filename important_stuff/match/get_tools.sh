#!/usr/bin/env bash
# Downloads everything needed for matches into match/tools/ (git-ignored):
#   fastchess  - match runner (built from source)
#   stockfish  - reference opponent (official release binary)
#   8moves_v3.pgn - balanced opening book from official-stockfish/books
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tools && cd tools

if [ ! -x fastchess/fastchess ]; then
    rm -rf fastchess
    git clone --depth 1 https://github.com/Disservin/fastchess.git
    make -C fastchess -j"$(nproc)"
fi

if [ ! -x stockfish/stockfish-bin ]; then
    mkdir -p stockfish
    curl -L -o stockfish/sf.tar.gz \
        https://github.com/official-stockfish/Stockfish/releases/latest/download/stockfish-linux-x86-64-universal.tar.gz
    tar -xzf stockfish/sf.tar.gz -C stockfish
    bin=$(find stockfish -type f -name 'stockfish*' ! -name '*.tar.gz' -perm -u+x | head -1)
    cp "$bin" stockfish/stockfish-bin
fi

if [ ! -f 8moves_v3.pgn ]; then
    curl -L -o 8moves_v3.pgn.zip \
        https://github.com/official-stockfish/books/raw/master/8moves_v3.pgn.zip
    python3 -c "import zipfile; zipfile.ZipFile('8moves_v3.pgn.zip').extractall('.')"
fi

echo "fastchess: $(pwd)/fastchess/fastchess"
echo "stockfish: $(pwd)/stockfish/stockfish-bin"
echo "openings:  $(pwd)/8moves_v3.pgn"
