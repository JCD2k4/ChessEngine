# Chess Engine

## Build

```bash
make
```

## Run

```
./chess <mode> [depth] ["fen"]
```

- `depth` defaults to 5
- `fen` defaults to the starting position (wrap it in quotes)

### Modes

**play**: play as white against the engine.

```bash
./chess play
```

Enter moves like `e2e4`, or `e7e8q` to promote. Type `quit` to stop.

**search**: print the best move for a position.

```bash
./chess search 6
./chess search 6 "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
```

**perft**: count every position reachable at a given depth (tests move generation).

```bash
./chess perft 5    # start position should give 4865609
```
