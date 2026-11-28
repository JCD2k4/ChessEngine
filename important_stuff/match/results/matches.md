# Match results (10 s + 0.1 s per move)

Elo is the first-named engine relative to the second, with fastchess's 95% interval. Depth and s/move are averages over all non-book moves (first engine / second engine). Endings: threefold repetition / mate / adjudicated (resign or draw rule) / lost on time.

| match | games | W / L / D | score | Elo | depth | s / move | rep / mate / adj / time |
|---|---|---|---|---|---|---|---|
| 2 threads vs serial | 200 | 64 / 32 / 104 | 58.0% | +56 ± 32 | 7.04 / 6.83 | 0.138 / 0.138 | 100 / 26 / 70 / 1 |
| 4 threads vs serial | 200 | 84 / 26 / 90 | 64.5% | +104 ± 35 | 7.17 / 6.77 | 0.139 / 0.136 | 84 / 35 / 79 / 0 |
| 8 threads vs serial | 200 | 64 / 23 / 113 | 60.2% | +72 ± 32 | 7.20 / 6.81 | 0.138 / 0.144 | 110 / 31 / 58 / 0 |
| 16 threads vs serial | 200 | 75 / 35 / 90 | 60.0% | +70 ± 37 | 7.13 / 6.83 | 0.137 / 0.153 | 86 / 34 / 78 / 0 |
| 4 MPI ranks vs serial | 200 | 63 / 38 / 99 | 56.2% | +44 ± 34 | 6.96 / 6.67 | 0.140 / 0.136 | 97 / 24 / 76 / 1 |
| serial vs Stockfish Skill Level 0 | 100 | 82 / 11 / 7 | 85.5% | +308 ± 87 | 6.66 / 20.19 | 0.137 / 0.374 | 5 / 34 / 60 / 0 |
| serial vs Stockfish UCI_Elo 1320 | 100 | 77 / 16 / 7 | 80.5% | +246 ± 101 | 6.51 / 19.56 | 0.138 / 0.377 | 6 / 46 / 47 / 0 |
| serial vs Stockfish UCI_Elo 1550 | 200 | 82 / 102 / 16 | 45.0% | -35 ± 48 | 6.64 / 19.32 | 0.135 / 0.316 | 14 / 81 / 104 / 0 |
