# Hardware ceiling: k copies of the serial engine running perft 7 at once (1 copy alone: 52.661 s). No communication, so this is the best speedup any parallel version can get on this machine.

| independent copies k | mean time per copy (s) | ceiling speedup k·T(1)/T(k) | ceiling efficiency |
|---|---|---|---|
| 1 | 52.661 | 1.00 | 1.00 |
| 2 | 54.213 | 1.94 | 0.97 |
| 4 | 57.233 | 3.68 | 0.92 |
| 8 | 69.472 | 6.06 | 0.76 |
| 16 | 115.749 | 7.28 | 0.45 |
