# Serial engine (../main.cpp) on each strong-scaling workload

| workload | mode | depth | N (leaves / nodes) | serial time (s) | M nodes/s | answer | reps |
|---|---|---|---|---|---|---|---|
| perft d7 | perft | 7 | 3,195,901,860 | 52.868 | 60.5 | 3195901860 | 3 |
| search start d10 | search | 10 | 2,496,432,116 | 261.734 | 9.5 | a2a4 -100 | 1 |
| search middlegame d10 | search | 10 | 3,163,106,548 | 374.295 | 8.5 | b1c3 -115 | 1 |
| search kiwipete d11 | search | 11 | 1,214,127,402 | 178.359 | 6.8 | d5e6 108 | 1 |
| perft d8 | perft | 8 | 84,998,978,956 | 1391.103 | 61.1 | 84998978956 | 1 |
