# Serial engine results (../main.cpp)

Median of the repetitions. These are the baseline times for every speedup in ../parallel/.

| workload | time (s) | spread (s) | nodes | M nodes/s | answer | reps |
|---|---|---|---|---|---|---|
| perft · start · depth 4 | 0.003 | 0.000 | 197,281 | 65.8 | `197281` | 3 |
| perft · start · depth 5 | 0.078 | 0.001 | 4,865,609 | 62.4 | `4865609` | 3 |
| perft · start · depth 6 | 1.845 | 0.048 | 119,060,324 | 64.5 | `119060324` | 3 |
| perft · start · depth 7 | 51.785 | 0.000 | 3,195,901,860 | 61.7 | `3195901860` | 1 |
| perft · kiwipete · depth 5 | 3.370 | 0.041 | 193,690,690 | 57.5 | `193690690` | 3 |
| search · start · depth 8 | 6.851 | 0.168 | 70,669,382 | 10.3 | `a2a4 -93` | 3 |
| search · endgame · depth 11 | 4.399 | 0.074 | 58,520,888 | 13.3 | `b4f4 110` | 3 |
| search · kiwipete · depth 9 | 6.757 | 0.044 | 53,613,270 | 7.9 | `e2a6 136` | 3 |
| search · middlegame · depth 8 | 12.448 | 0.101 | 111,953,846 | 9.0 | `d2d4 -113` | 3 |
