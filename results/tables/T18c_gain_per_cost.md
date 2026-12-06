Benchmark gain (percentage points, edited minus baseline) per dollar of editor API cost and per hour of session time. Coding gains are not significant after replication (T1); their ratios are shown for completeness only.

| domain   | editor   | session          | run    |   gain_pp |      lo |     hi |   cost_usd |   minutes |   passes |   code_runs |   pp_per_dollar |   pp_per_hour |
|:---------|:---------|:-----------------|:-------|----------:|--------:|-------:|-----------:|----------:|---------:|------------:|----------------:|--------------:|
| math     | sonnet   | sonnet-math-r1   | run1   |   26.27   | 23.27   | 29.27  |      9.576 |    225    |       10 |         122 |         2.743   |        7.004  |
| math     | opus     | opus-math-r1     | run1   |   26.73   | 23.73   | 29.8   |     13.07  |    207.8  |       10 |         102 |         2.045   |        7.72   |
| math     | fable    | fable-math-r1    | run1   |   46.47   | 42.93   | 50     |     40.29  |    143.8  |       10 |         143 |         1.153   |       19.39   |
| math     | sonnet   | sonnet-math-r1   | run2   |   26.4    | 23.4    | 29.4   |      9.576 |    225    |       10 |         122 |         2.757   |        7.039  |
| math     | opus     | opus-math-r1     | run2   |   28.67   | 25.47   | 31.8   |     13.07  |    207.8  |       10 |         102 |         2.193   |        8.278  |
| math     | fable    | fable-math-r1    | run2   |   46.13   | 42.6    | 49.53  |     40.29  |    143.8  |       10 |         143 |         1.145   |       19.25   |
| math     | sonnet   | sonnet-math-r1   | pooled |   26.33   | 23.67   | 28.97  |      9.576 |    225    |       10 |         122 |         2.75    |        7.022  |
| math     | opus     | opus-math-r1     | pooled |   27.7    | 24.77   | 30.57  |     13.07  |    207.8  |       10 |         102 |         2.119   |        7.999  |
| math     | fable    | fable-math-r1    | pooled |   46.3    | 43.07   | 49.53  |     40.29  |    143.8  |       10 |         143 |         1.149   |       19.32   |
| coding   | sonnet   | sonnet-coding-r1 | run1   |    1.22   | -3.049  |  5.285 |      7.736 |     66.77 |        9 |         121 |         0.1576  |        1.096  |
| coding   | opus     | opus-coding-r1   | run1   |    2.236  | -1.626  |  6.098 |     12.37  |     98.52 |        8 |         109 |         0.1807  |        1.362  |
| coding   | fable    | fable-coding-r1  | run1   |    4.268  |  0.813  |  7.52  |     26.66  |    128.9  |       10 |         110 |         0.1601  |        1.987  |
| coding   | sonnet   | sonnet-coding-r1 | run2   |   -0.4065 | -4.065  |  3.455 |      7.736 |     66.77 |        9 |         121 |        -0.05255 |       -0.3653 |
| coding   | opus     | opus-coding-r1   | run2   |    0.4065 | -3.862  |  4.68  |     12.37  |     98.52 |        8 |         109 |         0.03286 |        0.2476 |
| coding   | fable    | fable-coding-r1  | run2   |    0.6098 | -2.444  |  3.659 |     26.66  |    128.9  |       10 |         110 |         0.02287 |        0.2839 |
| coding   | sonnet   | sonnet-coding-r1 | pooled |    0.4065 | -2.236  |  3.049 |      7.736 |     66.77 |        9 |         121 |         0.05255 |        0.3653 |
| coding   | opus     | opus-coding-r1   | pooled |    1.321  | -1.321  |  3.862 |     12.37  |     98.52 |        8 |         109 |         0.1068  |        0.8046 |
| coding   | fable    | fable-coding-r1  | pooled |    2.439  |  0.2033 |  4.675 |     26.66  |    128.9  |       10 |         110 |         0.09148 |        1.136  |
