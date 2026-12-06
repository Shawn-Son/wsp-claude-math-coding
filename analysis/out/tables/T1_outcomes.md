Paired bootstrap over problems (10,000, seed 0); Holm within domain and run. run1 = primary.

| domain   | editor   | session          |   repeat | run    | status   |   score |   baseline |      diff |        lo |      hi |      p |   maj_gain |   maj_loss |   mcnemar_p |   p_holm | replicated   |
|:---------|:---------|:-----------------|---------:|:-------|:---------|--------:|-----------:|----------:|----------:|--------:|-------:|-----------:|-----------:|------------:|---------:|:-------------|
| math     | sonnet   | sonnet-math-r1   |        1 | run1   | ok       |  0.3387 |    0.076   |  0.2627   |  0.2327   | 0.2927  | 0.0001 |        138 |          3 |   3.353e-37 |   0.0003 | True         |
| math     | opus     | opus-math-r1     |        1 | run1   | ok       |  0.3433 |    0.076   |  0.2673   |  0.2373   | 0.298   | 0.0001 |        141 |          2 |   1.847e-39 |   0.0003 | True         |
| math     | fable    | fable-math-r1    |        1 | run1   | ok       |  0.5407 |    0.076   |  0.4647   |  0.4293   | 0.5     | 0.0001 |        244 |          0 |   7.075e-74 |   0.0003 | True         |
| math     | sonnet   | sonnet-math-r1   |        1 | run2   | ok       |  0.3313 |    0.06733 |  0.264    |  0.234    | 0.294   | 0.0001 |        139 |          0 |   2.87e-42  |   0.0003 | True         |
| math     | opus     | opus-math-r1     |        1 | run2   | ok       |  0.354  |    0.06733 |  0.2867   |  0.2547   | 0.318   | 0.0001 |        153 |          2 |   5.295e-43 |   0.0003 | True         |
| math     | fable    | fable-math-r1    |        1 | run2   | ok       |  0.5287 |    0.06733 |  0.4613   |  0.426    | 0.4953  | 0.0001 |        231 |          0 |   5.796e-70 |   0.0003 | True         |
| math     | sonnet   | sonnet-math-r1   |        1 | pooled | ok       |  0.335  |    0.07167 |  0.2633   |  0.2367   | 0.2897  | 0.0001 |        nan |        nan | nan         |   0.0003 | True         |
| math     | opus     | opus-math-r1     |        1 | pooled | ok       |  0.3487 |    0.07167 |  0.277    |  0.2477   | 0.3057  | 0.0001 |        nan |        nan | nan         |   0.0003 | True         |
| math     | fable    | fable-math-r1    |        1 | pooled | ok       |  0.5347 |    0.07167 |  0.463    |  0.4307   | 0.4953  | 0.0001 |        nan |        nan | nan         |   0.0003 | True         |
| coding   | sonnet   | sonnet-coding-r1 |        1 | run1   | ok       |  0.2744 |    0.2622  |  0.0122   | -0.03049  | 0.05285 | 0.5948 |         15 |         13 |   0.8506    |   0.5948 | False        |
| coding   | opus     | opus-coding-r1   |        1 | run1   | ok       |  0.2846 |    0.2622  |  0.02236  | -0.01626  | 0.06098 | 0.2848 |         13 |          8 |   0.3833    |   0.5696 | False        |
| coding   | fable    | fable-coding-r1  |        1 | run1   | ok       |  0.3049 |    0.2622  |  0.04268  |  0.00813  | 0.0752  | 0.015  |         15 |          3 |   0.007538  |   0.045  | False        |
| coding   | sonnet   | sonnet-coding-r1 |        1 | run2   | ok       |  0.2947 |    0.2988  | -0.004065 | -0.04065  | 0.03455 | 0.876  |         12 |         11 |   1         |   1      | False        |
| coding   | opus     | opus-coding-r1   |        1 | run2   | ok       |  0.3028 |    0.2988  |  0.004065 | -0.03862  | 0.0468  | 0.8814 |         15 |         13 |   0.8506    |   1      | False        |
| coding   | fable    | fable-coding-r1  |        1 | run2   | ok       |  0.3049 |    0.2988  |  0.006098 | -0.02444  | 0.03659 | 0.7648 |          9 |          8 |   1         |   1      | False        |
| coding   | sonnet   | sonnet-coding-r1 |        1 | pooled | ok       |  0.2846 |    0.2805  |  0.004065 | -0.02236  | 0.03049 | 0.7784 |        nan |        nan | nan         |   0.7784 | False        |
| coding   | opus     | opus-coding-r1   |        1 | pooled | ok       |  0.2937 |    0.2805  |  0.01321  | -0.01321  | 0.03862 | 0.337  |        nan |        nan | nan         |   0.674  | False        |
| coding   | fable    | fable-coding-r1  |        1 | pooled | ok       |  0.3049 |    0.2805  |  0.02439  |  0.002033 | 0.04675 | 0.0344 |        nan |        nan | nan         |   0.1032 | False        |
