Newline closes split by whether the close follows a line already written twice (an exit from a repetition) or not. baseline_problem_accuracy = the baseline's accuracy on the same problems (same run), i.e. what these answers would score without the edit.

| session        | run   | after_repeat   |   n |   accuracy |   gold_in_think |   multi_close |   median_think_chars |   share_of_closes |   baseline_problem_accuracy |
|:---------------|:------|:---------------|----:|-----------:|----------------:|--------------:|---------------------:|------------------:|----------------------------:|
| baseline       | s0    | False          | 112 |     1      |          0.9464 |      0        |            1.506e+04 |           0.9825  |                    0.6548   |
| baseline       | s0    | True           |   2 |     1      |          1      |      0        |            2.361e+04 |           0.01754 |                    0.3333   |
| baseline       | s1000 | False          |  99 |     1      |          0.9596 |      0        |            1.379e+04 |           0.9802  |                    0.6263   |
| baseline       | s1000 | True           |   2 |     1      |          0.5    |      0        |            1.853e+04 |           0.0198  |                    0.5      |
| fable-math-r1  | s0    | False          | 523 |     0.7935 |          0.7763 |      0.05927  |            1.633e+04 |           0.4934  |                    0.08222  |
| fable-math-r1  | s0    | True           | 537 |     0.2831 |          0.4544 |      0.4469   |            2.4e+04   |           0.5066  |                    0.005587 |
| fable-math-r1  | s1000 | False          | 536 |     0.7892 |          0.7668 |      0.06716  |            1.65e+04  |           0.5009  |                    0.08893  |
| fable-math-r1  | s1000 | True           | 534 |     0.2659 |          0.4719 |      0.4625   |            2.535e+04 |           0.4991  |                    0.009363 |
| opus-math-r1   | s0    | False          | 461 |     0.9176 |          0.8742 |      0.01302  |            3.119e+04 |           0.7867  |                    0.2111   |
| opus-math-r1   | s0    | True           | 125 |     0.736  |          0.76   |      0.008    |            5.224e+04 |           0.2133  |                    0.05067  |
| opus-math-r1   | s1000 | False          | 491 |     0.9287 |          0.9084 |      0.01222  |            3.15e+04  |           0.817   |                    0.1867   |
| opus-math-r1   | s1000 | True           | 110 |     0.6818 |          0.7364 |      0        |            5.318e+04 |           0.183   |                    0.01212  |
| sonnet-math-r1 | s0    | False          | 525 |     0.9333 |          0.92   |      0.007619 |            1.462e+04 |           0.9392  |                    0.1987   |
| sonnet-math-r1 | s0    | True           |  34 |     0.5294 |          0.5882 |      0        |            3.666e+04 |           0.06082 |                    0.009804 |
| sonnet-math-r1 | s1000 | False          | 509 |     0.945  |          0.9018 |      0.001965 |            1.465e+04 |           0.9514  |                    0.1827   |
| sonnet-math-r1 | s1000 | True           |  26 |     0.6154 |          0.7692 |      0        |            4.055e+04 |           0.0486  |                    0.02564  |
