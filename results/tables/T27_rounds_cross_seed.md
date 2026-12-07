Exploratory (added after the results were seen). Selected with the round-1 model in one run, measured with both models in the other run. Answer rows: bootstrap over problems of the answer-level difference; problem rows: paired bootstrap of per-problem accuracy (10,000 resamples), 95% interval.

| domain   | session                | selected_in   | measured_in   | selection                               | unit    |    n |   round1 |   round2 |   r2_minus_r1 |         lo |        hi |
|:---------|:-----------------------|:--------------|:--------------|:----------------------------------------|:--------|-----:|---------:|---------:|--------------:|-----------:|----------:|
| math     | fable-math-r1-round2   | run1          | run2          | answers correct in round 1              | answer  |  811 |  0.8039  |  0.8693  |      0.06535  |  0.03522   | 0.09665   |
| math     | fable-math-r1-round2   | run1          | run2          | answers finished in round 1             | answer  | 1025 |  0.6868  |  0.7532  |      0.06634  |  0.03788   | 0.09552   |
| math     | fable-math-r1-round2   | run1          | run2          | problems solved in >= 2 of 3 by round 1 | problem |  274 |  0.8224  |  0.8869  |      0.06448  |  0.03406   | 0.09489   |
| math     | fable-math-r1-round2   | run1          | run2          | problems solved in 0 of 3 by round 1    | problem |  160 |  0.09583 |  0.1688  |      0.07292  |  0.03333   | 0.1146    |
| math     | fable-math-r1-round2   | run1          | run2          | all problems                            | problem |  500 |  0.5287  |  0.602   |      0.07333  |  0.048     | 0.09867   |
| math     | fable-math-r1-round2   | run2          | run1          | answers correct in round 1              | answer  |  793 |  0.8222  |  0.8424  |      0.02018  | -0.009103  | 0.05039   |
| math     | fable-math-r1-round2   | run2          | run1          | answers finished in round 1             | answer  | 1007 |  0.7011  |  0.7289  |      0.02781  |  0.0009881 | 0.05438   |
| math     | fable-math-r1-round2   | run2          | run1          | problems solved in >= 2 of 3 by round 1 | problem |  259 |  0.8559  |  0.8919  |      0.03604  |  0.007722  | 0.06435   |
| math     | fable-math-r1-round2   | run2          | run1          | problems solved in 0 of 3 by round 1    | problem |  153 |  0.07843 |  0.1394  |      0.061    |  0.02397   | 0.1024    |
| math     | fable-math-r1-round2   | run2          | run1          | all problems                            | problem |  500 |  0.5407  |  0.586   |      0.04533  |  0.022     | 0.068     |
| coding   | fable-coding-r1-round2 | run1          | run2          | answers correct in round 1              | answer  |  150 |  0.6533  |  0.6867  |      0.03333  | -0.04322   | 0.1091    |
| coding   | fable-coding-r1-round2 | run1          | run2          | answers finished in round 1             | answer  |  454 |  0.3194  |  0.3194  |      0        | -0.0393    | 0.03888   |
| coding   | fable-coding-r1-round2 | run1          | run2          | problems solved in >= 2 of 3 by round 1 | problem |   51 |  0.6993  |  0.7255  |      0.02614  | -0.05882   | 0.1111    |
| coding   | fable-coding-r1-round2 | run1          | run2          | problems solved in 0 of 3 by round 1    | problem |   90 |  0.07407 |  0.06667 |     -0.007407 | -0.04444   | 0.02593   |
| coding   | fable-coding-r1-round2 | run1          | run2          | all problems                            | problem |  164 |  0.3049  |  0.3028  |     -0.002033 | -0.03862   | 0.03455   |
| coding   | fable-coding-r1-round2 | run2          | run1          | answers correct in round 1              | answer  |  150 |  0.6533  |  0.58    |     -0.07333  | -0.1528    | 0.0001524 |
| coding   | fable-coding-r1-round2 | run2          | run1          | answers finished in round 1             | answer  |  458 |  0.321   |  0.2948  |     -0.0262   | -0.06388   | 0.01099   |
| coding   | fable-coding-r1-round2 | run2          | run1          | problems solved in >= 2 of 3 by round 1 | problem |   50 |  0.7067  |  0.62    |     -0.08667  | -0.1733    | 0         |
| coding   | fable-coding-r1-round2 | run2          | run1          | problems solved in 0 of 3 by round 1    | problem |   87 |  0.05747 |  0.07663 |      0.01916  | -0.01149   | 0.04981   |
| coding   | fable-coding-r1-round2 | run2          | run1          | all problems                            | problem |  164 |  0.3049  |  0.2785  |     -0.02642  | -0.06103   | 0.00813   |
