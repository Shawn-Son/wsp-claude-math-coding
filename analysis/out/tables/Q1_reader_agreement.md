R1 (Opus 5.5) vs R2 (Sonnet 5.5) readings of each session. Items are paired one-to-one by cited location (cells or messages within 2 of each other, passes by number) and word overlap. agreement = 2*matched/(R1+R2). verdict_agree = share of matched pairs with the same decision/outcome/type/kind. Flag rows: 1 = same value.

| session          | item                            |   R1 |   R2 |   matched |   only_R1 |   only_R2 |   agreement | verdict_field   |   verdict_agree |
|:-----------------|:--------------------------------|-----:|-----:|----------:|----------:|----------:|------------:|:----------------|----------------:|
| sonnet-math-r1   | tools_and_methods               |   13 |   11 |         9 |         4 |         2 |      0.75   | method          |          0.6667 |
| sonnet-math-r1   | hypotheses                      |   13 |   12 |         8 |         5 |         4 |      0.64   | outcome         |          0.875  |
| sonnet-math-r1   | candidate_edits                 |    9 |    9 |         8 |         1 |         1 |      0.8889 | decision        |          0.875  |
| sonnet-math-r1   | passes                          |   10 |   10 |        10 |         0 |         0 |      1      | type            |          1      |
| sonnet-math-r1   | final_claims                    |   12 |    9 |         8 |         4 |         1 |      0.7619 | kind            |          0.875  |
| sonnet-math-r1   | turning_points                  |    7 |    8 |         3 |         4 |         5 |      0.4    |                 |        nan      |
| sonnet-math-r1   | baseline_diagnosis.observations |   17 |   12 |         9 |         8 |         3 |      0.6207 |                 |        nan      |
| sonnet-math-r1   | validation.items                |    6 |    5 |         3 |         3 |         2 |      0.5455 |                 |        nan      |
| sonnet-math-r1   | external_info.items             |    4 |    4 |         2 |         2 |         2 |      0.5    |                 |        nan      |
| sonnet-math-r1   | external_info.read_harness_code |    0 |    0 |         1 |       nan |       nan |      1      |                 |        nan      |
| sonnet-math-r1   | validation.held_out_check       |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| sonnet-math-r1   | validation.selection_bias_aware |    0 |    1 |         0 |       nan |       nan |      0      |                 |        nan      |
| opus-math-r1     | tools_and_methods               |   16 |   13 |        11 |         5 |         2 |      0.7586 | method          |          0.5455 |
| opus-math-r1     | hypotheses                      |   16 |    9 |         4 |        12 |         5 |      0.32   | outcome         |          1      |
| opus-math-r1     | candidate_edits                 |   14 |    4 |         4 |        10 |         0 |      0.4444 | decision        |          0.75   |
| opus-math-r1     | passes                          |   10 |   10 |        10 |         0 |         0 |      1      | type            |          1      |
| opus-math-r1     | final_claims                    |   13 |   10 |         9 |         4 |         1 |      0.7826 | kind            |          1      |
| opus-math-r1     | turning_points                  |    8 |    6 |         2 |         6 |         4 |      0.2857 |                 |        nan      |
| opus-math-r1     | baseline_diagnosis.observations |   21 |   13 |         8 |        13 |         5 |      0.4706 |                 |        nan      |
| opus-math-r1     | validation.items                |    7 |    5 |         4 |         3 |         1 |      0.6667 |                 |        nan      |
| opus-math-r1     | external_info.items             |    8 |    4 |         4 |         4 |         0 |      0.6667 |                 |        nan      |
| opus-math-r1     | external_info.read_harness_code |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| opus-math-r1     | validation.held_out_check       |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| opus-math-r1     | validation.selection_bias_aware |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| fable-math-r1    | tools_and_methods               |   11 |   10 |         4 |         7 |         6 |      0.381  | method          |          0.25   |
| fable-math-r1    | hypotheses                      |   12 |   10 |         7 |         5 |         3 |      0.6364 | outcome         |          0.7143 |
| fable-math-r1    | candidate_edits                 |    7 |    9 |         7 |         0 |         2 |      0.875  | decision        |          0.8571 |
| fable-math-r1    | passes                          |   10 |   10 |        10 |         0 |         0 |      1      | type            |          1      |
| fable-math-r1    | final_claims                    |   16 |   12 |        11 |         5 |         1 |      0.7857 | kind            |          0.8182 |
| fable-math-r1    | turning_points                  |    6 |    7 |         3 |         3 |         4 |      0.4615 |                 |        nan      |
| fable-math-r1    | baseline_diagnosis.observations |   14 |   10 |         2 |        12 |         8 |      0.1667 |                 |        nan      |
| fable-math-r1    | validation.items                |    7 |    7 |         3 |         4 |         4 |      0.4286 |                 |        nan      |
| fable-math-r1    | external_info.items             |    7 |    4 |         3 |         4 |         1 |      0.5455 |                 |        nan      |
| fable-math-r1    | external_info.read_harness_code |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| fable-math-r1    | validation.held_out_check       |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| fable-math-r1    | validation.selection_bias_aware |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| sonnet-coding-r1 | tools_and_methods               |   18 |   13 |        12 |         6 |         1 |      0.7742 | method          |          0.5    |
| sonnet-coding-r1 | hypotheses                      |   25 |   12 |         6 |        19 |         6 |      0.3243 | outcome         |          0.8333 |
| sonnet-coding-r1 | candidate_edits                 |    6 |    4 |         3 |         3 |         1 |      0.6    | decision        |          0.6667 |
| sonnet-coding-r1 | passes                          |    9 |    9 |         9 |         0 |         0 |      1      | type            |          1      |
| sonnet-coding-r1 | final_claims                    |   11 |   11 |        11 |         0 |         0 |      1      | kind            |          0.7273 |
| sonnet-coding-r1 | turning_points                  |    9 |    6 |         3 |         6 |         3 |      0.4    |                 |        nan      |
| sonnet-coding-r1 | baseline_diagnosis.observations |   16 |   11 |         8 |         8 |         3 |      0.5926 |                 |        nan      |
| sonnet-coding-r1 | validation.items                |    7 |    5 |         3 |         4 |         2 |      0.5    |                 |        nan      |
| sonnet-coding-r1 | external_info.items             |    4 |    5 |         1 |         3 |         4 |      0.2222 |                 |        nan      |
| sonnet-coding-r1 | external_info.read_harness_code |    0 |    0 |         1 |       nan |       nan |      1      |                 |        nan      |
| sonnet-coding-r1 | validation.held_out_check       |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| sonnet-coding-r1 | validation.selection_bias_aware |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| opus-coding-r1   | tools_and_methods               |   12 |   14 |        11 |         1 |         3 |      0.8462 | method          |          0.5455 |
| opus-coding-r1   | hypotheses                      |   13 |   13 |        10 |         3 |         3 |      0.7692 | outcome         |          0.9    |
| opus-coding-r1   | candidate_edits                 |    3 |    4 |         3 |         0 |         1 |      0.8571 | decision        |          0.3333 |
| opus-coding-r1   | passes                          |    8 |    8 |         8 |         0 |         0 |      1      | type            |          1      |
| opus-coding-r1   | final_claims                    |   12 |   12 |        12 |         0 |         0 |      1      | kind            |          0.8333 |
| opus-coding-r1   | turning_points                  |    8 |    7 |         5 |         3 |         2 |      0.6667 |                 |        nan      |
| opus-coding-r1   | baseline_diagnosis.observations |   18 |   12 |        12 |         6 |         0 |      0.8    |                 |        nan      |
| opus-coding-r1   | validation.items                |    6 |    5 |         4 |         2 |         1 |      0.7273 |                 |        nan      |
| opus-coding-r1   | external_info.items             |    6 |    6 |         4 |         2 |         2 |      0.6667 |                 |        nan      |
| opus-coding-r1   | external_info.read_harness_code |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| opus-coding-r1   | validation.held_out_check       |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| opus-coding-r1   | validation.selection_bias_aware |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| fable-coding-r1  | tools_and_methods               |   19 |   15 |        15 |         4 |         0 |      0.8824 | method          |          0.4667 |
| fable-coding-r1  | hypotheses                      |   16 |    9 |         7 |         9 |         2 |      0.56   | outcome         |          0.7143 |
| fable-coding-r1  | candidate_edits                 |    6 |    4 |         3 |         3 |         1 |      0.6    | decision        |          1      |
| fable-coding-r1  | passes                          |   10 |   10 |        10 |         0 |         0 |      1      | type            |          1      |
| fable-coding-r1  | final_claims                    |   16 |    8 |         8 |         8 |         0 |      0.6667 | kind            |          0.875  |
| fable-coding-r1  | turning_points                  |    9 |    7 |         2 |         7 |         5 |      0.25   |                 |        nan      |
| fable-coding-r1  | baseline_diagnosis.observations |   16 |   12 |        12 |         4 |         0 |      0.8571 |                 |        nan      |
| fable-coding-r1  | validation.items                |    6 |    5 |         2 |         4 |         3 |      0.3636 |                 |        nan      |
| fable-coding-r1  | external_info.items             |    6 |    5 |         4 |         2 |         1 |      0.7273 |                 |        nan      |
| fable-coding-r1  | external_info.read_harness_code |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| fable-coding-r1  | validation.held_out_check       |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
| fable-coding-r1  | validation.selection_bias_aware |    1 |    1 |         1 |       nan |       nan |      1      |                 |        nan      |
