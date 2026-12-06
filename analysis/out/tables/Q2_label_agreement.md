Error-type labels: C1 (Opus 5.5) vs C2 (Sonnet 5.5), both blind to which model wrote the answer. Cohen's kappa on the single category and on the separate early_closing flag.

| domain   | editor   |   n |   category_agree |   category_kappa |   early_agree |   early_kappa |
|:---------|:---------|----:|-----------------:|-----------------:|--------------:|--------------:|
| math     | all      | 186 |           0.8387 |           0.7763 |        0.8333 |        0.6157 |
| math     | fable    | 120 |           0.8417 |           0.784  |        0.775  |        0.5337 |
| math     | opus     |  39 |           0.8718 |           0.7988 |        0.9744 |        0.9078 |
| math     | sonnet   |  27 |           0.7778 |           0.64   |        0.8889 |        0.601  |
| coding   | all      | 240 |           0.9292 |           0.7999 |        1      |        1      |
| coding   | baseline |  60 |           0.9    |           0.7068 |        1      |        1      |
| coding   | fable    |  60 |           0.9    |           0.7517 |        1      |        1      |
| coding   | opus     |  60 |           0.9833 |           0.9503 |        1      |        1      |
| coding   | sonnet   |  60 |           0.9333 |           0.794  |        1      |        1      |
