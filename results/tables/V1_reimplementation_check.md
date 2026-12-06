Max absolute difference between the main tables and an independent re-implementation (Sonnet 5.5, written without seeing analysis/). All point estimates, intervals, McNemar p, T4, T5 and T12 agree (T12 top_sv_share differs by 2e-7: float64 vs float32 SVD). The only gap is the bootstrap p of the pooled coding rows (up to 0.039): pooled per-problem scores are multiples of 1/6, so many resampled means are exactly 0; the main code rounds means to 1e-12 and counts those ties on both sides, the re-implementation splits them by float noise.

| table   | column            |   rows |   max_abs_diff |
|:--------|:------------------|-------:|---------------:|
| T1      | score             |     18 |      5.551e-17 |
| T1      | baseline          |     18 |      0         |
| T1      | diff              |     18 |      5.551e-17 |
| T1      | lo                |     18 |      4.191e-13 |
| T1      | hi                |     18 |      4.797e-13 |
| T1      | p                 |     18 |      0.0388    |
| T1      | p_holm            |     18 |      0.0688    |
| T1      | mcnemar_p         |     12 |      0         |
| T4      | accuracy          |     16 |      0         |
| T4      | finished          |     16 |      0         |
| T4      | cut_thinking      |     16 |      0         |
| T4      | cut_answering     |     16 |      0         |
| T4      | acc_finished      |     16 |      0         |
| T4      | cut_correct       |     16 |      0         |
| T5      | problems          |     54 |      0         |
| T12     | changed           |     23 |      0         |
| T12     | relative_norm     |     23 |      0         |
| T12     | effective_rank_99 |     23 |      0         |
| T12     | top_sv_share      |     23 |      1.853e-07 |
| T12     | n_units           |     23 |      0         |
