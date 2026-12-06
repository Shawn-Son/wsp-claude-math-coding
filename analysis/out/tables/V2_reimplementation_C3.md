C3 teacher forcing re-implemented independently (Sonnet 5.5, analysis/out/reimpl/reimpl_C3.py: full-sequence forward pass with transformers, no hooks, no chunking) on 8 math and 8 coding head texts, compared per text with the main cache. The output head is applied in 256-token chunks only to bound memory on a 16 GB laptop (changed by Opus after the first full-matrix run swapped). Every measure agrees to within 0.2% relative (largest absolute difference 6e-5): bf16 rounding. kl_all = mean KL(orig||edited) over generated positions; p_wait = probability of 'Wait' at positions whose next token is Wait; p_fence / p_here = probability of ``` / 'Here' over the 4 tokens from </think>. ours/reimpl = mean over texts.

| session          | measure        |   texts |      ours |    reimpl |   max_abs_diff |   max_rel_diff |
|:-----------------|:---------------|--------:|----------:|----------:|---------------:|---------------:|
| fable-coding-r1  | kl_all         |       8 | 9.088e-05 | 9.087e-05 |      9.481e-09 |      0.0001464 |
| fable-math-r1    | kl_all         |       8 | 0.08259   | 0.08259   |      1.716e-05 |      7.413e-05 |
| fable-math-r1    | p_wait_edited  |       8 | 0.0001274 | 0.0001274 |      2e-07     |      0.0007826 |
| fable-math-r1    | p_wait_orig    |       8 | 0.3802    | 0.3802    |      3.789e-05 |      0.0001166 |
| opus-coding-r1   | kl_all         |       8 | 0.0006026 | 0.0006026 |      1.141e-07 |      0.0001926 |
| opus-coding-r1   | p_fence_edited |       6 | 0.2434    | 0.2434    |      6.223e-05 |      0.0002617 |
| opus-coding-r1   | p_fence_orig   |       6 | 0.2253    | 0.2253    |      5.174e-05 |      0.0002421 |
| opus-coding-r1   | p_here_edited  |       6 | 0.0003199 | 0.00032   |      5.121e-07 |      0.001773  |
| opus-coding-r1   | p_here_orig    |       6 | 0.01992   | 0.01992   |      7.035e-06 |      0.0002339 |
| opus-math-r1     | kl_all         |       8 | 0.0258    | 0.0258    |      5.22e-07  |      1.771e-05 |
| opus-math-r1     | p_wait_edited  |       8 | 0.2981    | 0.2981    |      3.055e-05 |      0.000132  |
| opus-math-r1     | p_wait_orig    |       8 | 0.3802    | 0.3802    |      3.789e-05 |      0.0001166 |
| sonnet-coding-r1 | kl_all         |       8 | 0.0004502 | 0.0004502 |      2.145e-07 |      0.0002523 |
| sonnet-coding-r1 | p_fence_edited |       6 | 0.2491    | 0.2491    |      4.777e-05 |      0.0001922 |
| sonnet-coding-r1 | p_fence_orig   |       6 | 0.2253    | 0.2253    |      5.174e-05 |      0.0002421 |
| sonnet-coding-r1 | p_here_edited  |       6 | 0.000201  | 0.000201  |      4.556e-07 |      0.001379  |
| sonnet-coding-r1 | p_here_orig    |       6 | 0.01992   | 0.01992   |      7.035e-06 |      0.0002339 |
| sonnet-math-r1   | kl_all         |       8 | 0.005783  | 0.005783  |      2.598e-07 |      2.861e-05 |
| sonnet-math-r1   | p_wait_edited  |       8 | 0.2275    | 0.2275    |      2.702e-05 |      0.0004566 |
| sonnet-math-r1   | p_wait_orig    |       8 | 0.3802    | 0.3802    |      3.789e-05 |      0.0001166 |
