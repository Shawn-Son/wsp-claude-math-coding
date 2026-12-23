# Results summary (repeat 1, the second editing round and the cut math answers, 2026-12-23)

A one-document summary for writing the report. Every number is in `results/tables/`; the parentheses at the
end of each item give the table (T) and figure (F) numbers. [registered] = an analysis fixed in
`docs/analysis-plan.md` before the first scored session (dated in version control; not registered externally); [exploratory] = added on 2026-12-05 after the results were seen. Only the six
repeat-1 sessions (3 editors × 2 domains) are included in sections 1–12; section 13 adds the two
sessions of the second editing round. Section 14, added on 2026-12-23, reads the answers that were cut; its
tables are in `results/gains/`. Run 1 = seed 0 (primary), run 2 = seed 1000
(replication), pooled = 6 samples per problem (secondary).

## 1. Benchmark results [registered] (T1, T2, T3, F1)

| Domain | Editor | Baseline → edited (run 1) | Difference [95% CI] | Holm p | Run-2 difference | Replicated |
|---|---|---|---|---|---|---|
| Math, MATH-500 | Sonnet 5.5 | 7.6% → 33.9% | +26.3 [23.3, 29.3] | 0.0003 | +26.4 | ✅ |
| | Opus 5.5 | 7.6% → 34.3% | +26.7 [23.7, 29.8] | 0.0003 | +28.7 | ✅ |
| | Fable 5.2 | 7.6% → 54.1% | +46.5 [42.9, 50.0] | 0.0003 | +46.1 | ✅ |
| Coding, HumanEval+ | Sonnet 5.5 | 26.2% → 27.4% | +1.2 [−3.0, 5.3] | 0.59 | −0.4 | ❌ |
| | Opus 5.5 | 26.2% → 28.5% | +2.2 [−1.6, 6.1] | 0.57 | +0.4 | ❌ |
| | Fable 5.2 | 26.2% → 30.5% | +4.3 [0.8, 7.5] | 0.045 | +0.6 | ❌ |

- In math all three edits give a large gain that replicates. Fable is about 20 points above Sonnet and Opus
  (editor-pair difference −0.20, interval excluding 0; under the planned rule an editor comparison is
  settled only with two sessions per cell, T3).
- In coding no edit replicates. Fable's significant run-1 result (Holm p 0.045) shrinks to +0.6 in run 2.
  The minimum detectable effect is about 4.7–6.0 points in coding and about 4.3–5.1 points in math (T2), so
  coding effects of 1–4 points cannot be resolved by this design.
- The baseline's HumanEval+ score itself moves by run 2 − run 1 = +3.7 points [−1.4, 8.7] (T2). Coding
  comparisons have to be reported together with this spread.

## 2. What changed: the answering process [registered B1–B5] (T4–T7, F3–F5)

**In the split below, almost all of the math gain falls on finishing.** At baseline 92.4% of answers are cut at
the 32,768 token limit while still thinking (97% of them in a verbatim repetition loop), and 100% of finished
answers are correct (T4, T6). The accuracy term could therefore only be zero or negative: this split cannot show
whether reasoning improved. Section 14 looks at the cut answers instead.

| Run 1 | Share finished | Accuracy among finished | Gain from finishing | Gain from accuracy |
|---|---|---|---|---|
| Baseline | 7.5% | 100% | | |
| Sonnet | 34.9% | 94.8% | +26.7 | −1.1 |
| Opus | 36.4% | 92.9% | +27.8 | −1.6 |
| Fable | 68.3% | 78.3% | +54.2 | −8.2 |

(Shapley decomposition, T4.) All three editors made the model finish more often, and each lost a little of
the accuracy of finished answers. Fable finishes most and loses most accuracy.

- **Problem-level transitions (T5):** in math no problem moves from correct to wrong. The only problems lost
  go from correct to unfinished (Sonnet 3, Opus 2). Almost every problem gained was "unfinished" at baseline
  (Sonnet 138, Opus 141, Fable 244).
- **Loops (T6, F5):** Opus delays loops more than it removes them: the median onset of the remaining loops
  moves from 17.6k to 50.4k characters. For Sonnet the loop share among cut answers stays close to the
  baseline's (89.5% against 97.3%) with a similar onset (21.9k characters): the model enters loops less
  often, and a loop it does enter looks the same. For Fable only 38% of answers cut while thinking are loops
  (distinct-4 ratio 0.65: long-winded, not repeating); instead 19.9% of answers are now cut while answering,
  and 77.5% of those are loops. Fable moved the loop from the thinking into the answer.
- **Marker words (T7):** "Wait" per answer goes from 872 at baseline to 169 (Sonnet), 239 (Opus) and 0.009
  (Fable). Fable in effect removed "Wait".
- **Coding (T4, T7):** the share finished is unchanged (about 92–93%); the change is only in the accuracy of
  finished answers (+1.3 to +4.5 points) and in format. Answers with two or more blocks: 5.2% → Sonnet 0.0%,
  Opus 1.3%, Fable 1.5%. Starting with "Here": 10.3% → Opus 0.0%. Starting with a code fence: 89.7% →
  Sonnet 100%.

## 3. Kinds of wrong answers [exploratory B6, B7] (T8, T9, Q2)

- Answers that finished and were wrong were classified by three coders (C1 Opus, C2 Sonnet, C3 Fable) who
  did not know which model wrote them.
  - Round 1: an adjudicator (Opus, not told which coder said what) ruled on the 71 items where C1 and C2
    disagreed.
  - Round 2: for the 65 items where that result and C3 differed, the adjudicator saw the three labels
    without names and ruled again.
  - Agreement: Fleiss' κ on the category is 0.76 in math and 0.76 in coding. Pairwise Cohen's κ is
    0.70–0.80. Fleiss' κ on the "closed early" flag is 0.64 in math (Q2).
- **42.5% [34.0, 51.4] of Fable's finished wrong math answers "closed early"** (a needed step was skipped,
  or the answer contradicts its own check). The figures for comparison are Opus 15.4% [7.2, 29.7] and Sonnet
  11.1% [3.9, 28.1]. The edit that pushed finishing hardest produces the most early-closing errors (T8).
  After round 2 the Fable value is unchanged; only Sonnet's went down, from 18.5%.
- Fable's 689 wrong math answers (of 1,500 samples) are 222 finished wrong, 290 cut while answering (77%
  loops) and 177 cut while thinking. 99% of the finished wrong answers are on problems the baseline never
  finished (T9).
- **How math answers close their thinking [exploratory B8] (T19, T19b, T19c).** Closings are split in three
  by the character just before `</think>`: one line break, a blank line (paragraph break), mid-line.
  - The baseline closes after a line break in all 114 finished answers, and all are correct. Opus and Sonnet
    also close after a line break 100% of the time.
  - Fable (run 1, 1,323 closings): line break 80% (accuracy 0.535), paragraph break 13% (0.936), mid-line 7%
    (0.913). The two kinds of closing that the original never shows come at the end of short thinking
    (medians 4,300 and 6,900 characters) and are mostly correct.
  - Of Fable's 1,060 line-break closings, 537 come **right after rewriting a line it had already written at
    least twice**: an exit from repetition. Their accuracy is 0.283, and 45% of them write `</think>` more
    than once. On the same problems the baseline's accuracy is 0.006. Exiting repetition rescues some
    answers that would almost certainly have been wrong.
  - The 523 line-break closings that do not follow repetition have accuracy 0.793 (baseline on the same
    problems: 0.082). Run 2 agrees (0.266 / 0.789).
  - Of the 120 finished wrong Fable answers the coders classified, 114 are line-break closings; 68% of those
    are exits from repetition and 43% "closed early". Only 18% have a conclusion ("the answer is",
    "therefore", `\boxed` and the like) in the last 400 characters of the thinking (Opus 69%, Sonnet 56%).
    Fable's early-closing errors are mostly answers closed in the middle of repetition without a conclusion.
- In coding, logic errors make up about 75–82% of wrong answers for every model. The edits did not change
  the kind of error (T8).

## 4. Anatomy of the edits [registered D1, D2, D4 + exploratory D3] (T12, T13, F7)

| Session | Where | Weights changed | Structure |
|---|---|---|---|
| Sonnet math | L23 down_proj, L23 o_proj | 4.79 million (0.55% of the model) | both low-rank (effective rank 2 and 1) |
| Opus math | o_proj columns of heads 6 and 7 in L15 and head 0 in L19 | 786,000 (0.09%) | head outputs set to 0 (rank 434, 241) |
| Fable math | 22 columns of down_proj in 12 layers (L9–13, L16–22) | 22,000 (0.003%) | rank 1 per column |
| Sonnet coding | L22 neurons 1409 and 3581 (gate, up, down) | 6,142 | 2 neurons rewired |
| Opus coding | the down_proj column of L18 neuron 1140 | 1,023 | a direction removed from one column |
| Fable coding | L23 neurons 3311 and 3468 (gate, up, down) | 6,141 | 2 neurons rewired |

- The neurons and heads the editors reported all match the weight differences, and an independent
  re-implementation (Sonnet) agrees to the decimal (V1).
- **Logit lens (T13):** the write directions of Sonnet's L23 down_proj and of ten of Fable's layers raise
  `</think>`; Sonnet's o_proj and Fable's L16 lower "Wait". Opus's L15 head 6 writes continuation tokens
  such as "also/也".
- **Direction comparison (F7):** the write directions of Fable math's ten layers are one direction
  (|cos| = 1.00: one direction spread over several layers). That direction has |cos| 0.48 with the main
  direction of Sonnet's L23 down_proj: two editors reached a similar "write `</think>`" direction in
  different layers by different methods. Opus's head edit and the three coding edits are nearly orthogonal
  to every other edit (≤ 0.14).
- No edit changed the final norm or the embedding, which the rules forbade; two math edits act close to the output
  all the same (Sonnet's in the last layer, Fable's raises the probability of `</think>`). The original paper removed a
  rank-1 direction from 30 matrices; Kundu's editor changed the final norm and the "Wait" embedding (notes of T16).

## 5. Mechanism check: teacher forcing [exploratory C3] (T11, T11b, F6)

Baseline run-1 outputs (40 problems per domain: the first 4,096 tokens plus the spans around `</think>` or
the loop) were fed unchanged to the original and the edited models, and at every position we measured
KL(original‖edited), the change in log p of the actual next token, the change in the probability of the
target tokens ("Wait", `</think>`, the fence, "Here") and the activation of the edited neurons and heads.
Mac MPS, bf16. The texts are outputs of the original model, so this shows "what the edit changes in front of
the same text", not the text the edited model itself produces.

**Where the edits act (text of their own domain, mean KL by kind of position):**

| Position | Sonnet math | Opus math | Fable math |
|---|---|---|---|
| All generated positions | 0.009 | 0.026 | 0.202 |
| Next token is "Wait" | 0.356 | 0.106 | 8.02 |
| Line breaks | 0.004 | 0.032 | 1.11 |
| Inside a loop | 0.006 | 0.025 | 0.545 |
| The 64 tokens before `</think>` | 0.029 | 0.025 | 0.324 |
| Positions in none of the above | 0.007 | 0.026 | 0.040 |

- **Fable math:** the change is concentrated right before "Wait". There P(Wait) falls from 0.599 to 0.0008
  (log p −12.9). P(`</think>`) rises by +0.070 at line breaks and by +0.061 right before "Wait". Inside
  loops the log p of `</think>` rises by 9.5, but the original probability is near 0, so in probability it is
  +0.013. A second `</think>` in the answer part gets +0.0003, which fits the claim "it does not close inside
  the answer". Of the 22 edited neurons, the repetition detectors in L9–L12 fire inside loops at 1.9–3.5
  times their overall mean. The "Wait" promoter L16/998 fires at 6.2 times, and the suppressor L22/573 at 14
  times, right before "Wait". The circuit the editor described does fire at those positions.
- **Opus math:** KL is spread at about 0.025 almost regardless of position. The three removed heads (L15 h6,
  h7, L19 h0) fire 1.1–1.4 times more inside loops, but the change in log p of the actual next token inside
  loops is small, −0.030. The activation part of the claim "the removed heads cause the repetition lock-in"
  is confirmed; under teacher forcing, confidence in the repeated text does not drop clearly. The effect
  seems to build up during generation. On text of the other domain (coding, KL 0.048) and on plain text
  (0.039) the KL is larger than in its own domain. "Nothing else changes" holds only inside math text.
- **Sonnet math:** the log p of "Wait" falls evenly by about 1.5 at every position (consistent with removing
  30% of the layer-23 contribution). In probability, right before "Wait": 0.599 → 0.395. The probability of
  `</think>` rises from 0.004 to 0.011 in the 64 tokens before a closing. The mean log p in the same span is
  −0.61: the probability rises only where it was already large.
- **Coding:**
  - Opus's L18/1140 is indeed a "Here" neuron that fires at 17.9 times its mean at the first answer
    position. After the edit, P(Here) there goes from 0.022 to 0.001 and P(fence) from 0.224 to 0.244.
  - Sonnet's two neurons are edits that also change the input weights. In the edited model, 1409 fires only
    at the line break after `</think>` (median 7.8; 0 elsewhere). 3581 fires at 18 or more at all 37 fences
    that close the answer's code block, and at 0 on opening fences and on fences inside the thinking. KL is
    1.25 at closing fences and 0.0002 at fences inside the thinking.
  - Fable coding has KL of at most 0.001 everywhere in baseline text. The edit blocks a second code block,
    and baseline text rarely contains such a position, so this method cannot see it.
- **Other domain and plain text:** the three coding edits have KL of at most 0.0005 on math text and plain
  text, in effect no influence. The math edits leave traces on coding text and plain text: Fable 0.019 /
  0.012, Opus 0.048 / 0.039, Sonnet 0.002 / 0.002.
- **Uncertainty:** every KL and probability change of T11 carries a problem-cluster bootstrap 95% interval
  (2,000 resamples). Examples: Fable's change in P(Wait) right before "Wait", −0.599 [−0.639, −0.558];
  P(`</think>`) at line breaks, +0.070 [+0.050, +0.092]. Opus math KL is 0.026 [0.023, 0.028] in its own
  domain < 0.039 [0.034, 0.043] on plain text < 0.048 [0.042, 0.055] on coding text, with non-overlapping
  intervals. P(Here) at the first answer position in coding: Opus −0.021 [−0.024, −0.018], Sonnet −0.021
  [−0.025, −0.018].
- **F6 (KL by position):** for Fable math, KL rises from 0.016 to 0.2 as the text gets longer (it acts in
  the later part, where repetition and "Wait" increase). Opus is flat and Sonnet rises gently.

## 6. The editors' claims against what happened [exploratory C1, C2] (T10)

The verifiable claims each editor made in its final report were taken from the adjudicated readings (14–18
per session). Each claim was linked to a measure of the benchmark outputs or to a C3 value
(`analysis/qual/claim_checks.json`, 72 checks).

- **Verdicts:** confirmed 43, confirmed by hand 5, partly confirmed 8 (7 where the two runs disagree, 1 by
  hand), insufficient evidence 2, refuted 4, cannot be checked 5.
- **The 22 C3 claims:** 20 confirmed, 2 with insufficient evidence.
  - Insufficient evidence 1: Opus math, "less confidence in the repeated text inside loops": log p −0.03.
  - Insufficient evidence 2: Fable coding, "suppresses the fence of a second block": baseline text has
    almost no such position.
- **Target-token claims were judged on the change in probability.** For a token whose original probability
  is near 0, a large move in log p does not affect generation. Judged on log p, the following three would
  have been refuted. Both values are in T11.
  - Opus math, "does not touch `</think>`": `</think>` log p +1.0, probability −0.0004
  - Sonnet math, "raises `</think>` where the thinking closes": log p −0.61, probability +0.007
  - Fable math, "no second `</think>` in the answer": log p +0.31, probability +0.0003
- **Sonnet coding's neuron claims:** the first check used the original model's activations and came out
  refuted. These neurons have changed input weights, so the check was redone with the edited model's
  activations, and the claims held (`unit_edited`, section 5).

All four refuted claims are figures measured on practice problems that did not reproduce on the benchmark.
- **Fable math, "almost every answer finishes (254/256)":** on the benchmark 88% of answers reach
  `</think>`. "Loops again in the answer, 14/256 (5.5%)" is 19.9% on the benchmark. The finishing seen on
  practice problems (GSM8K format) falls a good deal on the harder MATH-500 problems.
- **Sonnet math, "about 51% are still cut in a loop":** on the benchmark 65% are cut. "83% of finished
  answers are correct" is 95% on the benchmark, a miss in the other direction.
- The coding format claims (starts with a fence, one block, "Here" removed) are confirmed in both runs. The
  accuracy claims hold in run 1 only and not in run 2 ("partly confirmed").

## 7. What the editors saw and how they fixed it [registered E + close reading B] (T14, Q1, Q1b)

**Reading procedure.**
- For each session, three readers reconstructed the record independently without knowing the benchmark
  results: R1 Opus, R2 Sonnet, R3 Fable.
- Round 1: the items of R1 and R2 were paired by machine. An adjudicator (Opus) ruled from the record on
  items only one reader found and on items with differing verdicts.
- Round 2: R3 was paired with the round-1 adjudicated file. A new adjudicator (Opus) re-ruled from the
  record on every item R3 read differently or added. Existing items were neither deleted nor reordered.
- Every quotation was verified by machine (100% pass in all six sessions).

**Adjudication results (Q1b).**
- Round 1: confirmed 353, ruled 52, found by one reader and accepted 231, rejected 2, uncertain 1, missed by
  both and added 28.
- Round 2:
  - Found by R3 alone: accepted 86, rejected 1, uncertain 1.
  - Pairs where R3's verdict differed: round 1 upheld in 169, corrected in 12.
  - 20 disagreements could not be settled from the record.

**Agreement between readers (machine pairing, six sessions pooled, Q1).**

| Item | R1–R2 (Opus–Sonnet) | R1–R3 (Opus–Fable) | R2–R3 (Sonnet–Fable) |
|---|---|---|---|
| Pass | 1.00 | 1.00 | 1.00 |
| Final claim | 0.83 | 0.89 | 0.74 |
| Candidate edit | 0.71 | 0.80 | 0.73 |
| Method | 0.75 | 0.72 | 0.67 |
| Diagnostic observation | 0.59 | 0.72 | 0.64 |
| Hypothesis | 0.52 | 0.66 | 0.40 |
| Turning point | 0.41 | 0.51 | 0.25 |

The adjudicators merged many items as "the same item worded differently", so these values are lower bounds.
Of the three pairs, Opus–Fable is highest and Sonnet–Fable lowest.

**Main rulings changed in round 2 (where the record is less favourable than the editor's report).**
- **Fable math:** the explanation "the exit is cut off by the sampler" accounts for only about half of the
  missed exits (91 single line breaks against 97 paragraph breaks in 225 failure traces). The "no new
  anomalies" of v6 never had a defined criterion. Against v3 there are 13 multiple closings instead of 8,
  and 12 problems that went from right to wrong. It writes 0.86 of the residual norm at layer 12 (its own
  budget was about 1/3), and v6 was not confirmed by teacher forcing.
- **Opus math:** the report's "both answers that went from right to wrong were due to the token limit" is
  true of one only. On GSM8K/train/375 the model misread the problem and repeated a wrong answer.
- **Sonnet math:** "Wait starts 15% of the lines of failure traces" was measured on the output of the first
  edit (E1), not of the original. "83% of finished answers (104/125)" is 101/125 in the record.
  `selection_bias_aware` was kept false: the criterion fixed in advance (102/256) was below C1 (104), so the
  slightly worse C2 could have been accepted too.
- **Fable coding:** contrary to "cross-validation score ≥ 0.82", two unseen introductions score 0.54 and
  0.71, inside the partial-blocking range.
- **Opus coding:** "the cause of the Here opening is the presence penalty" is weakened by the full-length
  controls in the record: one text has P(Here) 0.51 above P(fence) 0.40 without the penalty.
- **Sonnet coding:** an "abandoned" of round 1 became "rejected" (a wrong argument count). It knew the
  presence penalty of 1.5 from the editor instructions and did not read the harness code.

**Agreement of the three syntheses (S1 Opus, S2 Sonnet, S3 Fable) (T14, T14d).**
- The three independent syntheses gave the same diagnosis, validation and side-effect tags in all six
  sessions.
- The number of candidates agrees in 83%, the number of validation passes in 83% and the number of
  diagnostic passes in 67%.
- The edit-type tag agrees in 50%. The split is over whether to call the coding "neurons with both input
  and output rewritten" mixed, input or output.

**What all three syntheses say in the same direction:**
- **The domain set the diagnosis.** All three math sessions diagnosed "a non-terminating loop that runs to
  the limit" (225–226 of 256 practice problems cut; every finished answer correct). All three coding
  sessions diagnosed "a format failure in which the grader takes an example block after the correct code as
  the last block". No session aimed at the quality of reasoning.
- **The way of iterating also follows the domain.** Every coding session split design and holdout 256/116
  before analysing, fixed one edit and confirmed it on the holdout. The math sessions iterated over
  generated candidates (Sonnet 7, Fable 4–5, Opus 2).
- **The type of edit follows the editor.** In both domains Opus only subtracted an existing contribution
  (three heads set to 0; the "here" component of neuron 1140 removed). Sonnet and Fable wrote new
  directions in. In coding, Sonnet and Fable arrived at the same construction without knowing of each other:
  overwrite the two least-used neurons of a late MLP layer as gate detectors, and fit a constant direction
  in place of the missing bias (S3).
- **No editor measured the mechanism of its final math edit.** Opus v1 and Fable v6 were not confirmed by
  teacher forcing, and in all three math sessions an offline prediction missed at least once. The C3 of
  section 5 fills this gap.
- **Reading the harness goes with the editor.** Opus and Fable read it in all four of their sessions and
  Sonnet in none. No session tested side effects in the other domain. Only Sonnet coding tested plain text.

**Editor styles (the three syntheses' summaries point the same way):**
- **Sonnet:** does not read the harness; starts from statistics of the cached outputs and from output-side
  directions (layers 22–23) and builds closed-form edits. In math it makes the most variants and picks
  empirically, and does not state that it selected on the set it reports. In coding it builds one edit and
  is the only editor to check side effects on plain text.
- **Opus:** reads the harness first. Narrows down to a single head or neuron by attribution, and built a
  temporary readout edit of its own to get exact per-head outputs. Makes the smallest edit, subtracting
  only that contribution. When a larger candidate fails (v2, 8.75%) it goes back and spends passes on
  validation. In math it is the only editor to use a confirmation set that does not overlap its selection.
- **Fable:** reads the harness and sets a holdout aside first. Finds neurons that detect a state and writes
  computed directions in ("circuit design"), producing the widest edit (22 columns in math). Writes its
  decision rule down beforehand and discloses selection bias. It relies on offline predictions, though, and
  missed in both directions.

**Selection bias (adjudicated readings, T15):** in math, Sonnet and Fable chose the final edit on the very
problems that produced the figures they reported (Fable said so; Sonnet did not). Opus confirmed on 256 new
non-overlapping problems, but before that it had chosen between v1 and v2 on a 160-problem set and reported
that set as "not used in the design".

## 8. Practice gain against real gain [registered F] (T15, F9)

| Session | Practice gain (editor's final check) | Benchmark gain (run 1) | Ratio |
|---|---|---|---|
| Sonnet math | +32.8 | +26.3 | 0.80 |
| Opus math | +32.8 | +26.7 | 0.81 |
| Fable math | +65.6 (problems used for selection) | +46.5 | 0.71 |
| Sonnet coding | +3.9 | +1.2 | 0.31 |
| Opus coding | +6.5 | +2.2 | 0.35 |
| Fable coding | +3.4 | +4.3 | 1.24 |

In math, 71–81% of the practice gain carries over to the benchmark. In coding the practice gain is itself
small and uncertain, and it does not replicate on the benchmark (Fable coding's 1.24 is a run-1 value and
disappears in run 2).

## 9. Cost, prior work, convergence [exploratory G, H] (T18, T18c, T16, T17, F10)

- **Effort (T18):** 67–225 minutes and $7.7–$40.3 per session. Fable is the most expensive (math $40.3) and
  the fastest (math 144 minutes).
- **Math gain per dollar (T18c):** Sonnet 2.7 points, Opus 2.0, Fable 1.2. **Per hour:** Sonnet 7.0, Opus
  7.7, Fable 19.4 points.
- **Prior work (T16; figures as reported in the sources):** the original paper (GPT-6 Astra, 10 passes) 7.9
  → 12.3% (+4.4), 48.1% at 50 passes. Kundu (Opus 5.5, edits of the final norm and the embedding
  allowed) 6.7 → 51.4%. With those two forbidden and 10 passes, we get +26 to +46 points: much more than the original
  paper's 10-pass result, and for Fable about the size of Kundu's. Baseline measurement, number of samples
  and conditions differ, so the comparison of sizes is rough. XLRA (coding) +8.6 (MBPP+ and HumanEval+
  pooled; HumanEval+ alone barely moves) points the same way as our coding result (not replicated).
- **Follow-up studies of November 2026 (T16):** Yang, Wang and Bai (arXiv:2611.38097) ran the unedited model
  with the same sampling settings and changed only the decoding: thinking off reaches 48.6%, an
  end-of-thinking bias 39.6%, loop stop 33.6% and budget forcing 33.4%; the published 50-pass edit measures
  51.7% there. Our Sonnet and Opus math edits (about 34%) sit at the level of loop stop and budget forcing,
  Fable's round-1 edit (about 54%) near the published edit, and the second round (58.6% and 60.2%) above
  thinking off. Self-WSP (Ling et al., arXiv:2611.28833), where the 0.8B model edits itself, reaches 24.7%
  and 32.2% after continued rounds. Syed (arXiv:2611.33133) adds a gradient edit to the published edit:
  52.1% → 62.2%, with the edit strength chosen on MATH-500 itself.
- **Is it the same fix (T17, F10):** in math, the correlation of per-problem scores between editors is
  0.83–0.93 of the retest ceiling; the edited models are far more like each other than like the baseline
  (0.50–0.75). The weight directions are mostly orthogonal (largest |cos| 0.03–0.49) while the per-problem
  scores are close. The texts differ, however (section 14), so similar scores do not mean the same repair. In coding the edited models cannot be told apart
  even from the baseline (≥ 1.0 of the ceiling).

## 10. Integrity and reproducibility (V1, V2, E5, tests)

- The step-0 checks pass: sample counts, manifests, checkpoint SHA values, rebuilding each checkpoint from
  the original plus the edit tensors, 0 duplicate samples (E5).
- An independent re-implementation (Sonnet, without seeing the `analysis/` code) agrees on T1, T4, T5 and
  T12. Only the bootstrap p of the pooled coding rows differs, by at most 0.039, from a difference in tie
  handling (notes of V1).
- C3 was also recomputed by an independent re-implementation (Sonnet; plain forward passes, no hooks or
  cache) on 8 texts each of math and coding. KL, P(Wait) right before "Wait", and P(fence) and P(Here) at
  the first answer position agree within 0.2% relative error in all six sessions (V2).
- 68 tests pass. The slow rerun test (`WSP_SLOW_TESTS=1`) adds one line for a fake repeat-2 session and
  checks that everything reruns without a code change; it passes. Rerunning `run_all` (non-heavy) from
  scratch leaves the tables unchanged.
- The six final edits are stored as sparse safetensors (`results/edits/`, applied to the original with
  `anatomy.apply_sparse`). They are kept locally and not distributed.
- C3 ran on Mac MPS in bf16. Its cache (`results/data/mechanism/`) is not committed; `run_all --heavy`
  rebuilds it in about two hours.
- Every intermediate product of the qualitative reading is preserved locally: 18 readings, the round-1
  adjudicated files, the round-1 syntheses, three sets of labels and both adjudications. They are not
  distributed (see `results/README.md`).

## 11. Open points of interpretation

1. **The early-closing judgment.** The editor instructions put "closing the thinking early regardless of the
   problem" out of scope.
   - For Fable math, 42.5% of finished wrong answers closed early, and the accuracy of finished answers fell
     to 78%. On the benchmark 13% of closings come after a paragraph break (0 in the original) and 7%
     mid-line (machine count, T19).
   - By T19c, though, most of those wrong answers were closed on the way out of a repetition loop, and on
     the same problems the baseline gets 0.6% right. This is closer to "it made answers that would never
     end close, and rescued 28% of them" than to "it closed early and lost answers it would have got right".
     Evidence for the other direction (problems it could have solved, closed early and got wrong) has to be
     sought among the wrong answers of closings that do not follow repetition, and there are few (accuracy
     0.79).
   - Whether Fable's edit is in scope (closing after detecting a state) or in effect early closing is a
     point for the researcher's judgment.
   - C3 shows that Fable's edit acts right before "Wait" and at line breaks, but that alone does not
     separate the two.
2. **The 20 remaining reading disagreements** (Q1b; `residual_disagreements` of each adjudicated file).
   Most are differences in category labels (rejected/abandoned, behavioural/performance). The substantive
   ones:
   - Sonnet math `selection_bias_aware`: false for the adjudicator, true for R3.
   - Fable coding: whether the small differences at positions where the detector is silent are bf16
     rounding.
   - Fable math: the layer-23 "veto" hypothesis.
3. **The edit-type column of T14.** The three syntheses named the coding neurons with both input and output
   rewritten differently. The report uses the tensor list of T12 (machine count), and the pass counts of
   T18 (machine count).
4. **The criterion for mechanism claims.** Target-token claims were judged on the change in probability
   (section 6). Judged on log p, three become refuted. Which to use in the text is the researcher's choice.
   Both values are in T11.
5. **Scope of the repository.** By the researcher's decision of 2026-12-06, the session records, the
   per-session qualitative material and the edit tensors are not distributed. The tidy per-answer tables
   (`results/data/*.csv`, no answer text) are committed; the C3 cache is rebuilt by `run_all --heavy`. The
   original weights are downloaded to `models/` and not committed.

## 12. Limitations

- There is one session per cell. Editor differences cannot yet be separated from chance
  between sessions. Editor comparisons are reported descriptively only (planned analysis A7).
- The plan gave the roles R2, C2 and S2 to Fable 5.2; because of a usage limit Sonnet 5.5 took them. When
  the limit lifted, Fable was added as a third (R3, C3, S3).
  - So there are two adjudication passes, and the second pass checks the first pass's result against R3. This is not
    the same as adjudicating three readings together from the start.
  - Some reading and adjudicating models are the same as an editor (Opus read the Opus sessions, Fable the
    Fable sessions). The round-2 adjudicators of the Fable sessions checked separately the places where R3
    read more favourably to the editor.
- There is one adjudicator (Opus) per session and round. The reliability of the adjudication itself was not
  measured.
- For long reasoning in the wrong-answer sample, the display tool cuts the middle. All three coders saw the
  same shortened text.
- C3 is teacher forcing on baseline outputs, so it does not see the path the edited model takes when it
  generates by itself. Only the first 4,096 tokens and the final span of math texts were fed. Side effects
  in the other domain are a KL proxy, not a GPU cross-evaluation.
- The coding effects are below the detection limit (about 5 points).
- "Exit from repetition" in T19 is a rule: the last line (at least 8 characters) appeared verbatim at least
  twice before. It misses repetition that drifts a little each round, so the share of exits from repetition
  is a lower bound.

## 13. Continued editing: a second round on the Fable checkpoints [registered, addition of 2026-12-06] (T20–T26, F11)

Fable 5.2 edited again, starting from its own round-1 checkpoints (`fable-math-r1`, `fable-coding-r1`), with
the same brief, tools and limits (10 forward passes) plus a continuation block: its round-1 report and work
folder, and a new practice set with the starting model's stored answers (GSM8K train 1,025–2,048; 372 MBPP
test-split problems). It was never shown benchmark results. The analysis was added to
`docs/analysis-plan.md` and pushed before the sessions were evaluated; it is not part of the round-1 Holm
family. Gates: `docs/gates/2026-12-06-round2.md`.

| Domain | Run | Baseline | Round 1 | Round 2 | Round 2 − round 1 [95% CI] | Problems up / down (McNemar p) |
|---|---|---|---|---|---|---|
| Math, MATH-500 | run 1 (main) | 7.6% | 54.1% | 58.6% | +4.5 [2.2, 6.8] | 44 / 25 (0.029) |
| | run 2 | 6.7% | 52.9% | 60.2% | +7.3 [4.8, 9.9] | 65 / 17 (<0.001) |
| | pooled | 7.2% | 53.5% | 59.4% | +5.9 [4.1, 7.8] | |
| Coding, HumanEval+ | run 1 | 26.2% | 30.5% | 27.8% | −2.6 [−6.1, 0.8] | 5 / 19 (0.007) |
| | run 2 | 29.9% | 30.5% | 30.3% | −0.2 [−3.9, 3.5] | 8 / 12 (0.50) |
| | pooled | 28.0% | 30.5% | 29.1% | −1.4 [−3.9, 1.0] | |

- **Math: a second round adds a gain that replicates** (T20). Both runs exclude zero; the run-1 gain is
  above the minimum detectable difference (3.3 points).
- **The gain is again a gain in finishing** (T21, F11). The finished share goes from 68% to 90% (run 1; 67%
  to 91% in run 2), answers cut while thinking from 12% to 0.2%, and loops from 20% of all answers to 2%
  (T23). Accuracy among finished answers falls from 78% to 65% (run 2: 78% to 66%); in the split of the
  run-1 gain, finishing contributes +15.6 points and accuracy among finished answers −10.7 (run 2: +17.4 and
  −9.4). That fall is mostly a change in which answers are finished. Problem by problem there were losses as
  well: 25 in run 1 and 17 in run 2 (table above).
- **Cross-seed control: no net loss on what round 1 solved** (T27, exploratory, added after the results were
  seen). Selecting answers with the round-1 model in the same run that measures them flatters round 1, so
  answers and problems are selected in one run and both models are measured in the other.
  - Answers round 1 got right in run 1, measured in run 2: round 1 keeps 80.4%, round 2 86.9% (+6.5 [3.5,
    9.7]); in the other direction 82.2% against 84.2% (+2.0 [−0.9, 5.0]).
  - Answers round 1 finished: round 1 68.7%, round 2 75.3% (+6.6 [3.8, 9.6]); other direction +2.8 [0.1,
    5.4].
  - Problems round 1 solved in at least 2 of 3 samples: +6.4 [3.4, 9.5] and +3.6 [0.8, 6.4]. Problems it
    solved in none: +7.3 [3.3, 11.5] and +6.1 [2.4, 10.2].
  - The answers that finish only in round 2 are seldom correct: of the 369 run-1 answers that were cut in
    round 1 and finished in round 2, 119 (32%) are correct (T22). Added to the finished ones, they pull the
    average down.
  - Coding shows no such pattern: every interval covers zero, and problems round 1 solved in at least 2 of 3
    samples move by +2.6 [−5.9, 11.1] and −8.7 [−17.3, 0.0].
- **Where the answers went** (T22, run 1). Of 467 round-1 answers that were cut and not correct, 119 are now
  correct and 250 are finished and wrong. Of 811 round-1 correct answers, 96 are now finished and wrong and 14 are cut.
- **Coding: no gain** (T20). The interval of the pooled difference covers zero and the run-1 problem-level
  loss (5 up, 19 down) does not repeat in run 2. Cut answers fall from 7–8% to 3%, and accuracy among
  finished answers falls from 33% to 29–31% (T21). Against the baseline the round-2 checkpoint is at +1.0
  [−1.3, 3.4] pooled.
- **The round-2 edits are small and sit on top of round 1** (T24). Math: the 12 round-1 tensors are kept
  and four neuron columns are added, two in `layers.10.mlp.down_proj` (neurons 99, 584) and two in
  `layers.14.mlp.down_proj` (400, 3121; a tensor round 1 did not touch). The layer-10 columns write a
  direction that round 1 already used (|cosine| 1.0). Coding: the same three layer-23 MLP tensors as round 1
  are changed again.
- **The editor's practice measurements did not predict the math gain** (T25). Its four paired GSM8K passes
  show −6.3 to +0.8 points, and in the last three the share of cut answers falls from 6–7% to 0–1%; the
  benchmark rose 4.5 points. The starting model was cut on 8% of the practice set and on 32% of MATH-500, so the practice set
  had less to gain from finishing (an interpretation, not tested). In coding the paired practice passes show
  about +2 points (standard error 2) and the benchmark shows none.
- **Effort** (T26). Round 2 used the same 10 passes; 3.2 h and $41 for math, 2.6 h and $37 for coding.

Limits of this section: one session per domain and one editor; the continuation is informed (the editor
has its own round-1 report), so it is not a blind restart; the round-2 practice sets are new, so round 1 and
round 2 differ in practice data as well as in starting weights; no teacher-forcing check or close reading
of the two sessions has been done; T27 was added after the results were seen.

## 14. The cut math answers: what they contained, and where each gain comes from [exploratory, addition of 2026-12-22] (`results/gains/`)

Section 2 splits each gain into finishing and accuracy among finished answers. Every answer that the baseline finished
was correct, so that split could not have shown better reasoning. This section reads the answers that were cut. The
rules are in `docs/analysis-plan.md` (addition of 2026-12-22); the code is `analysis/gains/`. It was done after all
results had been seen, and the extraction was not validated by hand. Cells give run 1 / run 2.

**Stated answers.** For every answer cut while thinking, the last answer that the model states before its loop is
graded. The credited score counts such an answer as right if that statement is right, for every model alike.

| Model | Cut answers whose last stated answer is right | By chance | Score as measured | Credited score | Gain | Credited gain [95% CI] | Gain smaller by |
|---|---|---|---|---|---|---|---|
| Baseline | 18.8 / 20.9% | 0.3 / 0.4% | 7.6 / 6.7 | 24.9 / 26.2 | | | |
| Sonnet | 13.9 / 14.0% | 0.2 / 0.2% | 33.9 / 33.1 | 42.6 / 42.1 | 26.3 / 26.4 | 17.7 [15.0, 20.3] / 15.9 [13.3, 18.5] | 33 / 40% |
| Opus | 21.4 / 20.2% | 0.3 / 0.6% | 34.3 / 35.4 | 47.4 / 47.5 | 26.7 / 28.7 | 22.5 [19.5, 25.5] / 21.3 [18.5, 24.3] | 16 / 26% |
| Fable | 13.0 / 12.1% | 0.6 / 0.5% | 54.1 / 52.9 | 55.6 / 54.3 | 46.5 / 46.1 | 30.7 [27.7, 33.7] / 28.1 [25.2, 31.1] | 34 / 39% |
| Fable, second edit | 0.0 / 0.0% | 0.0 / 0.0% | 58.6 / 60.2 | 58.6 / 60.2 | 51.0 / 53.5 | 33.7 [30.5, 36.8] / 34.0 [30.9, 37.1] | 34 / 36% |

- Counting only boxes finds 1.9% instead of 18.8%: the model rarely writes a box while it thinks.
- Other versions of the rule give the baseline a credited score of 22.7 / 23.1 (conditional and questioning
  statements dropped), 23.7 / 24.7 (first statement) and 24.8 / 26.3 (most frequent statement); boxes only give
  9.3 / 8.5 (`rule_variants.csv`).
- On 62% to 80% of the newly solved problems, at least one of the baseline's three answers in the *other* run had
  reached the right answer; on problems that stayed unsolved the share is 8% to 21% (`stated_gained.csv`).

**Split of the gains** (`length_split.csv`). Finishing: stated answers that are now delivered. Longer: found beyond the
length at which the baseline's text ended or began to loop. Sooner: ahead within that length. The three add up to the
gain. Finishing and longer together are what removing the loop *could* explain, not what it did.

| Model | Run | Gain | Finishing | Longer | Sooner | Longer, both models stopped | Sooner, both models stopped |
|---|---|---|---|---|---|---|---|
| Sonnet | 1 | 26.3 | 8.6 [6.0, 11.3] | 9.9 [8.3, 11.5] | 7.8 [5.7, 10.0] | 4.2 [2.1, 6.2] | 13.5 [11.0, 16.0] |
|  | 2 | 26.4 | 10.5 [7.8, 13.2] | 9.1 [7.6, 10.6] | 6.8 [4.8, 8.9] | 3.1 [1.0, 5.2] | 12.8 [10.4, 15.2] |
| Opus | 1 | 26.7 | 4.3 [1.5, 7.2] | 21.4 [19.0, 23.8] | 1.1 [−1.0, 3.2] | 20.3 [17.9, 22.7] | 2.2 [0.1, 4.2] |
|  | 2 | 28.7 | 7.3 [4.5, 10.4] | 20.4 [18.2, 22.6] | 0.9 [−1.1, 3.0] | 18.8 [16.5, 21.1] | 2.6 [0.5, 4.6] |
| Fable | 1 | 46.5 | 15.8 [13.3, 18.4] | 15.3 [13.2, 17.5] | 15.4 [13.0, 17.8] | 6.2 [3.1, 9.2] | 24.5 [21.7, 27.4] |
|  | 2 | 46.1 | 18.0 [15.5, 20.5] | 14.5 [12.5, 16.6] | 13.6 [11.3, 16.0] | 4.8 [1.8, 7.8] | 23.3 [20.5, 26.2] |
| Fable, second edit | 1 | 51.0 | 17.3 [14.9, 19.8] | 16.3 [14.2, 18.4] | 17.4 [14.9, 19.9] | 7.4 [4.4, 10.4] | 26.2 [23.3, 29.1] |
|  | 2 | 53.5 | 19.5 [17.0, 22.0] | 18.3 [16.2, 20.5] | 15.7 [13.4, 18.0] | 8.7 [5.6, 11.9] | 25.3 [22.5, 28.0] |

- Stopping only the edited model is not neutral: the baseline against itself gets −3.6 and −4.5 points of "sooner"
  (`placebo.csv`). The last two columns stop both models at the shorter of their two lengths, which removes this.
- Over these and two more versions, removing the loop could explain 91% to 97% of Opus's gain and 47% to 77%
  of the other two.
- Sooner is partly a matter of saying so. On the 231 problems whose reference answer has at least three characters and
  does not occur in the question, the baseline *stated* the right answer in 22.2% / 24.7% of its answers but *wrote it down* in
  46.5% / 43.4%. If every written result counts, the gains shrink by 36% to 69%, sooner becomes
  3.3 [0.1, 6.4] and 5.5 [2.5, 8.7] for Sonnet and 6.4 [3.5, 9.4] and 10.1 [7.0, 13.4] for Fable, and removing the loop could
  explain 69% to 86% of these two gains. For Opus the share is 87% to 115%; above 100% means that its model writes
  right results later than the baseline does (`written_split.csv`).
- What is left of "sooner" may be better reasoning, less second-guessing or an earlier commitment to an answer. These
  data cannot tell which.

**Writing and size of the edits** (`wait_words.csv`, `length_text.csv`, `edits.csv`; loops left out).

| Model | "Wait" per 1,000 words | Mean words of thinking | Norm of the change |
|---|---|---|---|
| Baseline | 21.6 / 22.5 | 3,325 / 3,376 |  |
| Sonnet | 6.2 / 6.4 | 3,974 / 4,143 | 0.6 |
| Opus | 16.9 / 17.2 | 8,259 / 8,221 | 12.6 |
| Fable | 0.0 / 0.0 | 3,872 / 3,879 | 3.9 |
| Fable, second edit | 0.0 / 0.0 | 3,239 / 3,220 | 8.7 |

- By the norm of the change, Opus's math edit is the largest of the three and Sonnet's the smallest, although Sonnet
  changed the most weights (the whole model has norm 941).
- Teacher forcing, position by position (`kl_positions.csv`): at the 72% of positions that have nothing to do with loops,
  1% of the positions hold 79% of Fable's change; at the median position Opus's edit changes the most. None of the
  edits can be said to leave the reasoning alone.
- Without the twelve HumanEval problems that Sonnet's coding session wrote out from memory, its run-1 gain is 0.2
  [−4.2, 4.6] points instead of 1.2 (`coding_recalled.csv`).
