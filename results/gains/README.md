# Where the math gains come from

Exploratory analyses of 2026-12-22 and 23 on the MATH-500 answers of five models: the unedited one (`baseline`), the
three first edits and Fable's second edit (`fable-math-r1-round2`). `s0` is run 1 and `s1000` is run 2. Method and
definitions: [`docs/analysis-plan.md`](../../docs/analysis-plan.md), addition of 2026-12-22. Main numbers:
[`SUMMARY.md`](../SUMMARY.md), section 14.

```bash
.venv/bin/python -m analysis.gains              # everything; needs the raw outputs under runs/ (not distributed)
.venv/bin/python -m analysis.gains --tables     # the files marked "yes" below, from the per-answer files; works from a clone
```

Shares, scores and gains are in percent and percentage points; `_lo` and `_hi` are the ends of a 95% interval (paired
bootstrap over problems, 10,000 draws).

## Per answer (no answer text)

| File | One row per | Columns |
|---|---|---|
| `loops.csv` | cut answer | `start`: character at which the loop begins, -1 without a loop; `published_start`: the same in `results/data/samples.csv` |
| `stated_per_answer.csv` | answer | for answers cut while thinking: `n_stated` stated answers before the loop; `last_right`, `any_right`, `last_box_right`; `control_last`: the last one graded against another problem's reference; `first_right_char`; `contains`: the reference occurs in the text (`long_reference`: it has at least 3 characters) |
| `length_per_answer.csv` | answer | `words`, `chars`: length without the loop; `think_words`; `statements`: word, character and right (1) or wrong (0) for every stated answer; `last_N`: the last answer stated within N words is right |
| `written_per_answer.csv` | answer to one of 231 problems | `written`: words up to the first place where the reference answer is written; `control`: the same for another problem's reference |

## Tables

| File | From a clone | Content |
|---|---|---|
| `stated_scores.csv` | yes | Scores as measured and credited, gains, share of cut answers whose last stated answer is right, control |
| `stated_cross_run.csv`, `stated_gained.csv` | yes | Problems grouped by how often the unedited model reached the answer in one run, scored in the other; newly solved problems that it had reached in the other run |
| `stated_by_level.csv`, `stated_position.csv` | yes | Share right by difficulty level; where the first right statement stands in the text |
| `length_split.csv` | yes | **The split of every gain** into `finishing`, `longer` and `sooner`, with four ways of matching lengths |
| `length_curves.csv`, `length_text.csv` | yes | Share right when every answer is stopped after N words; mean and median length |
| `written_split.csv`, `written_curves.csv` | yes | The same split when every right result that is written down counts (`counted` = `seen`), next to stated answers on the same problems (`stated`) |
| `placebo.csv` | yes | The split of the unedited model against itself: what an edit without any effect would show |
| `think_common.csv` | yes | Words of thinking on the problems that both models finish |
| `coding_recalled.csv` | yes | HumanEval+ gains without the twelve problems that one session wrote out from memory (with all 164: [`T1`](../tables/T1_outcomes.md)) |
| `rule_variants.csv` | no | Credited scores under other versions of the rule |
| `wait_words.csv` | no | "Wait" per 1,000 words, with and without the loops |
| `kl_positions.csv` | no | Teacher forcing: change of the predictions at the positions that have nothing to do with loops |
| `edits.csv`, `edits_tensors.csv` | no | Weights changed and norm of the change, per session and per tensor |

## Reading the split

*Finishing* counts right answers that a model stated but did not deliver, *longer* those found beyond the length at which
the unedited model's text ended or began to loop, *sooner* the lead within that length. Finishing and longer together
are what removing the loop could explain; better reasoning beyond that length would also count as longer. *Sooner* can
mean better reasoning, less second-guessing or an earlier commitment to an answer, and these data cannot tell which.
Loops are only found if they repeat word for word; looser repetition counts as reasoning and makes the unedited model
look slower.

The counts of loops differ slightly from `results/tables/T6_loops.csv`; see "Known issue" in
[`analysis/README.md`](../../analysis/README.md).
