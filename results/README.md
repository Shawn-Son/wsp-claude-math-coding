# Results

Everything here is produced by `python -m analysis.run_all`, and `gains/` by `python -m analysis.gains` (see
[`analysis/README.md`](../analysis/README.md)).
Read [`SUMMARY.md`](SUMMARY.md) first: it collects the key numbers and says which table or figure each one
comes from.

| Folder | Content |
|---|---|
| [`SUMMARY.md`](SUMMARY.md) | The findings in one document, with open questions and limitations |
| [`tables/`](tables/) | Every table as `.csv` and `.md`. Each `.md` starts with a one-paragraph note on how the table was made |
| [`figures/`](figures/) | Every figure as `.pdf` and `.png` |
| [`data/`](data/) | Tidy tables behind the results, with no answer text: `samples.csv` (one row per sampled answer: status, state, tokens, loop and marker measures), `problem_classes.csv`, `closing.csv`, `passes.csv`, `edit_snapshots.csv`, `cells_classified.csv`, `mechanism_per_text.csv`, `samples_rounds.csv` (the same columns for baseline, round 1 and round 2 of the continued sessions) |
| [`gains/`](gains/) | What the cut math answers contained and where each gain comes from (exploratory, 2026-12-22; `python -m analysis.gains`), with its own [index](gains/README.md) |
| [`reimpl/`](reimpl/) | The independent re-implementation of T1, T4, T5, T12 and C3 and its outputs (checked in V1 and V2) |

## Index of tables and figures

| No. | Content | Registered |
|---|---|---|
| T1, T1b | Primary result, replication, pooled estimate; math by level and subject | yes |
| T2 | Measurement spread between runs, minimum detectable effect | partly |
| T3 | Editor pair comparison | yes |
| T4, F3 | Completion decomposition (finished share × accuracy among finished) | yes |
| T5 | Problem-level transitions | yes |
| T6, T6b, F5 | Loops in cut answers; distinct 4-gram ratio | partly |
| T7, T7b | Marker words, code format, status by state | exploratory |
| T8, T9, Q2 | Blind error types, anatomy of Fable's wrong math answers, coder agreement | exploratory |
| T10 | Editors' claims against benchmark outputs and teacher forcing | exploratory |
| T11, T11b, F6 | Teacher-forcing mechanism check (C3): KL, target-token probabilities, unit activations | exploratory |
| T12, T12b, T13, F7 | Edit anatomy, direction cosines, logit lens | partly |
| T14–T14d, Q1, Q1b, F8 | Editing strategies, synthesis agreement, reader agreement, adjudication, timelines | partly |
| T15, T15b, F9 | Practice gain against benchmark gain | yes |
| T16 | Prior work next to this study | exploratory |
| T17, F10 | Behavioural convergence between editors | exploratory |
| T18, T18b, T18c | Effort, cell mix, gain per dollar and hour | partly |
| T19, T19b, T19c | How math answers close their thinking | exploratory |
| T20–T26, F11 | Second editing round on the Fable checkpoints: outcomes, completion split, transitions, loops and markers, edit anatomy, practice against benchmark, effort (`python -m analysis.rounds`) | yes (addition of 2026-12-06) |
| T27 | Second editing round, cross-seed control: answers and problems selected with the round-1 model in one run, both models measured in the other (`python -m analysis.rounds`) | exploratory |
| V1, V2, E5 | Re-implementation checks; duplicate-sample check between runs | — |
| F1, F2, F4 | Run-to-run scatter, math by level, length distributions | yes |

"Registered" refers to [`docs/analysis-plan.md`](../docs/analysis-plan.md); exploratory items were added on
2026-12-05 after the results were seen.

## Kept locally, not distributed

By the researcher's decision the following are not part of this repository. The analysis code reads and
writes them at these paths, which are in `.gitignore`.

| Path | Content |
|---|---|
| `runs/eval/`, `runs/baseline-a40/` | Raw model outputs and grades of the sixteen evaluation runs |
| `runs/editing/` | Session records: transcripts, code cells, tool calls, practice outputs, editor notes |
| `runs/checkpoints/` | The six edited checkpoints |
| `results/edits/` | The six final edits as sparse tensors |
| `results/qualitative/` | Reading packets, the three readings per session, adjudicated reconstructions, cross-session syntheses, blinded error items with labels, before/after examples |
| `results/data/mechanism/` | Teacher-forcing cache (rebuilt by `run_all --heavy`) |

Tables that summarize this material (T8–T10, T14, Q1, Q2 and others) are included; the material itself is
not.
