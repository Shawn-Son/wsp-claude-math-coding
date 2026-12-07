# Weight-space programming with Claude editors on Qwen3.5-0.8B

Can a language model make a smaller model better by **editing its weights directly**: no gradients, no
training, ten forward passes, internal weights only? This repository holds a replication study of
weight-space programming (WSP) in which three Claude models (Sonnet 5.5, Opus 5.5, Fable 5.2) each edit
Qwen3.5-0.8B once for math and once for coding. The edited checkpoints are then evaluated on held-out
benchmarks, MATH-500 and HumanEval+, under the same conditions as the unedited model.

It was built as a university course project. Status: the six editing sessions, two second-round sessions in
which Fable 5.2 continues its own checkpoints, eighteen evaluations and the full analysis are complete; a
repeat of the six first-round sessions (repeat 2) has not been run.

## Results

Three samples per problem, 32,768 tokens, one A40. Run 1 (seed 0) is the pre-registered primary result;
run 2 (seed 1000) repeats the measurement with its own baseline.

| Domain | Editor | Baseline → edited (run 1) | Difference [95% CI] | Holm p | Run-2 difference | Replicated |
|---|---|---|---|---|---|---|
| Math, MATH-500 | Sonnet 5.5 | 7.6% → 33.9% | +26.3 [23.3, 29.3] | 0.0003 | +26.4 | yes |
| | Opus 5.5 | 7.6% → 34.3% | +26.7 [23.7, 29.8] | 0.0003 | +28.7 | yes |
| | Fable 5.2 | 7.6% → 54.1% | +46.5 [42.9, 50.0] | 0.0003 | +46.1 | yes |
| Coding, HumanEval+ | Sonnet 5.5 | 26.2% → 27.4% | +1.2 [−3.0, 5.3] | 0.59 | −0.4 | no |
| | Opus 5.5 | 26.2% → 28.5% | +2.2 [−1.6, 6.1] | 0.57 | +0.4 | no |
| | Fable 5.2 | 26.2% → 30.5% | +4.3 [0.8, 7.5] | 0.045 | +0.6 | no |

![Outcome of every sampled answer, by model](results/figures/F3_completion.png)

- **Math gains are large and replicate; coding gains do not.** The coding effects (1–4 points) are below
  what this design can detect (about 5 points), and the coding baseline itself moves 3.7 points between
  seeds.
- **The math gain is a gain in finishing, not in reasoning.** The unedited model is cut at the token limit
  on 92% of math answers, almost always inside a verbatim repetition loop, and every answer it does finish
  is correct. Each edit makes the model finish more often and costs a little accuracy among finished
  answers (100% → 95%, 93% and 78%).
- **The editor that pushed finishing hardest paid most for it.** Fable's edit finishes 68% of answers, but
  42.5% of its finished wrong answers closed early, against 15% and 11% for Opus and Sonnet.
- **Different weights, similar behaviour.** The three math edits touch different tensors and mostly
  orthogonal directions, yet the edited models agree with each other problem by problem far more than with
  the baseline.
- **Practice gains transfer in math (70–80%) and not in coding.** All four claims of the editors that the
  benchmark refuted were figures measured on practice problems.

The full account, with every table and figure it rests on, is in [`results/SUMMARY.md`](results/SUMMARY.md).

### Continued editing (second round)

Fable 5.2 then edited its own round-1 checkpoints a second time, under the same limits and with new
practice sets (pre-registered as an addition before evaluation; one session per domain).

| Domain | Round 1 → round 2 (run 1) | Difference [95% CI] | Run-2 difference | Replicated |
|---|---|---|---|---|
| Math, MATH-500 | 54.1% → 58.6% | +4.5 [2.2, 6.8] | +7.3 | yes |
| Coding, HumanEval+ | 30.5% → 27.8% | −2.6 [−6.1, 0.8] | −0.2 | no |

The second math round again raises finishing (68% → 90% of answers finished). Accuracy among finished
answers falls (78% → 65%) because answers that used to be cut now finish and are seldom correct; measured
across seeds, round 2 does at least as well as round 1 on the answers and problems round 1 already solved.
Details are in section 13 of the summary.

## Design in brief

| | |
|---|---|
| Edited model | `Qwen/Qwen3.5-0.8B` at a pinned revision, thinking mode |
| Editors | Claude Sonnet 5.5, Opus 5.5, Fable 5.2, each a separate headless Claude Code process at effort max, with the same brief ([`prompts/editor.md`](prompts/editor.md)) |
| Editor tools | `run_python` (isolated CPU kernel: read, analyse and replace weight tensors), `forward_pass` (the only way to run the model), `status`, `finalize` |
| Budget | 10 forward passes (up to 256 generations per model or 1,024 teacher-forced texts each), 300 code runs, 7 hours |
| Allowed edits | Attention, MLP and layer-norm weights inside decoder layers 0–23. The embedding/output layer, the final norm and whole-tensor rescaling are refused |
| Practice data | GSM8K train (first 1,024 problems) for math, MBPP train (372) for coding. The benchmarks are never shown to the editor |
| Evaluation | MATH-500 (500 problems) and HumanEval+ (164 problems), 3 samples each, vLLM 0.34.0, batch 16, one A40; code is graded in an isolated Docker container |
| Statistics | Paired bootstrap over problems (10,000 resamples), Holm correction within a domain, McNemar as secondary. Fixed before the first scored session in [`docs/analysis-plan.md`](docs/analysis-plan.md) |

The protocol follows the original WSP study (Takehi et al.) as closely as one A40 and the course deadline
allow; the method as run and the differences from that study are in
[`docs/method.md`](docs/method.md).

## Repository layout

```
wsp/          harness: evaluation runner and grader, editor controller (MCP server),
              GPU worker, isolated Python kernel, launcher
analysis/     analysis package: one module per analysis, briefs for the qualitative readers
scripts/      Great Lakes job scripts, evaluation queue, grading, gates, audit
tests/        unit tests for the harness and the analysis
tools/        builds the second-round practice data
prompts/      the editor brief, as given to every editor
protocol.json model and dataset revisions, sampling settings, editor limits
docs/         method as run, pre-registered analysis plan, gate logs, session index
results/      summary, tables, figures, tidy per-answer data, independent re-implementation
```

Start with [`results/SUMMARY.md`](results/SUMMARY.md) for the findings,
[`docs/README.md`](docs/README.md) for the documents in reading order, and
[`analysis/README.md`](analysis/README.md) for how each table is produced.

## What is and is not distributed

Included: all harness and analysis code, the editor brief, the method and pre-registration documents, every
result table (CSV and Markdown) and figure, the tidy per-answer tables without answer text
(`results/data/`), and the independent re-implementation.

Not included: the model's raw benchmark outputs, the editing-session records (transcripts, code cells,
practice outputs), the per-session qualitative material derived from them, the edit tensors and the edited
checkpoints. The analysis code expects them under `runs/` and `results/`; without them the tables cannot be
regenerated from a clone. [`results/README.md`](results/README.md) gives the exact list.

## Running the code

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-analysis.txt
.venv/bin/python -m pytest tests/        # 67 tests run from a clone; 11 more need the undistributed data
```

Baseline and checkpoint evaluation, editing sessions and the analysis pipeline are described step by step in
[`docs/running.md`](docs/running.md).

## Deviations and limitations

- One editing session per editor and domain. Differences between editors cannot yet be separated from
  chance between sessions; the two evaluation runs repeat the measurement, not the editing.
- The Sonnet and Fable math edits push the model to close its reasoning. The brief names "closing early
  regardless of the problem" as out of scope but nothing enforced it; completion and accuracy among finished
  answers are therefore reported separately.
- The kernel container exposed the harness code (no benchmark problems) at `/code`. Opus and Fable read it
  and learned the name of the held-out benchmark; this was left unchanged for all six sessions.
- Readers, adjudicators and editors in the qualitative analysis are all Claude models.
- The second editing round has one session per domain and one editor (Fable 5.2). It is an informed
  continuation (the editor read its round-1 report), not an independent restart, and its practice sets
  differ from round 1's.

The complete lists are in [`docs/editing-sessions.md`](docs/editing-sessions.md) and section 12 of
[`results/SUMMARY.md`](results/SUMMARY.md).

## Prior work

- Takehi et al., the original weight-space programming study (editor GPT-6 Astra); run logs in
  `RikiyaT/lm_understand-logs`.
- Kundu, a replication with Claude Opus 5.5 (arXiv:2611.20953).
- XLRA, weight-space programming for coding.
- Yang, Wang and Bai, decoding-only baselines under the same settings (arXiv:2611.38097).
- Syed, a gradient edit added to the published edit (arXiv:2611.33133).
- Ling et al., Self-WSP: the small model editing itself (arXiv:2611.28833).

[`results/tables/T16_prior_work.md`](results/tables/T16_prior_work.md) sets their reported numbers next to
ours.
