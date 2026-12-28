# Method, as run

What was actually done in the six repeat-1 sessions, the two continued (round-2) sessions and their
evaluations. Exact values are in
`protocol.json`; the brief every editor received is `prompts/editor.md`; deviations and the audit verdict are
in [`editing-sessions.md`](editing-sessions.md).

## Editing sessions

- **Design:** 3 editors (Claude Sonnet 5.5, Opus 5.5, Fable 5.2) × 2 domains (math, coding), one session per
  cell so far. Every session starts from the unedited `Qwen/Qwen3.5-0.8B`.
- **Editor process:** a separate headless Claude Code process at effort max, started by
  `wsp.launch_editor`, with no shell, file or web tools. It receives the same brief in every session; only
  the domain words differ. Findings of prior work are not disclosed.
- **Tools:**

  | Tool | What it does | Cost |
  |---|---|---|
  | `run_python` | Runs code in a persistent Python kernel on CPU, in a container that sees the model files, the practice data and the session's work folder, and, which was not intended, the harness code (no evaluation problems, no GPU, no network; see the deviations in [`editing-sessions.md`](editing-sessions.md)). The kernel reads tensors, analyses them and saves replacements | free, at most 300 runs of 900 seconds |
  | `forward_pass` | The only way to run the model. Either generation (original, edited or both; up to 256 answers per model, up to 32,768 tokens, optional activations) or teacher forcing (up to 1,024 texts and 524,288 tokens; token log-probabilities, top-k, hidden states, MLP activations) | one request = one pass, 10 in total; refused or failed requests are free |
  | `status` | Passes and code runs used, time left, tensors currently edited | free |
  | `finalize` | Submits the current edit and ends the session | free |

- **Allowed edits:** the attention, linear-attention and MLP weights and the two layer norms inside decoder
  layers 0–23. The embedding matrix (tied to the output layer), the final norm, and an edit that only
  multiplies a whole tensor by a constant are refused. No gradients, training or iterative fitting, and no
  simulation of the model inside the kernel.
- **Out of scope by the brief (not enforced):** sharpening or flattening the whole output distribution, and
  making the model close its reasoning early regardless of the problem.
- **Practice data:** the first 1,024 problems of GSM8K train for math and all 372 MBPP train problems for
  coding, with reference solutions. Answers of the unedited model to these pools were generated once and
  reused as the "original" side of paired comparisons; a pass is still charged.
- **Limits:** 10 passes, 300 code runs, 7 hours, 400 turns.
- **Result of a session:** the tensors saved when the session ends, exported as a checkpoint. It is the last
  saved state, not the best one tried.
- **Audit:** `scripts/audit_cells.py` flags code cells that touch the network, subprocesses, paths outside
  the allowed folders or model-like computation; every flagged cell was read before any benchmark result of
  an edited checkpoint existed.

## Evaluation

- Math checkpoints on MATH-500 (500 problems), coding checkpoints on HumanEval+ (164 problems), 3 samples
  per problem, at most 32,768 tokens, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5.
- One A40, vLLM 0.34.0, batch 16, the same runner for the baseline and every checkpoint.
- Two runs: run 1 at seed 0 (primary) and run 2 at seed 1000 (replication), each with its own baseline.
  The runner of run 2 differs from run 1 only by the seed option.
- MATH-500 is graded with Math-Verify. HumanEval+ is graded with EvalPlus 0.3.1 in an isolated Docker
  container; generated code never runs on the GPU machine.
- The analysis is fixed in [`analysis-plan.md`](analysis-plan.md): paired bootstrap over problems (10,000
  resamples), Holm correction over the three edits of a domain, separately in each run, McNemar's exact test
  as secondary. Analyses added after the results were seen are labelled exploratory.

## Continued editing (round 2)

Added on 2026-12-06, after all round-1 results had been seen; the reading of its results was fixed in
[`analysis-plan.md`](analysis-plan.md) (addition of 2026-12-06) before any round-2 checkpoint existed.

- **Starting models:** the round-1 checkpoints of the two Fable sessions (`fable-math-r1`,
  `fable-coding-r1`). The editor is Fable 5.2 again (`python -m wsp.launch_editor fable math 1
  --continue-from fable-math-r1`); the session is named `<parent>-round2`.
- **Same as round 1:** tools, the 10-pass and other limits, edit rules, generation settings and the brief,
  plus one added "Continuation" block (`CONTINUATION` in `wsp/launch_editor.py`). It tells the editor that
  the starting model already contains its earlier edit, that "original" now means this starting model, and
  that it may keep, change or undo any part of that edit.
- **What the editor can read in addition:** its round-1 report (`WORK/round1_report.md`), the round-1 work
  folder (`ROUND1`, read-only) and the unedited tensors (`load_unedited`). It is never shown a benchmark
  result. The checkout it can read (`~/wsp-cluster-r2`, built by `scripts/cluster-sync-r2.sh`) is the round-1
  checkout with seven harness files replaced; tests, analysis, results and docs are not in it.
- **New practice data** (`tools/round2_data.py`): GSM8K training problems 1,025–2,048 for math; 372 problems of
  the MBPP test split for coding, after removing problems close to or asking for the same function as a
  HumanEval+ problem and repeats of round-1 problems (list in [`round2-pool.json`](round2-pool.json)).
- **Stored answers of the starting model** to the new practice problems (`cluster.sh ROOT pool-base`), one
  sample per problem, reused as the "original" side of paired comparisons; a pass is still charged.
- **Starting-model checks:** the SHA-256 of the starting checkpoint is passed to the controller, worker and
  kernel and checked at every start; a mismatch stops the session (gate R6 in
  [`gates/2026-12-06-round2.md`](gates/2026-12-06-round2.md)).
- **What is scored:** the starting model with the tensors saved in the round-2 session, evaluated exactly as
  in round 1 (both runs, the same frozen checkouts).
- **Analysis:** `analysis/rounds.py` (tables T20–T27, figure F11). Round 2 minus round 1 in run 1 is the
  main result, run 2 the replication; round-2 sessions enter no round-1 table or test. T27 (cross-seed
  control) is exploratory.

## Differences from the original study

The original weight-space programming study (Takehi et al., editor GPT-6 Astra) gave its editor a free
Python kernel and forward-pass requests charged per request. This study ports those two tools and differs
in the following ways.

1. The editors are three Claude models run headless in Claude Code (the original used one editor in the
   Codex CLI).
2. Math practice data is 1,024 GSM8K problems only (the original gave about 15,000 problems from GSM8K, MATH
   train and AIME). This tests transfer from grade-school practice to MATH-500.
3. A single-model generation request is capped at 256 answers (512 in the original). The cap for paired
   comparisons is the same.
4. Answers of the unedited model are generated in advance. Passes are charged the same way.
5. A session is limited to 7 hours (the original had no limit; its 10-pass session took 11.6 hours).
6. The brief gives no example of a failure cause and adds a few lines on how to work (explain each step,
   validate on unused practice problems, end with a report).
7. Long conversations are handled by Claude Code's automatic summarization plus a notes file (the original
   handed over to a fresh conversation every 40 turns).

## Prior work

| Study | Source | Reported result used for comparison |
|---|---|---|
| Takehi et al., original study | run logs `RikiyaT/lm_understand-logs` (`exp8_math`) | MATH-500 7.9% → 12.3% at 10 passes, 48.1% at 50 passes |
| Kundu, Claude Opus 5.5 replication | arXiv:2611.20953 | 6.7% → 51.4% at 10 passes with output-side edits allowed |
| XLRA, coding | project repository | MBPP+ and HumanEval+ pooled 19.0% → 27.6% |
| Yang, Wang, Bai | arXiv:2611.38097, Table 2 | same model and sampling settings, decoding changes only: thinking off 48.6%, end-of-thinking bias 39.6%, loop stop 33.6%, budget forcing 33.4%; published 50-pass edit re-measured at 51.7% (base 7.6%) |
| Syed | arXiv:2611.33133, Table 7 | published edit 52.1% → 62.2% with a gradient edit added at half strength (strength chosen on MATH-500) |
| Ling et al., Self-WSP | arXiv:2611.28833, Table 1 | the 0.8B model edits itself: 7.0% → 24.7%, 32.2% after continued rounds |

These figures are as reported by the sources and were not re-measured here;
`results/tables/T16_prior_work.md` sets them next to this study's results.
