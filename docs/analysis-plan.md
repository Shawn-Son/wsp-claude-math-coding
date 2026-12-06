# Analysis plan (fixed before the first scored editing session)

This file is committed and pushed before any scored session starts; the commit time is the registration.
Protocol: `docs/superpowers/specs/2026-12-01-wsp-editing-protocol-design.md`.

## Design

3 editors (Claude Sonnet 5.5, Opus 5.5, Fable 5.2, all at effort max) × 2 domains (math, coding) × 2
independent sessions. Every session starts from the unedited Qwen3.5-0.8B, with the same brief, tools and
limits. Run order: repeat 1 of all six cells, then repeat 2 of math, then repeat 2 of coding. If time runs
out, sessions are dropped from the end of that order; nothing is dropped because of its result.

A session's result is the checkpoint exported from its edit folder when it ends. A session that saves no
edit is scored as the baseline. A session that breaks a rule (found by `scripts/audit_cells.py` plus a read
of the flagged cells) is reported and excluded from the comparisons.

## Evaluation

Math checkpoints on MATH-500 (500 problems), coding checkpoints on HumanEval+ (164 problems): one A40 on
Great Lakes, vLLM 0.34.0, batch 16, seed 0, three samples per problem, 32,768 tokens, same runner hash as
the baseline (MATH-500 114/1500 = 7.60%, HumanEval+ 129/492 = 26.22%).

## Primary outcome

Accuracy (MATH-500) or pass@1 (HumanEval+) over all three samples, and its difference from the baseline.
The per-problem score is the mean of its three samples. 95% interval: paired bootstrap over problems,
10,000 resamples, seed 0. Tests: the same bootstrap, two-sided, Holm-corrected within each domain.
Secondary: McNemar's exact test on majority-of-three correctness.

## Editor and repeat comparison

Per domain: each editor's mean over its two sessions and the two values themselves. Between-session
spread is the absolute difference within a cell, pooled over the cells of a domain; it is compared with the
evaluation sampling spread (standard deviation across the three samples). With two sessions per cell, an
editor is called better than another only if both of its sessions beat both of the other's and the
bootstrap interval of the difference of means excludes zero.

## Where the change comes from

For baseline and each checkpoint: share of answers cut at the token limit, share that finish, accuracy among
finished answers, counts of problems moving unfinished→correct, unfinished→wrong, correct→lost
(majority-of-three), answer length distribution, distinct 4-gram ratio over the last 2,000 words, and
MATH-500 accuracy by level.

## Practice versus benchmark

The gain each editor measured on practice problems it held out (from its last validation passes) against
the benchmark gain.

## Anatomy of the edits

Per checkpoint: tensors changed by layer and module, share of weights changed, relative norm of each
change, effective rank of each change (singular values holding 99% of its energy). Across checkpoints:
overlap of edited tensors and cosine similarity of the leading output-side singular vectors of changes to
the same tensor. Locations are compared with prior work (layer 15 and 19 MLPs; output-side edits).

## Editor behaviour

Per session: passes used and what each was (generate or teacher-forced, size, model), code runs, wall
time, tokens used, number of candidate edits tried (distinct edit-folder checksums at forward passes), and
whether the final edit was validated on unused practice problems.

## Addition of 2026-12-03: a second evaluation run

Added after the six repeat-1 editing sessions and before any edited checkpoint was evaluated. Nothing above
is changed. Design: `docs/superpowers/specs/2026-12-03-wsp-evaluation-design.md`.

Every repeat-1 checkpoint is evaluated twice and the baseline once more. Run 1 is the evaluation described
above (seed 0, the existing baseline). Run 2 uses seed 1000 for the checkpoints and for a new baseline,
with everything else the same; its runner differs from run 1 only by the seed option (`--seed`), and the
baseline and checkpoints of run 2 share one runner hash. Order: run 1 coding, run 1 math, run 2 coding with
its baseline, run 2 math baseline, run 2 math. No evaluation is dropped because of a result; if GPU time
ends on 12/7, the ones not reached are reported as not run, and a run-2 cell is reported only if both its
baseline and its checkpoint finished.

- Primary outcome: unchanged, run 1.
- Replication: the same statistic on run 2 (seed-1000 checkpoint against seed-1000 baseline). An effect is
  called replicated if the two runs give the same sign and both 95% intervals exclude zero.
- Pooled estimate (secondary): per-problem score is the mean of the six samples of both runs; same paired
  bootstrap.
- Measurement spread: for each checkpoint and for the baseline, the difference in score between the two
  runs, and the agreement of per-problem scores across runs (Pearson correlation). If editing repeat 2 is
  run, between-session spread is compared with this.
- "Where the change comes from" is reported per run and pooled.
- Independence check of run 2: share of problems where a run-2 sample is identical to a run-1 sample of the
  same model, reported for both benchmarks.

This repeats the measurement, not the editing. It does not estimate how much an editor's result would vary
between sessions; only editing repeat 2 does, and it runs after these evaluations if time remains.

The audit verdict and the handling of the early-closing edits were fixed on the same day, before the
evaluations: `docs/editing-sessions-2026-12-03.md`.

## Optional, only if GPU time remains

HumanEval+ for the six math checkpoints (cross-domain effect).

## Addition of 2026-12-05: exploratory analyses

Added after all fourteen evaluations had been seen. Nothing above is changed; everything in this section is
exploratory and is labelled so in the report. Design: `docs/superpowers/specs/2026-12-05-wsp-analysis-design.md`.

- Answer states: "finished" is `finish_reason == "stop"`. A cut answer is split into cut while thinking (no
  `</think>`) and cut while answering (`</think>` reached, the answer then hit the token limit). The grader
  still extracts an answer from the latter, so accuracy = finished share × accuracy among finished + share
  of cut answers graded correct.
- Minimum detectable effect per domain (normal approximation, alpha 0.05, power 0.8).
- Loops: verbatim repetition at the end of a cut answer (period and onset), for baseline and edited models.
- Marker words ("Wait", "Alternatively", "Let me check", "Hmm") and, for code, fence and "Here" openers, code
  block count and prose length.
- Error types read by two blinded readers on finished wrong answers (seed-0 stratified samples: 60 per
  editor and domain, 120 for Fable math), with Cohen's kappa; the "early closing" rule is in the design.
- Paired before/after examples chosen at random (seed 0) by transition category.
- Editors' claims checked against benchmark outputs and, by teacher forcing on the Mac, against the edited
  units' activations, target-token logits, per-position KL, and KL on other-domain and plain text.
- Logit-lens readout of each edit's leading output direction; cosine of output directions across all
  edits in residual-stream space.
- Session reconstructions by two independent readers (results withheld), citation checking, adjudication,
  and two independent cross-session syntheses.
- Gain per dollar and per hour; comparison with prior work; behavioural convergence between editors
  (per-problem agreement against run-to-run agreement).
