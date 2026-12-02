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

## Optional, only if GPU time remains

HumanEval+ for the six math checkpoints (cross-domain effect).
