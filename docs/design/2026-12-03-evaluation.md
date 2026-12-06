# Design: evaluation of the six repeat-1 checkpoints, twice, plus one more baseline run

Written 2026-12-03 · Status: approved (2026-12-03) · Deadline 2026-12-10

> English translation of the Korean original (kept in the git history of this file).

Researcher's decisions (2026-12-03): all six edited checkpoints are evaluated twice and the baseline is
measured once more. The second run uses a different seed. This is finished first; editing repeat 2 follows if
time remains. The RunPod baseline is not used.

Earlier documents: the editing protocol [`2026-12-01-editing-protocol.md`](2026-12-01-editing-protocol.md)
(section 5.5 covers evaluation), the pre-registration [`docs/analysis-plan.md`](../analysis-plan.md), the
session index [`docs/editing-sessions.md`](../editing-sessions.md).

## 1. What is measured

| Run | Seed | Baseline | Edited checkpoints |
|---|---|---|---|
| Run 1 | 0 | exists (12/1, MATH-500 7.60%, HumanEval+ 26.22%) | 6 new evaluations |
| Run 2 | 1000 | new evaluation | 6 new evaluations |

The three math checkpoints (Sonnet, Opus, Fable) are evaluated on the 500 MATH-500 problems and the three
coding checkpoints on the 164 HumanEval+ problems: 3 samples per problem, 32,768 tokens, one A40, vLLM
0.34.0, batch 16. Everything but the seed equals the baseline.

Fourteen evaluations are new: 6 in run 1 and 8 in run 2 (including 2 baselines).

**What two evaluations allow us to say:** the before/after difference comes out in the same direction and
at a similar size when the measurement is repeated. Samples per problem go from 3 to 6, which narrows the
intervals.

**What they do not allow us to say:** whether an editor would get the same result if it edited again. That
needs editing repeat 2. The report does not mix the two.

## 2. Seed and runner

`wsp/run.py` currently fixes the seed of a formal evaluation to the 0 in `protocol.json` and has no option
to change it.

- **Change:** add `--seed N` to `wsp/run.py`. Without it the runner behaves exactly as now. `formal` in
  `scripts/greatlakes.sh` passes the value through.
- **The run-2 seed is 1000.** vLLM may generate the 3 samples of a request with seed, seed+1 and seed+2 (not
  verified, since vLLM is not installed on the Mac). In that case seed 1 would overlap two samples of run 1.
  1000 overlaps nothing either way.
- **Two checkouts.** The manifest records the hash of `run.py`, so changing the file would make the hash of
  the run-1 evaluations differ from the baseline's (`06e6fec0…`).
  - `~/wsp-greatlakes`: left untouched. Run 1 runs here. It is also the folder editors see as `/code`, so if
    editing repeat 2 happens, it sees the same content as repeat 1.
  - `~/wsp-greatlakes-eval2`: the code with `--seed`. The baseline and the checkpoints of run 2 all run here
    and share one hash.
- The `--seed` change is made on a branch and merged into main after the last editing session.

## 3. How it runs

**It chains itself inside Great Lakes.** During repeat 1 the Mac went to sleep and killed a session.
Evaluation does not need the Mac, so the work list lives on the server and each Slurm job queues its own
successor.

- Work list (fixed order, 14 lines): dataset, output folder, checkpoint, seed, checkout.
- One 8-hour job runs the evaluations in the list that are not finished, in order. On start it queues one
  job like itself behind it (`--dependency=afterany`). When the list is done, it queues nothing more.
- The runner saves per problem and resumes, so a timeout loses only the batch in progress.
- Account `si650f26_class`, `spgpu`, one GPU, one job at a time. The baseline ran under `cse584f26_class`,
  but on the same A40 type in the same partition, and the manifest records the GPU name.

**Order:**

| # | Run | Evaluation | Expected hours (worst case) |
|---|---|---|---|
| 1–3 | 1 | HumanEval+: Sonnet, Opus, Fable coding | 1.5 |
| 4–6 | 1 | MATH-500: Sonnet, Opus, Fable math | 21 |
| 7–10 | 2 | HumanEval+: baseline, Sonnet, Opus, Fable coding | 2 |
| 11 | 2 | MATH-500: baseline | 7 |
| 12–14 | 2 | MATH-500: Sonnet, Opus, Fable math | 21 |

About 52 hours in the worst case. The baseline actually took 6.4 hours of generation for MATH-500 (a job of
6 hours 57 minutes) and 0.5 hours for HumanEval+. Edited math models that loop less take less.

Why coding goes first: within 1.5 hours it confirms that the whole path (loading, generation, grading) works
on an edited checkpoint.

## 4. Grading, checks, storage

- **Math:** the job grades with Math-Verify and writes `summary.json`.
- **Coding:** the job produces the grading bundle (`bundle.json`). Execution-based grading runs in Docker on
  the Mac (`wsp-grader`, verified working on 12/3) and the summary is produced on the Mac. It needs no GPU
  and can be done at any time.
- **Checks per evaluation:** all 500 (or 164) outputs have 3 samples; the manifest's GPU, batch, vLLM, data
  hash and prompt hash equal the baseline's; the runner hash is the same within a run; the checkpoint path is
  right.
- **Storage:** scratch is not permanent. After each evaluation the results are copied to Great Lakes home
  (`~/wsp-results/eval-2026-12/`) and to the Mac (`runs/eval/`).

## 5. How the results are written up (addition to the analysis plan)

`docs/analysis-plan.md` is pre-registered as "seed 0, 3 samples". The following is written as an **addition**
and committed and pushed to GitHub before a single result of an edited checkpoint is seen. The existing text
is not changed.

- **The primary result remains run 1.** Seed-0 checkpoint against the seed-0 baseline, paired bootstrap over
  problems with 10,000 resamples, Holm correction within a domain, McNemar as secondary.
- **Replication check:** the same computation on run 2 (seed-1000 checkpoint against the seed-1000
  baseline). If the two runs give the same sign and both intervals exclude 0, the effect is written as
  "replicated".
- **Pooled estimate:** the per-problem score is the mean of 6 samples, and the same bootstrap is run once
  more. A secondary result.
- **Measurement spread:** for each checkpoint and for the baseline, the difference in score between the two
  runs and the agreement of per-problem scores across runs. If editing repeat 2 happens, this is compared
  with the between-session difference.
- **Where the change comes from** (share at the limit, completion rate, accuracy among completed answers,
  problem transitions, length, 4-grams, by level) is given per run and pooled.
- No evaluation is dropped after seeing a result. If time runs short, the ones not reached at the end of the
  order in section 3 are reported as not run.

## 6. Review

The draft was "the same six, with the seed changed to 1, submitted one after another from the Mac". What was
changed in light of the proposal and the work so far:

| # | Check | Problem | Resolution |
|---|---|---|---|
| 1 | The proposal's "variance across repeated runs" | Two evaluations repeat the measurement, not the editing. Written loosely, this would overstate the proposal's central claim | Section 1 separates the two, and so do the report's sentences. Editing repeat 2 is decided on the time left after the evaluations (section 7) |
| 2 | The proposal's evaluation methods (bootstrap, McNemar) | A paired comparison needs a baseline under the same conditions | The run-2 baseline runs with the same seed and the same code (as the researcher decided) |
| 3 | Seed 1 | May overlap run-1 samples | Seed 1000. Right after the first run-2 evaluation, the share of answers identical to run 1 is measured and recorded |
| 4 | Runner hash | Changing `run.py` would mean run 1 ran on different code from the baseline | Separate checkouts (section 2) |
| 5 | The `/code` the editor sees | Changing the repository would make editing repeat 2 see something different from repeat 1 | `~/wsp-greatlakes` is left as it is |
| 6 | The Mac sleep incident in repeat 1, and an SSH connection that is down right now | Chaining submissions from the Mac invites the same incident | The chain runs inside the server (section 3). The Mac and SSH are used only for submission, copying and code grading |
| 7 | Pre-registration | Changing the analysis after seeing results voids the pre-registration | The addition is committed before the results (section 5) |
| 8 | Ten audit flags not yet read | The analysis plan excludes a session that broke a rule from the comparisons. That must not be decided after seeing results | The flagged cells are read and the verdict committed before the results are opened, while the GPU runs |
| 9 | The scope question of "edits that close early regardless of the problem" | Sonnet math and Fable math may fall under it. The instructions did not enforce the prohibition | Not excluded. Completion rate and accuracy among completed answers are reported separately and the scope question is stated. This policy is also written down before the results |
| 10 | Scratch | Not permanent | Copied to two places after each evaluation (section 4) |
| 11 | The proposal's math–coding comparison | Evaluating math checkpoints on HumanEval+ is an optional item of the analysis plan (30 minutes each) | Not in this scope. If time remains after the fourteen, it comes after editing repeat 2 |

## 7. Schedule and decision points

| When | What |
|---|---|
| Right after approval | Implement and test `--seed`, commit the addition to the analysis plan, Duo login, pre-start gates (section 8), submit |
| Submission + 2 hours | The three run-1 coding evaluations are done. If the audit verdict is committed, grade them and look at the results |
| Night of 12/4 | Run-1 math done (worst case) |
| Early 12/6 | All fourteen done (worst case) |
| When the fourteen are done | Decide whether to run editing repeat 2. One math editing session plus its two evaluations takes up to about 18 hours |
| Night of 12/7 | End of GPU work. Whatever is not finished by then is reported as not done |
| 12/8–12/10 | Report, repository clean-up, submission |

The analysis scripts are built in advance on the baseline outputs and run as the run-1 results arrive.

## 8. Pre-start gates

| Gate | Pass criterion |
|---|---|
| E1 connection and checkpoints | SSH is up. The SHA-256 of the six checkpoints on Great Lakes equals the list on the Mac |
| E2 seed option | Local tests pass. A manifest made without `--seed` equals the existing one. The hash of `run.py` in `~/wsp-greatlakes` is still `06e6fec0…` |
| E3 chaining | Submitting the next job from inside a job works. If not, the chain is run detached from the Mac (which then has to stay awake) |
| E4 grader | `wsp-grader` in Docker on the Mac passes its fixtures |
| E5 independence of run 2 | The share of answers in the first run-2 evaluation that are identical to run 1 is recorded. Short code can coincide by chance, so the reasoning text of math answers is checked as well |

## 9. Risks

- **Math evaluation is slower than expected:** keep the order and cut off on the night of 12/7. Run 2 is
  reported only for cells where both the baseline and the checkpoint finished.
- **Queue:** `si650f26_class` has so far started the same day. A delay cuts that much off the end.
- **Submission from inside a job is blocked:** shows up in E3. The fallback is a detached run on the Mac.
- **Editing repeat 2 cannot be done:** likely under this order. The report then says "one editing session
  per combination, two measurements" and states that sub-goal 4 of the proposal was met only in part.
