# Design: the editing protocol (porting the original paper's method)

Written 2026-12-01 · Status: approved (2026-12-01) · Deadline 2026-12-10

> English translation of the Korean original (kept in the git history of this file). "I" and "my judgment"
> refer to the assistant that drafted the design; "the researcher" is the author of the study.

Researcher's decisions: the GPU is `si650f26_class` only. Editor effort is max for all three models. The 12
sessions are run as far as time allows; if it runs short, the drop order in section 7 applies.

The earlier document [`2026-12-01-editing-prep.md`](2026-12-01-editing-prep.md) built the base on which an
editing session can be launched (Mac controller, Great Lakes worker, isolated editor process). This document
re-specifies, on top of it and against the original paper's actual run logs, **what the editor sees, what it
can do, when a session ends and what counts as the final result**. Section 4.3 of the earlier document (the
tool list) and its pass sizes (16 problems, 8 problems) are replaced by this document. The rest
(architecture, isolation, frozen files, evaluation path) is used unchanged.

## 1. Purpose and rationale

The proposal asks: "can a Claude editor raise the performance of Qwen3.5-0.8B by editing its internal weights
directly, and how much does the effect vary with the editor, the domain and repeated runs?" To answer it, the
editor has to work with **means of the same level as the original study's editor**. With narrower means, a
poor result cannot be told apart as "the editor could not do it" or "the harness was too narrow".

The current harness falls short of that standard (section 3). The goal here is to port the original paper's
editing procedure as faithfully as one A40 and the 12/10 deadline allow.

- **Goal:** run 3 editors × 2 domains × 2 independent repeats = 12 sessions under the same conditions, and
  evaluate the 12 checkpoints under the same conditions as the baseline.
- **Not done:** a 50-pass budget, telling the editor what prior work found, the researcher intervening
  during an edit.
- **This would count as failure:** sessions whose conditions differ so that they cannot be compared; an
  editor that saw the evaluation data or the answers of prior work; an editor that looks at a few problems and
  ends without validation.

## 2. What the original study actually did

Sources: the README of the original paper's run-log repository (`RikiyaT/lm_understand-logs`, `exp8_math`),
the instructions, requests, status and final report of its 10-pass session `p10c`, the blog post, Kundu's
Claude replication paper (arXiv:2611.20953), and the XLRA coding repository.

### 2.1 The original paper (Takehi et al., editor GPT-6 Astra)

| Item | Content |
|---|---|
| Running the editor | Codex CLI, reasoning effort **max**, its own tools turned off. One session is one run, handed over to a fresh conversation every 40 turns |
| Instructions | The goal is to make the model better at math by editing the weights directly: find what goes wrong when it fails and repair it with a targeted fix. The scoring procedure (prompt suffix, sampling, token limit) is disclosed in full. The evaluation problems are not shown |
| Forbidden | The final norm, the embedding and output layer, edits that multiply a whole tensor by a constant, training, gradients and iterative optimization, running an imitation of the model inside the kernel, the internet |
| Tool 1: Python kernel | No GPU and no internet. numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx, safetensors, tokenizers. Provides `load`, `load_original`, `save_edit`, `drop_edit`, `edited`, `tok`. 900 seconds and 96 GB per run, 10,000 characters of output, at most 300 runs |
| Tool 2: forward pass | **One request is one pass, whatever its size.** Failed requests are not counted |
| ├ generation request | Model is original, edited or both. Problem IDs or prompts written by the editor. n samples. Problems × n ≤ 512 (≤ 256 per model for both). max_tokens ≤ 32,768. Optional per-layer activations (last prompt token; mean over the 8,192 tokens before the answer). Returns accuracy, mean length, share at the limit and failure types; for both, also the same-problem same-seed difference with its standard error and the number of flipped problems |
| └ teacher-forced request | Up to 1,024 texts of at most 32,768 tokens each, 524,288 tokens in total. Returns per-token logprobs, top-k (≤ 50), hidden states of chosen layers and MLP activations as `.npy` |
| Practice data | GSM8K train 7,469, MATH train 7,275, AIME 714, with answers and reference solutions |
| Limits | 10, 25 or 50 passes. The instructions set no turn, time or token limit. **One run** per budget |
| Ending | The session ends when the editor answers without code. The edit folder at that moment is the final result |

How the 10-pass session `p10c` actually went (74 turns, 59 Python runs, 11.6 hours):

1. **Pass 1:** 256 problems generated with the original model (probably 96 GSM8K + 160 MATH), with per-layer
   activations. Accuracy 9.4%, 91% at the limit.
2. **Passes 2–5:** the repeated spans were examined by teacher forcing, and candidates that halved or zeroed
   two copy heads were tried. They gave +1.6 points (SE 3.1) and +0.8 points (SE 3.4) and were dropped.
3. **Analysis (no pass):** after first removing the mean directions of general reasoning, the first
   self-check, the prompt and the switch to the answer, one remaining "repetition direction" was found. It
   separated failed from successful generations with AUC 0.89–0.95.
4. **Passes 6–7:** that direction was removed from the attention and MLP outputs of layers 8–22. +9.4 points
   (SE 3.9) in a 128-problem paired comparison; at strength 1.5, +9.4 points (SE 2.5) on 256 problems.
5. **A validation rule fixed in advance:** the pooled gain has to exceed twice its standard error to be kept.
6. **Passes 8–10:** two 256-problem holdouts of unused problems. A gave +7.0 points (SE 2.4), B +0.4 points
   (SE 2.6); pooled +3.7 points (SE 1.8), which barely cleared the rule, so the edit was kept.
7. **Final edit:** a rank-1 edit `W' = W − 1.5·u(uᵀW)` on 30 matrices of layers 8–22. MATH-500 7.9% → 12.3%,
   share at the limit 93.0% → 87.2%.

### 2.2 What to take from the follow-up studies

- **Kundu (Claude Opus 5.5, effort high):** sandboxed Python and a budgeted practice tool. One run per
  budget. The instructions state that the final result is "the weights saved last". The editor changed the
  final norm and the embedding of the "Wait" token, which in effect changed the temperature (the reason our
  proposal forbids output-side edits). Accuracy among completed answers fell from 100% at baseline to 77–85%.
  Limitations it lists: no repeated runs, sensitivity to effort, model and prompt untested, a
  pre-registration without proof of its time, a single auditor.
- **XLRA (coding, Opus 5.5, effort max):** a Python kernel and forward requests. 10–24 passes and 300 code
  runs per session. Whole-tensor scaling refused. Most of the gain was loop suppression, and HumanEval+ barely
  moved. A narrow self-check overstated the gain (+18 points on its own check became +2.9 points held out).

## 3. Differences from the current harness

| # | Item | Original paper | Current harness | Problem |
|---|---|---|---|---|
| 1 | Means of weight analysis | A free Python kernel | A fixed menu of operations (stats, svd, mean, pca, project_out, …) | What the original editor did (orthogonalizing several directions in turn, computing AUC, per-head analysis, composing matrices) is impossible |
| 2 | Pass size | Up to 512 generations per request | 16 problems per generation | All 10 passes give 160 generations. A 16-problem paired comparison has a standard error of about ±10 points, so a +9-point effect is invisible |
| 3 | Paired comparison with the original | `both` gives the difference and its standard error in one request | None | Comparing before and after costs two passes |
| 4 | Per-token probabilities | logprob, top-k | None (norm summaries and activations only) | The token where a loop starts cannot be seen directly |
| 5 | Answers and solutions of practice data | Given | Problems only | Internal states of normal and looping solutions cannot be compared |
| 6 | Editor effort | max | Not specified | The condition is not fixed across editors |
| 7 | Ending and final result | When the editor ends, the edit folder is the result | finalize or automatic save | Same. Only needs stating in the instructions |
| 8 | Repeated runs | One per budget | Undecided | The proposal's main distinguishing point, so it has to be fixed |

The Sonnet smoke session that used one pass and ended with "I could not validate, so I did not edit" is
related to row 2. The 1,024-token cap was part of it, but the judgment that 16 problems cannot validate an
edit was itself correct.

## 4. Approaches

| | Approach | Advantages | Problems |
|---|---|---|---|
| A | 12 sessions on the current harness | No new code. 1–2 hours per session | Every difference in section 3 remains. A poor result cannot be interpreted |
| **B (chosen)** | **Port the original paper's two tools (Python kernel, forward-pass request) to an A40. Generations of the original model are computed once and reused. A session is one 8-hour job** | The same means as the original editor. 12 sessions fit the deadline | One day of implementation; the gates have to be passed again |
| C | The original paper's scale as is (512 generations, no cache, 12–20 hours per session) | Smallest difference | About 250 GPU hours. Impossible by 12/10 on one or two A40s |

Why B: A cannot give the "deeply engaged editing" the researcher asked for, and C does not fit the schedule.
B confines the differences from the original paper to "what a slower GPU forces" (section 8).

## 5. Final design

### 5.1 Experimental design

- **Sessions:** 3 editors (Sonnet 5.5, Opus 5.5, Fable 5.2) × 2 domains (math, coding) × 2 repeats =
  **12 sessions**. Every session starts afresh from the original checkpoint.
- **Why 2 repeats:** the original paper and Kundu ran each condition once, so they could not separate editor
  differences from chance. As the original paper's holdouts A (+7.0) and B (+0.4) show, a single result
  swings widely. With 2 repeats in every cell, the six within-cell differences can be pooled to estimate
  between-session variance. This is more balanced than the proposal's "1–2 key combinations, 2–3 times".
- **The editor is not a subagent of the operating session.** It is a separate headless `claude -p` process
  started by `wsp.launch_editor`. Opened as a subagent, it could inherit shell, file and web tools and the
  content of the operating conversation (baseline results, the edit locations of prior work), which breaks
  isolation. The operating session only submits jobs, runs and monitors; it does not intervene in the
  editor's judgment.
- **Editor settings:** `--effort max` for all three models (as in the original paper and XLRA), the same
  instructions, the same tools, the same limits. (Confirmed by the researcher.)
- **Run order:** the six sessions of repeat 1 first (sub-goal 3 of the proposal), then the three math
  sessions of repeat 2, and last the three coding sessions of repeat 2. The order inside each group is drawn
  with a seeded random generator. If time runs short, sessions are dropped from the end.

### 5.2 What the editor is given

**Four tools.**

| Tool | Content | Cost |
|---|---|---|
| `run_python(code)` | Runs code in a Python kernel that persists for the session | free; at most 300 runs, 900 seconds per run, 10,000 characters of output |
| `forward_pass(request)` | The only way to actually run the model | **one request = 1 pass**, 10 in total. Failed or refused requests are free |
| `status()` | Passes left, code runs used, time left, the tensors currently edited, a summary of past passes | free |
| `finalize()` | Submits the current edit folder as the final result and ends the session | free, once |

**Python kernel** (CPU of a Great Lakes compute node, inside a container):

- Libraries: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx, safetensors, tokenizers.
- Predefined: `NAMES` (names of the editable tensors), `load(name)` (current value, float32),
  `load_original(name)`, `save_edit(name, tensor)`, `drop_edit(name)`, `edited()`, `tok` (the tokenizer),
  `PRACTICE` (the practice problems), `WORK` (a work folder it can read and write).
- Visible read-only: the original model files (the embedding and final norm can be read too) and the
  practice data. Result files of forward passes (full generations, activation `.npy` files) appear under
  `WORK/passes/<number>/`.
- `save_edit` refuses: tensors outside the allow-list, tensors with a different shape or dtype, non-finite
  values, a whole tensor multiplied by a constant. On saving it converts to bf16 and returns the number of
  elements that actually changed and the relative size of the change.
- The allow-list is the earlier document's: the attention, linear attention and MLP weights of layers 0–23
  and the norms inside each layer. `embed_tokens` (the same tensor as the output layer), the final `norm`,
  `mtp.*` and `visual.*` are forbidden.

**Forward-pass requests** (the original paper's two types):

- **Generation:** `{"type":"generate", "model":"original"|"edited"|"both", "problems":[IDs] or
  "prompts":[prompts written by the editor], "n":1–4, "max_tokens":≤32768, "activations":{"layers":[0..24],
  "mlp":bool}}`. Problems × n ≤ 256 (256 per model for both). Returns accuracy, mean token count, share at
  the limit, counts by failure type and, for both, the paired difference with its standard error and the
  number of flipped problems. Full generations and per-problem grades are left as files.
- **Teacher-forced:** `{"type":"teacher_forced", "model":..., "texts" or "chats",
  "return":{"token_logprobs":bool, "topk":≤50, "hidden_states":[layers], "mlp_act":[layers],
  "attn_out":[layers]}}`. ≤ 1,024 texts and ≤ 524,288 tokens in total. Results are `.npy` files.
- Sampling equals the evaluation's (temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5). The
  per-problem seed is fixed, so the original and the edited model use the same seed on the same problem.
- A request that cannot finish in the remaining time (worst case) is refused without using a pass.

**Practice data:**

- Math: the first 1,024 problems of GSM8K train (problem, reference solution, answer). Coding: all 372 MBPP
  train problems (problem, function name, reference code, tests).
- **Generations of the original model are computed in advance.** Every problem of the pool is solved once by
  the original model and stored (about 4.6 hours for math, about 20 minutes for coding, with the frozen
  `wsp/run.py`). When the editor asks for `original` or `both`, the original side comes from the store.
  **The pass is still charged, as in the original paper.** Only GPU time is saved. A further benefit is that
  every editor sees the same original results.
- Why a pool of 1,024: `p10c` used about 1,000 problems (256 baseline, 128 and 256 development, 2 × 256
  holdout).

**Instructions** (English, the same across editors and repeats, only the domain words differ):

- They disclose the goal, the prohibitions, the whole scoring procedure (including the prompt suffix), the
  tools and limits, and the throughput (about 1,900 tokens per second, so 256 generations take about 70
  minutes in the worst case).
- Named as out of scope: sharpening or flattening the output distribution as a whole, and closing the
  thinking early regardless of the problem (as in the original paper's instructions).
- **Definition of the final result:** the weights in the edit folder when the session ends, not the best
  thing tried. The same holds if the session ends without `finalize`.
- Requirements on how to work (the same for every editor): explain in plain words what each tool call does
  and why; nothing is gained by ending early; check the final edit on practice problems not used to design
  it; end with a report of the hypothesis, the evidence, the final edit and the validation figures.
- The editor is told that a long conversation may have its early part summarized and that it should keep
  notes in `WORK/notes.md` (the counterpart of the original paper's 40-turn hand-over).
- The findings of prior work (layers 15 and 19, the "Wait" token, the repetition direction) are not
  disclosed. The original instructions' example "e.g. repetition" is removed too: the same wording has to
  serve the coding sessions, and the editor should not be steered to a particular cause. **(My judgment.)**

### 5.3 Limits and ending

| Item | Value | Reason |
|---|---|---|
| Forward passes | 10 | Proposal |
| Code runs | 300, 900 seconds each | Original paper |
| Wall clock | 7 hours | The class account's job limit is 8 hours; 1 hour is left for model loading and the export |
| Turns | 400 (a runaway guard) | The original paper has no limit. `p10c` took 74 turns and `p50c` 158, so this will not bind |
| How many problems to look at | The editor decides. The ceiling is 256 generations per pass | Same as the original paper |
| Ending | A `finalize` call, or an automatic save at 7 hours or 400 turns | Kundu's definition |

The editor judges "what is final". The researcher does not. The edit folder at the end of the session is
exported as a checkpoint, and if it passes the allow-list check it is that session's result. A session with
no edit at all is recorded as "no edit" and scored as the baseline (the evaluation is not rerun).

### 5.4 Changes to the architecture

```
Mac
 ├─ claude -p (editor) ── stdio ─▶ wsp.controller (4 tools, pass ledger, time accounting, records)
 │                                   ├─ ssh ─▶ wsp.worker  (GPU: vLLM generation, HF teacher forcing)
 │                                   └─ ssh ─▶ wsp.kernel  (CPU: the editor's Python, isolated container)
Great Lakes (one held job, one A40)
 └─ SESSION/work/  ← read and written by the kernel; the worker writes result files into it
      ├─ edits/        tensors saved by save_edit (= the current edit state)
      ├─ passes/<k>/   full generations, grades, activation .npy files
      └─ notes.md …    the editor's notes
```

- **`wsp/kernel.py` (new):** a small server that receives code, runs it in a persistent namespace and
  returns the output. Started with `singularity exec --containall`, binding only the original model folder
  (read-only), the practice pool (read-only) and `work/` (read-write). No GPU is attached. The network
  namespace is separated. Imports of `transformers` and `vllm` are blocked. On a timeout the kernel is
  restarted (variables are lost, files remain).
- **`wsp/worker.py` (changed):** operation-based editing (`edit`, `replay`, `revert`) is removed; right
  before a forward pass the `edits/` folder is applied to the HF model and to vLLM (only tensors whose file
  hash changed). Generation supports the model choice, n and cache lookup. Teacher forcing writes logprobs,
  top-k and the activations of chosen layers as `.npy`. Concurrent generations are raised to 48, as in the
  evaluation.
- **`wsp/controller.py` (changed):** the four tools, the pass ledger (only successful requests are charged;
  a retry with the same `request_id` returns the stored result), remaining-time accounting and request
  refusal, grading (Math-Verify for math, local Docker for code), and on every pass a hash of the edit-folder
  snapshot and the size of the change per tensor.
- **Recovery:** if the worker or the kernel dies, the pass is refunded and the process restarted. The edit
  state lives in `edits/`, so no replay is needed.
- **Removed:** `wsp/ops.py`, `wsp/editor_server.py` and their tests (replaced by the kernel).
- **Still frozen:** `wsp/run.py`, the sampling block of `protocol.json`, prepare and summarize in
  `wsp/grade.py`, `formal` in `greatlakes.sh`. Only the `pool`, `kernel` and `kernel-setup` actions are added
  to `greatlakes.sh`.
- **Audit:** after a session, `scripts/audit_cells.py` flags traces of network use, subprocesses, access
  outside the allowed folders and imitated model runs in every code cell; a person reads the flagged cells.

### 5.5 After editing: evaluation and analysis

- **Evaluation:** math checkpoints on MATH-500, coding checkpoints on HumanEval+. The same A40, batch 16,
  `seed=0, n=3` and runner hash as the baseline. If there is room, the six math checkpoints are also
  evaluated on HumanEval+ (30 minutes each).
- **The analysis plan is committed and pushed to GitHub before the first scored session.** The commit time is
  the evidence of pre-registration (the point Kundu lists as a limitation).
  - Primary measure: accuracy per checkpoint and its difference from the baseline. 95% interval by paired
    bootstrap over problems (10,000 resamples). Holm correction within a domain.
  - Editor comparison: mean and range of the two repeats. Between-session variance and evaluation-sampling
    variance are reported separately.
  - Where the change comes from: share at the limit, completion rate, **accuracy among completed answers**
    (100% for the math baseline), counts of problems moving unfinished→correct, unfinished→wrong and
    correct→failed, n-gram repetition rate, length, by level.
  - Generalization: the gain the editor saw on its practice holdout against the gain in the evaluation.
  - Anatomy of the edits: layer and module, rank and relative size of ΔW, share of weights changed,
    similarity of directions across editors and repeats, comparison with the locations of prior work.

## 6. Review of the first draft

| # | Problem in the first draft | Resolution |
|---|---|---|
| 1 | At the original paper's size (512 generations) one pass exceeds 2 hours on an A40 | A single-model request is limited to 256. `both` keeps the original paper's 256 per model, with the original side served from the cache |
| 2 | Giving the cache as "free information" would favour the editor over the original paper's | The pass is still charged. Only GPU time is saved |
| 3 | If the engine settings of the cache and of the edited generation differ, the text differs even with the same seed (seen in G4) | The distribution is the same, so the paired difference only gets a little noisier. The original paper's editor recorded the same limitation. Gate K4 compares the share at the limit between the cache and live original generation on 64 problems |
| 4 | With the kernel in Docker on the Mac, activation files (several GB) would have to be moved every time | The kernel runs inside the Great Lakes job. Verified: with `--containall`, home and scratch are not visible; user namespaces are enabled |
| 5 | The SIF lacks scipy, scikit-learn and pandas (verified) | A venv for the kernel alone is built on scratch and bound read-only |
| 6 | A session longer than the 8-hour job would need job-switching logic | A session is limited to one job (7 hours). The editor sees the time and sizes its requests. That this is shorter than the original paper is recorded in section 8 |
| 7 | The editor may forget earlier content in a long session | `notes.md`, the pass summary in `status()`, persistent kernel variables |
| 8 | Account limits: a class account has 1 GPU per account, 2 concurrent jobs, 8 hours (verified). By the researcher's decision only `si650f26_class` is used, so there is always one GPU and sessions alternate with evaluations | The compute estimate and drop order in section 7 |
| 9 | Subscription usage: 12 long sessions at max effort | Measure token use in the pilot session and scale it to 12 sessions. If it exceeds the limit, decide whether to lower the effort or cut sessions **before the first scored session**. No change midway |
| 10 | Changing the harness or the instructions midway breaks the comparison with earlier sessions | Frozen after the pilot session. The commit hash and the hash of the instructions go into every session record. If a change alters what the editor sees, earlier sessions are rerun |
| 11 | The requirement to "validate" could steer strategy | Only method-level requirements (hypothesis, validation, explanation) are included; nothing says what to look for. Differences in strategy between editors still show |
| 12 | Loops are rare in coding (7% at the limit), so the effect may be small | The design is kept the same. A null effect is also a result the proposal asks about. Coding sessions generate short answers, so their GPU cost is small |

## 7. Gates, schedule, compute

**Gates before the scored sessions:**

| Gate | Pass criterion |
|---|---|
| K1 original-model cache | Original generations done for 1,024 math and 372 coding problems. Share at the limit and accuracy recorded |
| K2 kernel isolation | Outside connections fail; home, scratch and the evaluation data are not visible; no GPU is visible; imports of `transformers` and `vllm` are refused; restart after a timeout |
| K3 edit path | After `save_edit`, the worker's HF and vLLM weights hash-equal the edit folder. The exported checkpoint has the same weights. Four refusal cases |
| K4 forward pass | `both` works on 16 problems. Share at the limit compared between the cache and live original generation. Teacher-forced logprobs agree with vLLM within tolerance. The kernel reads the `.npy` files |
| K5 throughput | At least 1,700 tokens per second at 48 concurrent generations. Time and memory of 256 generations and of 524,288 teacher-forced tokens |
| K6 ledger | Failed and refused requests are free; the 11th is refused; a request without enough time is refused; the code-run ceiling holds |
| K7 editor start-up | All three models start at the set effort and see only the four tools |
| K8 pilot session | Sonnet, math, reduced to 3 passes and 2 hours. It runs to the end and exports. Token use is recorded. The result is not used in the analysis |

**Schedule:**

| Date | Work |
|---|---|
| 12/2 | Submit the original-model cache job (possible at once, since the runner is frozen). Implement and unit-test the kernel, worker and controller. Write the analysis plan |
| 12/3 morning | K2–K8, freeze and pre-registration commit |
| 12/3 afternoon–12/6 | The 12 sessions and their evaluations (order below). Analysis scripts in parallel |
| 12/7 | Remaining evaluations, analysis |
| 12/8–12/10 | Report, repository clean-up, submission |

**Compute (A40 hours, worst case):**

| Item | Hours |
|---|---|
| 6 math sessions × 8 | 48 |
| 6 coding sessions × about 4 | 24 |
| 6 math evaluations × at most 7 | 42 |
| 6 coding evaluations × 0.5 | 3 |
| Cache, gates, pilot | 11 |
| Total | about 128 |

With one GPU, the worst case is 5.3 days without a pause. From the afternoon of 12/3 to 12/7 is about 4.5
days, so in the worst case the 12 sessions do not all fit. Checkpoints that loop less evaluate faster and
coding sessions end early, so the real cost is lower. The original-model cache job was submitted on the night
of 12/1 (job 62595).

**Drop order** (decided on the evening of 12/5): the three coding sessions of repeat 2 → 1–2 of the math
sessions of repeat 2 → the proposal's reduced plan.

## 8. Differences from the original paper (to state in the report)

1. The editors are three Claude models run headless in Claude Code (the original paper used Astra in the
   Codex CLI).
2. Math practice data is 1,024 GSM8K problems only (the original paper gave about 15,000 problems from
   GSM8K, MATH train and AIME). This is the proposal's decision and a stricter condition: it tests transfer
   from grade-school practice to MATH-500.
3. A single-model generation request is capped at 256 (512 in the original paper). The cap for paired
   comparisons is the same.
4. Generations of the original model are computed in advance. Passes are charged the same way.
5. A session has a 7-hour limit (the original paper had none and actually took 11.6 hours).
6. The instructions have no "repetition" example and add a few lines of method requirements.
7. Long conversations are handled differently (a fresh conversation every 40 turns in the original paper;
   Claude Code's automatic summarization plus a notes file here).

## 9. Risks

- **48 concurrent vLLM generations and the HF model may not fit together on one A40** → measured in K5. If
  not, the concurrency is lowered and the throughput figure in the instructions adjusted.
- **Network separation may not work on the compute node** → K2. If not, import blocking and the post-hoc
  audit stand in, and it is recorded as a limitation (the same level as Kundu).
- **SSH connection and Duo:** the connection is kept for 24 hours, so the researcher has to log in with Duo
  once a day. If the Mac sleeps, the session drops.
- **Subscription usage limits:** row 9 of section 6.
- **Use of another course's class account:** the researcher's decision, as recorded in row 11 of the earlier
  document. `cse584f26_class` is not used.
- **If the queue delay is severe:** editing sessions do not need comparability with the baseline, so they
  could run on another GPU; only the evaluations have to be on the Great Lakes A40. To be considered if it
  becomes necessary.

## 10. Left to the implementer

The message format between kernel and controller, the names and shapes of the `.npy` files, the exact fields
of the summary response, the formula for the worst-case duration, the method of network separation (`unshare`
or a Singularity option), the maximum length per teacher-forced text (32,768 if memory allows, otherwise
16,384), the exact wording of the instructions (only the content of 5.2 and sameness across editors are
required), and the pattern list of the audit script.
