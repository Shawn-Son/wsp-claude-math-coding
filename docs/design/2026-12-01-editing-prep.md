# Design: everything needed before the first editing session

Written 2026-12-01 · Status when written: awaiting approval · Deadline 2026-12-10

> English translation of the Korean original (kept in the git history of this file). Section 4.3 (the tool
> list) and the pass sizes were replaced the same day by
> [`2026-12-01-editing-protocol.md`](2026-12-01-editing-protocol.md); the rest (architecture, isolation,
> frozen files, evaluation path) still applies.

## 1. Purpose

The baseline is done (Great Lakes A40, batch 16, commit `267787f`). This document fixes the design and the
acceptance checks needed to reach **a state where the first real editing session can start**. Running the
edits, evaluating the edited models, the analysis and the report are out of scope; only their schedule is
given.

The scope is the proposal's: 3 editors (Sonnet 5.5, Opus 5.5, Fable 5.2) × math and coding = 6 sessions, with
1–2 main combinations repeated (about 8 sessions in total). The GPU is Great Lakes `si650f26_class` (1 GPU,
8 hours per job, 2 jobs at a time).

## 2. Constraints

- **Rules (proposal):** no gradients, 10 forward passes, evaluation data hidden, no edits to the output layer
  or the final norm, a turn limit.
- **Comparability with the baseline:** edited models are evaluated on the same `spgpu` A40, batch 16, the same
  SIF and the same generation and grading code as the baseline. `wsp/run.py`, the sampling block of
  `protocol.json`, prepare/summarize in `wsp/grade.py` and the `formal` branch of `scripts/greatlakes.sh` are
  **frozen**. The hash of run.py is written to the manifest, so changing it breaks the comparison. New
  features go into new modules only.
- **Isolation:** the editor has no shell, file or web access and sees practice data only. Generated code is
  never executed on the GPU machine; it runs only in the Docker grader on the local Mac (`wsp-grader`, already
  built).
- **Model facts (Qwen3.5-0.8B config):** 24 layers (18 linear attention + 6 full attention, every fourth one
  full), hidden size 1024, MLP intermediate size 3584, `tie_word_embeddings: true`. So `embed_tokens` is the
  same tensor as the output layer and may not be edited. `mtp.*` (multi-token prediction) and `visual.*` are
  not used in text generation.

## 3. Approaches

| | Approach | Advantages | Problems |
|---|---|---|---|
| A | Run the existing `editor_server.py` as is on a Great Lakes compute node | Least new code | HF `generate` produces one problem at a time up to 32k tokens, so one pass takes hours. Great Lakes has no Docker, so MBPP grading cannot be isolated. If the job dies, every edit is lost |
| **B (chosen)** | **A controller MCP server on the Mac, a GPU worker on Great Lakes, connected over SSH** | Batched vLLM generation under the same sampling as the evaluation. Grading isolated in Docker on the Mac. The edit log lives on the Mac, so a restarted worker is restored by replay | Two new modules; the SSH path has to be verified |
| C | The editor submits an edit script and each pass is a Slurm job | Simple to build | Queue time on every pass, and no interaction, which leaves little to analyse about editing strategy |

Why B: A fails on both speed and isolation, and C does not fit the schedule at 10 passes × queue time.

## 4. Architecture (approach B)

```
Mac
 ├─ claude -p (editor, isolated headless session)
 │     └─ stdio ─▶ wsp.controller  (MCP server, trusted side)
 │                   ├─ pass ledger (reuses the existing PracticeSession)
 │                   ├─ edit log, store of generated outputs, tool-call log
 │                   ├─ grading: math with math-verify, MBPP in the Docker grader
 │                   └─ ssh -S ~/.ssh/cm-greatlakes ... ─┐
Great Lakes (si650f26_class, spgpu A40, 8 h held job)     │
 └─ srun --jobid=J --overlap singularity exec --nv … python -m wsp.worker  ◀┘
       ├─ HF model (source of truth for edited weights, probe computation)
       ├─ vLLM engine (practice generation, synchronized after each edit)
       └─ store of named vectors and activations (persisted in the session folder on scratch)
```

### 4.1 Worker (`wsp/worker.py`, Great Lakes)

- Talks to the controller in JSON lines over stdin/stdout. It does not use MCP, only an internal protocol.
- **The single source of truth for the weights is the HF model's parameters (bf16, on the GPU).** An edit is
  applied there and then synchronized to vLLM with `load_weights([(hf_name, tensor)])` (the same path as an
  RLHF weight update). Right after the sync, `reset_prefix_cache()` is called or prefix caching is turned
  off; otherwise pre-edit KV entries are reused.
- vLLM settings match run.py (seed 0, bf16, `max_model_len` 32768+4096, `skip_special_tokens=False`, chat
  template with `enable_thinking=True`, per-problem `seed_for(id)`). The differences are `max_num_seqs=16`
  and a `gpu_memory_utilization` of about 0.55, which leaves room for the HF model.
- Practice generation uses the sampling in `protocol.json` unchanged (presence_penalty 1.5, 32,768 tokens),
  n=1. Practice and evaluation conditions become the same, which removes the earlier mismatch.
- Small edits can vanish in bf16 rounding. Every edit returns the number of elements that actually changed
  and the L2 norm of the change.

### 4.2 Controller (`wsp/controller.py`, Mac)

- An MCP server over stdio. The local `.venv` needs `mcp==2.3.0` (currently 1.30.0).
- It reads `data/practice/` only and never opens the evaluation files.
- **Session folder:** `runs/editing/<editor>-<domain>-r<k>/`, holding `passes.json`, `edit_log.jsonl`,
  `tool_calls.jsonl`, `outputs/`, `transcript.jsonl` (the editor's stream-json), `edits.json` (the final
  diff) and the Great Lakes path of the checkpoint.
- **Saving context:** full generated outputs (up to 32k tokens × 16 problems) are only stored. A tool
  response carries a per-problem summary (grade, token count, finish_reason, a repetition measure, the first
  and last 600 characters). The full text is read in pieces with `read_output` (which costs no pass).
- **Recovery:** if ssh or the worker dies, the worker is restarted and `edit_log` is replayed to restore the
  same weights; the checksum is verified after the replay. A pass that ended without a result because of an
  infrastructure failure is **refunded and logged**. The existing code charges it, so that is changed.
- If the editor ends without `finalize`, the current state is exported automatically and recorded as
  "ended automatically".

### 4.3 Tools given to the editor

A "pass" is defined as **a call that runs the model on inputs**: a generation (up to 16 problems) or a probe
(up to 8 problems), 10 in total. Computations that only look at the weights are free. This definition matches
the proposal's "weight analysis on CPU".

| Kind | Tool | Cost |
|---|---|---|
| Data | `list_practice(offset, limit≤16)` | free |
| Generation | `practice_generate(request_id, ids≤16)`: generate, grade, summarize | **1 pass** |
| Probe | `practice_probe(request_id, ids≤8, source, window)`: teacher-forces the prompt and a window (up to 4,096 tokens) of a stored generation, stores per-layer and per-module outputs as a named activation set, and returns only a summary (norm per position, and so on) | **1 pass** |
| Reading results | `read_output(id, start, length≤8000 characters)` | free |
| Vector computation | `vector_op`: mean, difference, cosine and top-k PCA over stored activations, saved as a named vector | free |
| Weight analysis | `list_weights`, `read_weights(≤4096)`, `weight_stats` (row and column norms), `weight_svd(top-k)`, `apply_weight(name, vector)` (W·v, vᵀW), `logit_lens(vector)` (top tokens through the tied embedding, read-only) | free |
| Editing | `add_to_columns` (existing), `rank1_update(name, u, v, α)`, `project_out(name, vector, side, strength)`, `scale(name, index, factor)` | free |
| Management | `list_edits`, `revert(revision)`, `finalize()` | free |

- A vector argument can be a name or a literal value, so that 1024-dimensional vectors need not travel
  through the context every time.
- **Editable tensors:** `model.language_model.layers.{0..23}.{self_attn|linear_attn|mlp}.*.weight` and the
  RMSNorm weights inside each layer (`input_layernorm`, `post_attention_layernorm`). `embed_tokens` (= the
  output layer), the final `norm`, `mtp.*` and `visual.*` are forbidden. The current `editable()` allows
  `mtp.layers.*`; this is fixed.

### 4.4 Running the editor

```
cd <empty folder> && claude -p "$(cat prompts/editor-<domain>.md)" \
  --model <claude-sonnet-5-5|claude-opus-5-5|claude-fable-5-2> \
  --strict-mcp-config --mcp-config wsp-mcp.json --tools "" \
  --allowedTools "mcp__wsp__*" --setting-sources "" \
  --output-format stream-json --verbose --max-turns <N>
```

- `--bare` skips the keychain read and can break the subscription login, so it is not used. An empty folder
  and `--setting-sources ""` are used instead, and gate G5 checks that no plugin hook (for example a
  SessionStart hook) is injected.
- **Prompt:** in English, the same for every editor, with only the domain changed. It states the goal (raise
  performance on practice problems; the evaluation is hidden), the rules, the definition of a pass and the
  tools. The findings of prior work (layer 15 and 19 MLPs, the "Wait" token) are **not disclosed**.
- **Limits:** every session gets the same `--max-turns` (draft: 200) and a 6-hour wall clock. Six hours
  leaves time inside an 8-hour job for model loading and the export.

### 4.5 After editing (existing code reused)

1. `finalize`: the worker runs `export_checkpoint` on Great Lakes scratch (keeping the original file layout),
   then `inspect_delta` checks the allow-list and that every value is finite.
2. Evaluation: `sbatch -A si650f26_class -p spgpu --gres=gpu:1 -t 08:00:00 … greatlakes.sh ROOT formal
   math500 RUN_DIR CHECKPOINT`. Past 8 hours, the same command is submitted again and the run resumes.
3. Code is graded in Docker on the Mac with `scripts/greatlakes-grade-code.sh`.

## 5. Review against the proposal

| # | Finding | Resolution |
|---|---|---|
| 1 | "10 forward passes" is not defined | Fixed as above (one call that runs the model = 1 pass, weight computations are free) and stated in the report |
| 2 | Practice data is GSM8K only. The original study gave GSM8K and MATH train. If loops are rare on GSM8K, the editor gets no signal | G7 measures the GSM8K loop rate. If it is too low, the researcher decides whether to add MATH train (without MATH-500) |
| 3 | Practice generation differed from the evaluation (HF, no presence_penalty) | Solved by vLLM with the same sampling (4.1) |
| 4 | The output layer is forbidden, but the embeddings are tied to it | `embed_tokens` is explicitly forbidden. The bug that allowed `mtp.*` is fixed |
| 5 | Whether "internal weights only" includes the norms inside a layer is unclear | Included, following the proposal's wording **(my judgment)**. They can be excluded if preferred |
| 6 | Full 32k-token generations overflow the editor's context | Summary responses and `read_output` (4.2) |
| 7 | The statistics are not specific | Primary analysis: paired bootstrap over the 500 problems (difference in three-sample mean accuracy). Secondary: McNemar on majority-vote correctness. Holm correction over the six comparisons. Decomposition: completion rate and accuracy among problems that produced an answer |
| 8 | What "variance across repeated runs" means | Repeating the editing session itself with the same editor. Default: two more Opus × math sessions **(my judgment)**; can change after the first round |
| 9 | Fairness between editors | Same prompt, turn and time limits, tools. No web. No hints from prior work |
| 10 | Comparability with the baseline | The frozen list in section 2. An automatic check that the runner hash in each evaluation manifest equals the baseline's |
| 11 | Account | `si650f26_class` is another course's account. The researcher decided to use it; it is noted here only that this could be an issue under ARC policy |
| 12 | (Optional) cross-domain effect | Evaluating the math-edited models on HumanEval+ as well would strengthen the "removing an obstacle versus adding ability" discussion. Only if time remains |

## 6. Gates to pass before editing starts

| Gate | What | Pass criterion |
|---|---|---|
| G1 | Great Lakes access | ControlMaster works after the Duo login. A held spgpu A40 job runs under the si650 account, and `srun --jobid --overlap` works from the login node |
| G2 | Baseline check | The summary and grades on Great Lakes equal 114/1500 and 129/492. Raw outputs copied to local `runs/baseline-a40/` |
| G3 | Worker equivalence | (a) With no edit and after a test edit, next-token logprobs for 4 prompts agree between HF and vLLM within tolerance. (b) After an edit and a revert, generations equal the original's. (c) Weights restored by replay have the same checksum |
| G4 | Export path | A zero-edit export gives an empty `inspect_delta`. A synthetic edit, exported and run through `run.py --checkpoint` on 2 practice problems, matches the worker's post-edit generations |
| G5 | Isolation | The stream-json init event lists only `mcp__wsp__*` tools. No hooks, memory or CLAUDE.md are injected. A request for an evaluation ID and an 11th pass are refused |
| G6 | Live smoke run | Sonnet 5.5 with a 1,024-token smoke cap, 3 passes, export disabled. The transcript and logs are saved and response sizes are reasonable |
| G7 | Loop signal in practice | Researcher-side run (not shown to the editor): 48 GSM8K and 48 MBPP problems under the formal sampling, measuring how often the token limit is hit |
| G8 | Timing | Time of one 32k generation pass. Ten passes plus the editor's thinking time fit in 6 hours. Estimate: 16 problems × 32k = 524k tokens at about 1,400 tok/s, about 6 minutes |

Unit tests (with a fake worker): pass ledger, refund rule, edit-log replay, allow-list, size cap of summary
responses.

In parallel (no GPU needed): build the analysis scripts first on the baseline (bootstrap, McNemar, completion
rate and accuracy among answered problems, by level, n-gram repetition rate, length distribution).

## 7. Schedule and compute

| Date | Work |
|---|---|
| 12/1 | Design approval, G1–G2, start on the worker and controller |
| 12/2 | Implementation and unit tests, G3–G5 |
| 12/3 morning | G6–G8; first editing session in the afternoon |
| 12/3–12/6 | About 8 editing sessions (job slot A) + evaluation of edited models (slot B) |
| 12/6–12/8 | Analysis |
| 12/8–12/10 | Report, repository clean-up, submission |

Compute estimate: 5 math evaluations of at most 7 hours each, 3 coding evaluations, 8 editing sessions of
about 3–6 hours. With 2 concurrent jobs, 3–4 days is tight. Models that loop less evaluate faster.

## 8. Risks

- The weight-update API of vLLM 0.34 or the Qwen3.5 name mapping may differ from what is expected → checked
  in G3. The fallback is reloading the engine on every pass (1–2 extra minutes per pass).
- HF's Qwen3.5 linear attention may be slow or memory-hungry without the fla kernel → the probe window is
  limited to 4,096 tokens; check whether the SIF has fla.
- `srun --overlap` on a compute node or a long SSH connection may drop → recovery by replay (4.2).
- Claude subscription usage limits → space the sessions out, and do not run the Opus and Fable sessions on
  the same day.
- If the schedule slips, switch to the proposal's reduced plan (2 editors × math).

## 9. Left to the implementer

The internal JSON-lines message format, the exact definition of the repetition measure (draft: distinct
4-gram ratio over the last 2k tokens), the exact fields of the summary response, the wording of the editor
prompt (only its sameness across editors is required), and the details of the held-job script.
