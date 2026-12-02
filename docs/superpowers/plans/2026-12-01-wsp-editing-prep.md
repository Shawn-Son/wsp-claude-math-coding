# WSP Editing Prep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reach the state where a real WSP editing session can start: Mac controller MCP server + Great Lakes GPU worker, verified by gates G1–G8.

**Architecture:** Claude Code (headless, isolated) talks MCP over stdio to `wsp.controller` on the Mac. The controller owns the pass journal, edit log, output store and grading, and drives `wsp.worker` on a Great Lakes A40 over SSH using a JSON-lines protocol. The worker holds an HF model (master weights, probes) and a vLLM engine (practice generation) kept in sync after each edit.

**Tech Stack:** Python 3.12, torch, transformers, vLLM 0.34.0 (GL SIF), mcp 2.3.0, math-verify 0.9.0, Docker grader `wsp-grader`, Slurm `si650f26_class` / `spgpu`.

**Spec:** `docs/superpowers/specs/2026-12-01-wsp-editing-prep-design.md`

## Global Constraints

- Do not modify `wsp/run.py`, the `sampling`/`evaluation_sampling` blocks of `protocol.json`, `wsp/grade.py` `prepare`/`summarize`, or the `formal` branch of `scripts/greatlakes.sh`.
- Pass = one model execution call: generate ≤ 16 (`protocol.json` `practice_batch`) or probe ≤ 8 (`probe_batch`); 10 per session (`editor_passes`). Weight-only and vector ops are free.
- Practice generation uses `protocol.json` `sampling` unchanged (presence_penalty 1.5, max_tokens 32768), n=1, `seed_for(task_id)`, chat template with `enable_thinking=True`, `skip_special_tokens=False`.
- Editable: `model.language_model.layers.{0..23}.{self_attn|linear_attn|mlp|input_layernorm|post_attention_layernorm}…weight`. Forbidden: `embed_tokens` (tied output layer), final `norm`, `mtp.*`, `visual.*`, `lm_head`.
- After every weight sync to vLLM, reset its prefix cache.
- Probe forward context ≤ 16384 tokens; captured positions ≤ 512 per item.
- Tool responses never contain full generations; summaries carry the first and last 600 characters; `read_output` returns ≤ 8000 characters.
- Infra failure mid-pass refunds the pass and logs it.
- Editor: `--strict-mcp-config --tools "" --allowedTools "mcp__wsp__*" --setting-sources ""`, same prompt across editors, `--max-turns 200`, 6 h wall clock, no hints about prior work.
- Generated code runs only in the local Docker grader.

## Review Focus

1. SSH drop or worker crash during a generate pass → pass refunded, worker restarted, edits replayed, checksum equal (Task 4 test `test_worker_crash_refunds_and_replays`).
2. Editor passes the same `request_id` again after a crash → returns saved result or a clear error, never double-charges (Task 4 `test_retry_same_request_id`).
3. Edit rounds away in bf16 → response reports `changed: 0` rather than silently succeeding (Task 2 `test_tiny_edit_reports_zero_changed`).
4. Worker prints non-protocol text to stdout (vLLM logs) → controller ignores it (Task 4 `test_client_ignores_noise_lines`).
5. Editor exits without `finalize` → controller exports on shutdown and marks `auto_finalized` (Task 4 `test_shutdown_auto_finalizes`).

---

### Task 1: Allowlist and refund policy

**Files:** Modify `wsp/editor.py` (`editable`, `PracticeSession.request`); Test `tests/test_setup.py`

**Interfaces:** Produces `editable(name: str) -> bool`; `PracticeSession.request(...)` unchanged signature plus `PracticeSession.refund(request_id: str, reason: str) -> None`.

- [ ] Tests: `editable("mtp.layers.0.mlp.gate_proj.weight") is False`; `editable("model.language_model.layers.3.input_layernorm.weight") is True`; `editable("model.language_model.embed_tokens.weight") is False`; `editable("model.visual.blocks.0.mlp.linear_fc1.weight") is False`; `test_refund_frees_pass`: after 10 calls with one refunded, an 11th call succeeds and the journal entry shows `refunded` with reason.
- [ ] `execute` raising `WorkerError` inside `request` → refund automatically, re-raise.
- [ ] Run `python -m unittest tests.test_setup -v` → PASS. Commit.

### Task 2: Tensor and vector ops (`wsp/ops.py`)

**Files:** Create `wsp/ops.py`; Test `tests/test_ops.py`

**Interfaces (all torch, pure, CPU-testable):**
- `apply_edit(weight: Tensor, op: dict) -> dict` in place, returns `{"changed": int, "l2": float}`. Ops: `add_to_columns{columns, vector, scale}`, `rank1_update{u, v, alpha}` (W += α u vᵀ), `project_out{vector, side: "output"|"input", strength}` (output: W −= s·d dᵀW; input: W −= s·W d dᵀ; d normalized), `scale{indices, factor, axis: 0|1}` (1-D: entries).
- `vector_op(store: dict[str, Tensor], acts: dict, op: dict) -> dict`: `mean{set, layer, kind, positions?}`, `diff{a, b}`, `normalize{a}`, `cosine{a, b}` → float, `pca{set, layer, kind, k}` → names, `get{name, offset, count≤4096}`.
- `weight_query(weight: Tensor, op: dict) -> dict`: `stats{axis}` (top-32 norms with indices), `svd{k≤16}` (singular values, stores vectors), `apply{vector, side}` (W·v or vᵀW, stored).

- [ ] Tests: each edit op against a hand-computed 4×3 example; `test_tiny_edit_reports_zero_changed` (bf16, 1e-8 add → changed 0); `project_out` twice with strength 1 is idempotent; shape mismatch raises `ValueError`; non-finite result raises and leaves weight unchanged.
- [ ] Install CPU torch in `.venv` for local tests. Run `python -m unittest tests.test_ops -v` → PASS. Commit.

### Task 3: Worker (`wsp/worker.py`) and GL entry points

**Files:** Create `wsp/worker.py`; Modify `scripts/greatlakes.sh` (new `hold`, `worker` actions only); Create `scripts/gl-sync.sh`

**Interfaces:**
- Protocol: request line `{"id": int, "op": str, "args": {...}}` on stdin; reply line `WSPMSG {"id", "ok": bool, "result"|"error"}` on the original stdout (fd dup'd at start; `sys.stdout` redirected to stderr).
- Ops: `ready`, `generate{rows:[{id,prompt}], dataset}` → `[{id, raw, final, tokens, finish_reason}]`; `probe{items:[{id, prompt, output_text?, end, capture≤512}], name}` → per-item layer-norm summary, stores activation set `name` (residual after each layer, `mlp` out, attention out; fp16; persisted under `SESSION/acts/`); `list_weights`; `read_weights`; `weight_query`; `vector_op`; `edit{name, op}` → `{revision, changed, l2, resolved}` (resolved = vectors inlined as lists for the log); `replay{ops}`; `revert{revision}`; `checksum` (sha256 over edited tensors); `export{output}` → `export_checkpoint` + `inspect_delta` result.
- vLLM: same constructor args as `run.py` except `max_num_seqs=16`, `gpu_memory_utilization=0.55`; weight sync via `llm.collective_rpc` calling `model_runner.model.load_weights(weights=[(hf_name, cpu_tensor)])`, then `llm.reset_prefix_cache()`.
- `greatlakes.sh ROOT hold` sleeps for the allocation; `greatlakes.sh ROOT worker SESSION_DIR` runs `python -m wsp.worker SESSION_DIR` inside the SIF with `--nv`.
- `scripts/gl-sync.sh`: rsync code (no `data/ runs/ .venv/ .git/`) to `~/wsp-greatlakes` over the control socket.

- [ ] Local test with a stub engine: protocol round-trip, noise on stdout ignored by reader, unknown op → `ok: false`.
- [ ] Commit. (GPU behaviour verified in Task 6.)

### Task 4: Controller MCP server (`wsp/controller.py`)

**Files:** Create `wsp/controller.py`, `wsp/worker_client.py`, `tests/fake_worker.py`; Test `tests/test_controller.py`

**Interfaces:**
- `WorkerClient(command: list[str])`: `.call(op, args, timeout) -> result`, raises `WorkerError` on exit/timeout; `.restart()`; ignores lines without `WSPMSG `.
- `Controller(session_dir, domain, practice_root, client_factory, grader_cmd)`: tool methods (also registered as MCP tools) `list_practice`, `practice_generate(request_id, task_ids)`, `practice_probe(request_id, task_ids, source, end, capture, name)`, `read_output(task_id, start, length)`, `vector_op(op)`, `list_weights`, `read_weights`, `weight_query(name, op)`, `edit(name, op)`, `list_edits`, `revert(revision)`, `finalize()`, `shutdown()`.
- Session files: `passes.json`, `edit_log.jsonl`, `tool_calls.jsonl`, `outputs/<digest(id)>-<request_id>.json`, `edits.json`, `checkpoint.json` (GL path + delta checksum).
- Summary per item: `{id, grade, tokens, finish_reason, distinct4_tail, head, tail}`; `distinct4_tail` = distinct 4-gram ratio over the last 2000 whitespace tokens.
- Grading: math → `math_grade(final, answer)`; coding → write bundle, run `scripts/grade-code.sh` (Docker) and read JSON.
- Startup returns immediately; worker launched in a background thread; tools wait for `ready`.

- [ ] Tests with `tests/fake_worker.py` (subprocess speaking the protocol, deterministic outputs): `test_pass_budget_and_eval_ids_rejected`, `test_retry_same_request_id`, `test_worker_crash_refunds_and_replays` (fake exits mid-generate; after restart checksum equals pre-crash), `test_client_ignores_noise_lines`, `test_summary_excludes_full_text` (response JSON < 20 kB for 16 × 30 k-char outputs), `test_shutdown_auto_finalizes`, `test_revert_replays_prefix`.
- [ ] Install `mcp==2.3.0` in `.venv`. Run `python -m unittest discover -s tests -v` → PASS. Commit.

### Task 5: Editor launcher and prompts

**Files:** Create `wsp/launch_editor.py`, `prompts/editor-math.md`, `prompts/editor-coding.md`

**Interfaces:** `python -m wsp.launch_editor {sonnet|opus|fable} {math|coding} REPEAT --gl-job JOBID [--smoke-max-tokens N]` → creates `runs/editing/<editor>-<domain>-r<REPEAT>/`, an empty working dir, the MCP config, runs `claude -p` with the Global Constraints flags plus `--model claude-sonnet-5-5|claude-opus-5-5|claude-fable-5-2 --output-format stream-json --verbose --max-turns 200`, env `MCP_TOOL_TIMEOUT=3600000`, kills after 6 h, saves `transcript.jsonl`.

- [ ] Prompt text: goal, rules, pass definition, tool list, finalize instruction; identical except domain words; no prior-work hints.
- [ ] Test: dry-run flag prints the exact command and config; assert flags present and model ids mapped. Commit.

### Task 6: Great Lakes gates G1–G4, G7, G8 (runbook, needs user's Duo login)

- [ ] G1: open control socket; `sacctmgr`/`my_accounts` confirm `si650f26_class`; `sbatch -A si650f26_class -p spgpu --gres=gpu:1 -t 01:00:00 … greatlakes.sh ROOT hold`; from login node `srun --jobid=J --overlap … nvidia-smi` shows an A40.
- [ ] G2: read `baseline-a40` summaries (expect 114/1500 and 129/492); rsync raw outputs to local `runs/baseline-a40/`.
- [ ] Sync code with `scripts/gl-sync.sh`; run `unittest` inside the SIF.
- [ ] G3: worker equivalence script (`scripts/gate_g3.py`): next-token logprobs HF vs vLLM on 4 practice prompts, before and after a test `rank1_update`, max abs diff < 0.05; revert → generation identical to unedited; replay checksum equal.
- [ ] G4: zero-edit export → empty `inspect_delta`; synthetic-edit export run through `wsp.run gsm8k … --checkpoint` on 2 items with `--max-tokens 256` matches worker generation for the same edit.
- [ ] G7: read existing `bench/batch-32` outputs (32 GSM8K × 3) → token-limit rate; report to user.
- [ ] G8: time one 16-item full-length generate pass in the worker.

### Task 7: Live gates G5–G6

- [ ] G5: `launch_editor sonnet math 0 --smoke-max-tokens 1024`; first stream-json `init` event lists only `mcp__wsp__*` tools, no hooks/CLAUDE.md/memory; scripted check that an evaluation id and an 11th pass are rejected (unit-tested, re-confirmed live via the journal).
- [ ] G6: same smoke session, ≥ 3 passes, no export allowed; transcript, tool log, outputs all present; largest tool response < 20 kB.
- [ ] Record gate results in `runs/editing/GATES.md`; update memory; commit.
