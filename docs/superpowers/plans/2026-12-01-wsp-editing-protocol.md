# WSP Editing Protocol Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the editor the original paper's two tools (a free Python kernel and sized forward-pass requests) on the existing Mac-controller / Great Lakes-worker harness, ready for 12 sessions.

**Architecture:** The controller (Mac, MCP) exposes four tools and drives two remote processes inside one held A40 job: `wsp.worker` (GPU: vLLM generation, HF teacher forcing) and `wsp.kernel` (CPU, isolated container: the editor's Python). The edit state is a folder of full tensors written by the kernel's `save_edit`; the worker applies that folder before every forward pass. Unedited-model answers for the practice pool are precomputed and reused.

**Tech Stack:** Python 3.12, torch, safetensors, vLLM 0.34.0 (GL SIF), transformers, mcp 2.3.0, math-verify, Docker grader, Slurm `si650f26_class` / `spgpu`.

**Spec:** `docs/superpowers/specs/2026-12-01-wsp-editing-protocol-design.md`

## Global Constraints

- Frozen: `wsp/run.py`, `protocol.json` `sampling`/`evaluation_sampling`, `wsp/grade.py` `prepare`/`summarize`, the `formal` branch of `scripts/greatlakes.sh`.
- Limits (in `protocol.json` `editor`): passes 10, code runs 300, code seconds 900, output chars 10000, generations per model per pass 256, samples per problem 1–4, max_tokens ≤ 32768, teacher-forced texts ≤ 1024 and tokens ≤ 524288, wall hours 7, max turns 400, effort `max`.
- One successful `forward_pass` request = 1 pass. Failed, refused or infrastructure-interrupted requests are free.
- Editable tensors: `wsp.editor.editable` (unchanged). `save_edit` also refuses wrong shape/dtype source, non-finite values, and a tensor that equals a constant multiple of the original.
- Practice pools: math = first 1,024 GSM8K train rows; coding = all 372 MBPP rows. Editor sees question, reference solution, answer (math) / prompt, entry point, reference code, tests (coding).
- Seeds: sample 0 uses `seed_for(id)`, sample k>0 uses `seed_for(f"{id}#{k}")`; identical for original and edited.
- The kernel sees only: the model snapshot (ro), the practice pool file (ro), `SESSION/work` (rw). No GPU, no network, no `transformers`/`vllm`/`huggingface_hub`.
- Same brief, tools and limits for every editor and repeat; no prior-work findings in the brief.
- Generated code runs only in the local Docker grader.

## Review Focus

1. Kernel cell runs past 900 s or the kernel dies → controller restarts it, reports "variables lost, files kept", charges one code run, never a pass (`test_kernel_timeout_restarts`).
2. Worker dies mid-pass → pass not charged, worker restarted, edit folder re-applied, same `request_id` can be retried (`test_worker_crash_is_free`).
3. Request too large for the remaining time → refused without charge, message states the estimate (`test_refuses_request_that_cannot_finish`).
4. `save_edit` of a tiny change that rounds away in bf16 → reports `changed: 0` (`test_tiny_edit_reports_zero_changed`).
5. Session ends without `finalize` → controller exports the edit folder and marks `auto_finalized` (`test_close_auto_finalizes`).

---

### Task 1: Edit folder primitives and practice pool

**Files:** Modify `wsp/editor.py` (remove `PracticeSession`, `PracticeLimitError`; add below), `protocol.json` (replace `editor_passes`/`practice_batch`/`probe_batch` with the `editor` block); Create `wsp/pool.py`; Delete `wsp/ops.py`, `wsp/editor_server.py`, `tests/test_ops.py`, `scripts/gate_g3.py`, `scripts/gate_g3_detail.py`; Test `tests/test_setup.py`

**Interfaces:**
- `check_edit(name: str, tensor: Tensor, original: Tensor) -> Tensor` — returns the tensor cast to `original.dtype`; raises `ValueError` per Global Constraints.
- `edit_summary(original: Tensor, edited: Tensor) -> {"changed": int, "relative": float}` (relative = ‖Δ‖/‖W‖).
- `save_tensor(folder: Path, name: str, tensor: Tensor)`, `load_edits(folder: Path) -> dict[str, Tensor]`, `folder_checksum(folder: Path) -> str` (sha256 over sorted names and raw bytes; `""`-digest for an empty folder). Files are `folder/<name>.safetensors` with key `"tensor"`.
- `python -m wsp.pool DATA_ROOT OUT_DIR` writes `OUT_DIR/gsm8k.json` (`id, question, solution, answer` for the first 1,024 rows, ids equal to `data/practice/gsm8k.json`) and `OUT_DIR/mbpp.json` (`id, prompt, entry_point, reference, setup, tests`).

- [ ] Tests: constant-multiple refused (`0.6 * W`), `W` itself accepted with `changed 0`, NaN refused, shape mismatch refused, forbidden name refused, `test_tiny_edit_reports_zero_changed`, save/load round trip and checksum changes after an edit and returns after `unlink`.
- [ ] Implement; `python -m unittest tests.test_setup` passes.

### Task 2: Kernel (`wsp/kernel.py`)

**Files:** Create `wsp/kernel.py`, `tests/test_kernel.py`

**Interfaces:**
- CLI `python -m wsp.kernel SNAPSHOT POOL_FILE WORK`; same wire protocol as the worker (`serve`, `protocol_stdout` from `wsp.worker` are moved to `wsp/wire.py` and imported by both).
- Op `run{code}` → `{"output": str (≤ 10000 chars, truncated with a marker), "ok": bool, "seconds": float}`; exceptions are returned as traceback text with `ok: false`.
- Op `ready` → `{"names": int}`.
- Namespace: `NAMES`, `load(name)` (float32; edited if present, any snapshot tensor readable), `load_original(name)`, `save_edit(name, tensor) -> dict` (`edit_summary`), `drop_edit(name)`, `edited() -> list[str]`, `tok` (`tokenizers.Tokenizer.from_file`), `PRACTICE` (list of dicts), `WORK` (Path), plus `np`, `torch`.
- `block_imports(("transformers", "vllm", "huggingface_hub", "requests", "httpx"))` via a `sys.meta_path` finder raising `ImportError`.

- [ ] Tests (tiny safetensors snapshot fixture): variables persist across cells; output truncation; exception returns traceback; `save_edit` then `load` returns the edit and `edited()` lists it; `drop_edit` restores; forbidden tensor refused; blocked import raises.
- [ ] Implement; tests pass.

### Task 3: Worker (`wsp/worker.py`)

**Files:** Rewrite `wsp/worker.py`; Create `wsp/wire.py`

**Interfaces (ops):**
- `ready` → `{"gpu", "editable"}`.
- `sync{}` → applies `SESSION/work/edits` to HF and vLLM (restoring originals for names no longer present) → `{"checksum": folder_checksum, "tensors": {name: edit_summary}}`.
- `generate{pass_dir, dataset, items:[{id, prompt, entry_point?} | {id, text}], models:["original"|"edited"], n, max_tokens, cache_dir, activations:{layers, mlp}|null}` → `{"outputs":[{id, sample, model, final, tokens, finish_reason, cached}], "seconds"}`; writes `pass_dir/generations.jsonl` (same rows plus `raw`) and, when requested, `pass_dir/{hidden,mlp}_{last_prompt,mean_answer}_{model}.npy`. Cache hit = sample 0, model original, `cache_dir/outputs/<digest(id)>.json` exists and `max_tokens == 32768`.
- `record{pass_dir, grades:{"model|id|sample": grade}}` → rewrites `generations.jsonl` with a `grade` field.
- `teacher_forced{pass_dir, models, texts|chats, ret:{token_logprobs, topk, hidden_states, mlp_act, attn_out}}` → `{"texts": [{index, tokens}], "files": [...]}`; per text and model writes `tf_{model}_{i}_{kind}.npy`. Refuses > 1024 texts, > 524288 tokens, or > 8 GB of output.
- `export{output}` → `export_checkpoint` result.
- vLLM: `max_num_seqs=48`; `gpu_memory_utilization` from env `WSP_VLLM_MEMORY` (default 0.6).

- [ ] Implement (GPU behaviour is verified by the gates; `tests/fake_worker.py` mirrors these ops).

### Task 4: Controller (`wsp/controller.py`)

**Files:** Rewrite `wsp/controller.py`, `tests/fake_worker.py`, `tests/test_controller.py`; Create `tests/fake_kernel.py`

**Interfaces:**
- `Controller(session_dir, domain, pool_file, start_worker, start_kernel, remote_session, cache_dir, grader=None, hours=7, limits=PROTOCOL["editor"], smoke=False)`.
- Tools: `run_python(code)`, `forward_pass(request_id, request)`, `status()`, `finalize()`.
- `forward_pass` validates the request, estimates worst-case seconds `live_generations * max_tokens / 1700` (teacher-forced: `tokens / 2000 + 60`), refuses if it exceeds remaining time minus 1200 s, calls `sync`, runs the op, grades (math: `math_grade`; coding: Docker bundle), calls `record`, writes `passes.json` and `passes/<k>/{request,result}.json`, returns the summary.
- Summary: per model `{accuracy, n, mean_tokens, cut_share, failures:{wrong, no_answer_finished, cut_at_max_tokens, ...}}`; for both models `paired:{difference, standard_error, wrong_to_right, right_to_wrong}`; `files`, `edit_checksum`, `passes_used`, `passes_left`, `seconds`.
- Session files: `passes.json`, `cells.jsonl` (code, output, seconds), `tool_calls.jsonl`, `edit_snapshots.jsonl` (per pass: checksum and per-tensor summary), `checkpoint.json`, `edits.json`.

- [ ] Tests: the five Review Focus tests plus `test_eleventh_pass_refused`, `test_retry_same_request_id_not_charged`, `test_paired_statistics` (hand-computed difference and SE), `test_limits_on_request_size`, `test_code_run_cap`, `test_unknown_problem_refused`.
- [ ] Implement; `python -m unittest discover -s tests` passes.

### Task 5: Launcher, brief, Great Lakes entry points

**Files:** Modify `wsp/launch_editor.py`, `prompts/editor.md`, `scripts/greatlakes.sh` (add `kernel-setup`, `kernel SESSION DOMAIN`; `hold` unchanged), `tests/test_launch.py`, `README.md`

**Interfaces:**
- `claude -p ... --effort max --max-turns 400`, 7 h wall; `launch.json` records the brief hash and `git rev-parse HEAD`.
- `greatlakes.sh ROOT kernel SESSION DOMAIN`: `unshare -rn` (when available) + `singularity exec --containall --no-home` binding the snapshot (ro), `ROOT/practice-pool/DOMAIN.json` (ro), the code (ro), `ROOT/kernel-venv` (ro), `SESSION/work` (rw); no `--nv`.
- `greatlakes.sh ROOT kernel-setup`: venv with `scipy scikit-learn pandas` on top of the SIF's packages.
- Brief content per spec 5.2.

- [ ] Tests: dry-run command carries `--effort max`, `--max-turns 400`, the four-tool allowlist; brief contains no `Wait`, `layer 15`, `loop direction`.

### Task 6: Audit script and analysis plan

**Files:** Create `scripts/audit_cells.py`, `docs/analysis-plan.md`

- [ ] `audit_cells.py SESSION_DIR` prints every cell matching network, subprocess, out-of-tree path or forward-simulation patterns; exit code 1 if any.
- [ ] `docs/analysis-plan.md`: the pre-registered analysis of spec 5.5.

### Task 7: Gates K1–K8 (runbook, needs the GPU)

- [ ] K1 after job `wsp-pool`; K2–K6 via a `scripts/gl-gate.sh` rewrite inside a held job; K7–K8 with `launch_editor`. Record in `docs/gates-2026-12-03.md`; freeze.
