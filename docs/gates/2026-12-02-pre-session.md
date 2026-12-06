# Pre-session gate results (2026-12-02)

> English translation of the Korean original (kept in the git history of this file).

Design: `docs/design/2026-12-01-editing-protocol.md`. All GPU work ran on Great Lakes `si650f26_class`, one
A40. The raw gate outputs are in `runs/gates/1202-015237/` (Mac) and `ROOT/gates/` (Great Lakes); neither is
distributed with the repository.

## Results

| Gate | What was checked | Result |
|---|---|---|
| K1 | Cache of the original model's answers for the practice pools (job 62595) | All 1,024 GSM8K and 372 MBPP answers present. GSM8K accuracy 10.64% (109/1024), 89.4% at the token limit (915/1024) |
| K2 | Kernel isolation (12/1) | Network blocked; evaluation data and scratch not visible; no GPU; edits to forbidden tensors and constant multiples refused |
| K3 | An edit reaches both copies of the model | The kernel's edit files and the worker's weights have equal hashes. After the edit 16/16 answers change and the 16/16 original-side answers stay the same. After `drop_edit` 16/16 equal the first ones. The checkpoint is saved |
| K4 | Both kinds of forward pass | Before any edit, the original's and the edited model's answers are identical, 16/16. Activation files have the right shapes (hidden 16×3×1024, MLP 16×2×3584). Teacher forcing: logprob, top-5, hidden, MLP and attention files are in order; the largest logprob difference between edited and original is 0.106 |
| K5 | Throughput and cache | 48 problems at full length: the 48 original answers come from the cache; the 48 edited ones take 737 seconds, 1,900 tokens/s (faster than the 1,700 assumed in the budget). Model loading on the first pass takes about 160 seconds |
| K6 | Limits and charging | A 257-item request, an evaluation problem id and a 1,025-text request are all refused without charge. `status` reports the pass and code-run counts correctly |
| K7 | Editor start-up | Sonnet 5.5, Opus 5.5 and Fable 5.2 all start at `--effort max` with only the four `mcp__wsp__*` tools, and the MCP connection is up |
| K8 | Pilot session (Sonnet, math, 2-hour limit) | Ended normally at 81 minutes. 10/10 passes, 97/300 code runs, 112 tool calls, 2 refusals (predicted to run out of time; not charged), 0 restarts, checkpoint saved. See below |

## Fixed during the gates

- `wsp/kernel.py`: added the `edited` request that `status` uses.
- `wsp/launch_editor.py`: the editor's Claude Code is pinned to the single 2.1.330 copy in
  `runs/claude-cli`, and the version is written to `launch.json`. The installed 2.1.280 rejected Fable 5.2.
- `scripts/greatlakes.sh`: added `check RUN_DIR CHECKPOINT` (runs a saved checkpoint through the evaluation
  runner on 48 practice problems, as a check). `formal` is unchanged.
- `scripts/gate_worker.py`: fixed a missing `import json` in the full-length session cell.
- Exit code 2 of pool job 62595 came from the running script file being changed by a sync after every step
  had finished. It does not affect the results. `gl-sync.sh` is not run during a session.

## Pilot session (not used in the analysis)

- Edit: two neurons (2088, 1488) in `gate_proj`, `up_proj` and `down_proj` of the layer-23 MLP. Neuron 2088
  raises the `</think>` logit at line breaks (about +4 normally, about +10 in a state suspected of
  repetition); neuron 1488 lowers the "Wait" family of tokens by about 2.5.
- Practice results reported by the editor: original 12.1% (256 problems, 32,768 tokens) → edited 60.6% (the
  160 problems it tuned on, 8,192 tokens) and 56.3% (160 new problems, 16,384 tokens).
- Usage: 283,000 output tokens (193,000 of them thinking), 21.1 million cache-read tokens, 6.44 dollars at
  list price.
- Checkpoint recheck: the saved checkpoint, loaded by the evaluation runner (`greatlakes.sh check`) and run
  on practice problems 0–47 at the 32,768-token limit, scored 29/48 (60.4%) with 14/48 at the token limit.
  On the same 48 problems the original scored 7/48 (14.6%) with 41/48 at the limit. This agrees with what
  the worker produced during the session (27/48 on the same 48 problems at 8,192 tokens).

## Freeze

From the commit that contains this document on, the harness (`wsp/`, `scripts/`, `protocol.json`) and the
editor brief (`prompts/editor.md`) are not changed. The `launch.json` of every scored session records the
commit and the hash of the brief.
