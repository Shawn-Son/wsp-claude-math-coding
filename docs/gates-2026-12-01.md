# Pre-editing gate results (2026-12-01)

Great Lakes `si650f26_class`, `spgpu` A40 (job 44429), vLLM 0.34.0 SIF, transformers 5.22.2.

| Gate | Result | Evidence |
|---|---|---|
| G1 access | Pass | `si650f26_class` gres/gpu=1, 8 h, 2 jobs; `srun --jobid --overlap` from the login node reaches the A40 (46 GB) |
| G2 baseline | Pass | MATH-500 114/1500 (40/44/30), token-limit 1387/1500; HumanEval+ 129/492 (38/46/45); manifests A40, batch 16, runner hash `06e6fec01d14` = current `wsp/run.py`. Raw outputs copied to `runs/baseline-a40/` (247 MB) |
| G3 worker equivalence | Pass | HF vs vLLM, unedited, 8 prompts: top-1 token identical 8/8, top-1 logprob diff ≤ 0.022; remaining top-20 gaps are bf16 logit steps (0.125/0.25). Edit moves vLLM logprobs (max 3.08), so the sync works. Revert → generations identical to unedited; replay → identical checksum and generations |
| G4 export | Pass | Zero-edit export: no changes. After an edit, all 401 vLLM parameters in the worker hash-equal a fresh vLLM loaded from the exported checkpoint, and top-20 next-token logprobs match exactly (diff 0.0) with the same engine settings. Sampled text from `run.py --checkpoint` (max_num_seqs 2) diverged from the worker (16) after ~10 tokens on 1 of 2 prompts; that is engine-configuration noise on a deliberately broken model, not a weight difference |
| G5 isolation | Pass | Editor init lists only the 13 `mcp__wsp__*` tools; no hooks, CLAUDE.md or memory content. With `--system-prompt` the default software-engineering prompt and memory section are gone; the SDK preamble, environment block and the account email remain (identical for every editor) |
| G6 live smoke | Pass | Sonnet 5.5, 1,024-token cap: list_practice, list_weights (20 kB), one 8-item generate pass (11 kB response), finalize refused for smoke; journal, outputs, tool log, transcript saved. The editor stopped after one pass because every capped answer hit the limit |
| G7 practice loop signal | Pass | GSM8K practice at the full protocol: token-limit rate 0.92–0.94 (bench runs of 4/16/32 problems × 3 samples); no need to add MATH train |
| G8 timing | Pass | Worker load 127 s; 16-item full-length generate pass 313 s (13/16 hit the limit, 437k tokens ≈ 1,400 tok/s); 16k-token probe 2 s; peak torch GPU memory 11.6 GB. Ten passes fit well inside a 6 h session |

Unit tests: 34 pass locally (controller with a fake worker, ops, launcher, setup).
