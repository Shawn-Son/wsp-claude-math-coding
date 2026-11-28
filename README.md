# Weight-Space Programming on RunPod

Reproducible setup for Qwen3.5-0.8B on GSM8K and MBPP practice data, with MATH-500 and HumanEval+ held out. Dataset and model revisions and the generation protocol are in `protocol.json`.

## Set up the GPU Pod

Create a Secure Cloud Pod with a project Network Volume at `/workspace`. Clone the private repository to that volume using your GitHub credentials. Run from the checkout:

```bash
./scripts/setup-runpod.sh
source /workspace/wsp-venv/bin/activate
export HF_HOME=/workspace/wsp-cache
python -m wsp.run gsm8k /workspace/wsp-data /workspace/wsp-runs/smoke-math --limit 2 --max-tokens 1024
python -m wsp.run mbpp /workspace/wsp-data /workspace/wsp-runs/smoke-code --limit 2 --max-tokens 1024
python -m wsp.grade prepare /workspace/wsp-runs/smoke-math /workspace/wsp-data /workspace/wsp-runs/smoke-math
python -m wsp.grade prepare /workspace/wsp-runs/smoke-code /workspace/wsp-data /workspace/wsp-runs/smoke-code
```

Rerun either generation command with the same arguments to resume. Run sequentially within one output directory. Repeat one practice smoke run without the short token override to verify the formal context length and memory. Repository, model, and data caches are separate.

The prepared Pod also supports recovering the tested environment after restart. When an archived environment is present on the Network Volume, run `source "$(./scripts/restore-runpod-runtime.sh)/bin/activate"` from the project checkout. It prefers a completed Network Volume installation and otherwise restores the archive on the Pod's local disk. Use the same RunPod template for the archived environment.

## Code grading

On a Docker-capable grading host, build the isolated grader with `docker build -f Dockerfile.grader -t wsp-grader .`. Transfer only the prepared `bundle.json` to the grading environment. From an isolated staging directory use `scripts/grade-code.sh /path/to/bundle-directory > grades.json`. The Docker invocation runs non-root without networking, host credentials, checkpoint mounts, or write access to input. A RunPod grader requires a dedicated Docker-capable environment or equivalent isolation; never execute candidates on the model Pod. A local Docker host can grade the same bundle.

To verify grading independently of GPU generation:

```bash
PYTHONPATH=. python tests/grader_fixture.py runs/fixture
scripts/grade-code.sh runs/fixture/mbpp
scripts/grade-code.sh runs/fixture/humaneval
```

The HumanEval+ fixture uses canonical implementations plus one deliberate failure and one missing candidate. No benchmark model generation is required. The pinned EvalPlus 0.3.1 image patches the `find_zero` special oracle to record a successful residual check before continuing. It preserves the acceptance tolerance and inputs. Ground-truth timing is measured inside the grading container.

## Formal baseline commands

These commands begin official generation and are excluded from setup and smoke tests:

```bash
python -m wsp.run math500 /workspace/wsp-data /workspace/wsp-runs/baseline-math --formal
python -m wsp.run humaneval /workspace/wsp-data /workspace/wsp-runs/baseline-code --formal
```

Use `wsp.grade prepare` as for practice. Transfer and grade the HumanEval+ bundle in the isolated environment. The edited model uses the same runner with a separate run directory and `--checkpoint`. Report the number of correct tasks out of the full task count. Model output, completion, stop reason, and grading outcomes are retained at task level.

## Editor integration

`wsp.editor.PracticeSession` records practice-only calls with a 10-pass cap, validates practice IDs and batch limits, and makes retried request IDs idempotent. `inspect_delta` audits tensor changes against an original checkpoint. Use these as trusted controller code. A live Claude adapter must expose narrow practice tools and keep evaluation files, scores, and shell access outside the editor context.

A practice-only MCP service is available as `python -m wsp.editor_server DOMAIN ORIGINAL PRACTICE_ROOT SESSION [--grader GRADER_CLIENT]`. The GPU setup installs the pinned MCP SDK. Register the service as the Claude Code session's sole tool server and disable general-purpose editor tools. Point `PRACTICE_ROOT` at a separately staged tree containing only the `practice/` directory. The grader client takes a bundle directory argument and writes the isolated grader's JSON response to stdout. Keep the model and grader credentials in the trusted service. Practice generation uses Transformers so in-memory weight changes take effect immediately. Formal evaluation always uses vLLM.

### Isolated grading from RunPod

The GPU Pod can submit a coding bundle using `scripts/queue-code-grade.sh /path/to/bundle-directory`. Run `scripts/runpod-grading-bridge.sh root@POD_HOST POD_SSH_PORT [NUMBER_OF_BUNDLES]` on one separate Docker host. It retrieves the bundle over authenticated SSH, executes the offline grader, and sends back JSON grades. The GPU Pod never executes generated Python. Pass the absolute path to `queue-code-grade.sh` as the editor server's `--grader` argument for coding practice.
