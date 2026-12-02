# Weight-Space Programming on RunPod

Reproducible setup for Qwen3.5-0.8B on GSM8K and MBPP practice data, with MATH-500 and HumanEval+ held out. Dataset and model revisions and the generation protocol are in `protocol.json`.

## Great Lakes preparation and evaluation

Use the Statistics allocation (`stats_dept1`) with one A40 in `spgpu` for both new baseline and edited-checkpoint evaluation. Keep the original RTX 4090 results as a separate run. Use the same Great Lakes GPU type, vLLM version, batch size, prompts, and grader throughout the comparison.

Run from a checkout visible to the compute nodes. Set `WSP_ROOT` to an absolute project directory in your account's scratch space. Keep a durable copy of results and manifests in your project storage.

```bash
export WSP_ROOT=/scratch/ACCOUNT/USER/wsp
mkdir -p "$WSP_ROOT/logs"
sbatch -A stats_dept1 -p standard -t 01:00:00 -c 8 --mem=24G \
  --output="$WSP_ROOT/logs/setup-%j.log" \
  --wrap="module load mamba/py3.12 singularity && bash '$PWD/scripts/greatlakes.sh' '$WSP_ROOT' data && bash '$PWD/scripts/greatlakes.sh' '$WSP_ROOT' image && bash '$PWD/scripts/greatlakes.sh' '$WSP_ROOT' setup"
```

Setup uses the official vLLM 0.34.0 container pinned by digest. The container supplies a compatible system runtime for the `llguidance` wheel. Dataset preparation uses its own Python environment so EvalPlus dependencies stay out of the inference runtime. Setup retrieves the pinned Qwen snapshot, checks the prepared data, creates a separate practice tree for the editor, and writes the resolved inference package versions. Use a GPU job to check the CUDA runtime and long context. The smoke job selects one GSM8K and one MBPP practice problem, generates three samples per problem using the formal sampling protocol, verifies that rerunning each command reuses saved responses, and prepares the grades or grading bundles.

```bash
module load singularity
sbatch -A stats_dept1 -p spgpu --gres=gpu:1 -t 00:30:00 -c 4 --mem=24G \
  --output="$WSP_ROOT/logs/smoke-%j.log" \
  --wrap="bash '$PWD/scripts/greatlakes.sh' '$WSP_ROOT' smoke"
```

Copy the three `$WSP_ROOT/smoke/mbpp/grades/sample-*/bundle.json` files to the local Docker grading host and use `scripts/grade-code.sh` on each sample directory. The grade counts can be checked with `python -m wsp.grade summarize RUN_DIR GRADE_DIR` once the three `grades.json` files are copied back. Keep the same separation for HumanEval+. The model environment prepares candidate bundles and the separate Docker host executes candidates. See the grading fixtures below for checking correctness, failure, timeout, and missing output without generating benchmark responses.

Preparation ends with both smoke paths graded and zero formal generations. When ready to start formal evaluation, submit a separate A40 job invoking `scripts/greatlakes.sh "$WSP_ROOT" formal math500 RUN_DIR` or `formal humaneval RUN_DIR` through `--wrap` as above. Use a separate run directory for each dataset and checkpoint. To evaluate an edited model, add its path as the final `CHECKPOINT` argument. For a Slurm timeout, resubmit with the same parameters and output directory so the runner resumes at missing tasks. Keep the exact prompt, seed, three samples, token cap, and dataset revisions for the post-edit comparison.

The first editor pilot is a separate stage. Use only the staged practice tree and the proposal's 10-pass cap, and validate the live Claude connection before formal edits. The MCP probe currently reports layer norms at the input boundary. Diagnosing generation-time repetition at individual token positions would require richer activation probes and reversible edits. After edited evaluation, compare outcomes at the problem level, grouping the three samples together for paired bootstrap, and report token-limit rate, repetition, and MATH-500 difficulty alongside accuracy.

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

Formal evaluation sends each prompt to vLLM with `seed=0` and requests three samples together. The runner stores the three indexed responses in one file per task. To exercise the same sampling path on practice inputs, pass `--evaluation-sampling` to a practice command with a short token cap.

Run `python -m wsp.grade prepare RUN_DIR DATA_ROOT GRADE_DIR` for each benchmark. It produces three Math-Verify grade files for MATH-500 and three EvalPlus bundles for HumanEval+. Grade each code bundle on a separate Docker host:

```bash
for sample in 0 1 2; do
  ./scripts/grade-code.sh "GRADE_DIR/sample-$sample" > "GRADE_DIR/sample-$sample/grades.json"
done
python -m wsp.grade summarize RUN_DIR GRADE_DIR
```

The summary reports the score and token-limit rate across all responses and the score for each sample index. The full denominators are 1,500 for MATH-500 and 492 for HumanEval+. The edited model uses the same runner with a separate run directory and `--checkpoint`.

## Editing sessions (Great Lakes worker, Mac controller)

Design: `docs/superpowers/specs/2026-12-01-wsp-editing-prep-design.md`. The editor is a headless Claude Code session whose only tools come from `wsp.controller`, an MCP server on the Mac. The controller keeps the 10-pass journal, the edit log, every generation and the tool-call log under `runs/editing/<editor>-<domain>-r<N>/`, grades math with Math-Verify and MBPP in the local Docker grader, and drives `wsp.worker` on a held Great Lakes A40 over the SSH control socket. The worker keeps the master weights in an HF model (also used for probes) and pushes every edit into a vLLM engine, so practice generation uses the evaluation sampling settings. If the worker dies, the pass is refunded and the controller restarts it and replays the edits.

```bash
ssh -M -S ~/.ssh/cm-greatlakes -o ControlPersist=24h greatlakes.arc-ts.umich.edu   # Duo once
scripts/gl-sync.sh
ssh -S ~/.ssh/cm-greatlakes greatlakes.arc-ts.umich.edu \
  'sbatch -A si650f26_class -p spgpu --gres=gpu:1 -c 8 --mem=64G -t 08:00:00 -J wsp-edit \
   --wrap "bash ~/wsp-greatlakes/scripts/greatlakes.sh /scratch/stats_dept_root/stats_dept1/minhyeok/wsp hold"'
python -m wsp.launch_editor opus math 1 --job JOBID
```

`--smoke-max-tokens N` runs a capped session that cannot export. The final checkpoint is written on Great Lakes under `editing/<session>/checkpoint`; evaluate it with the unchanged `formal` action. `scripts/gl-gate.sh JOBID` reruns the worker equivalence, export and timing gates.

## Editor integration (earlier single-host server)

`wsp.editor.PracticeSession` records practice-only calls with a 10-pass cap, validates practice IDs and batch limits, and makes retried request IDs idempotent. `inspect_delta` audits tensor changes against an original checkpoint. Use these as trusted controller code. A live Claude adapter must expose narrow practice tools and keep evaluation files, scores, and shell access outside the editor context.

A practice-only MCP service is available as `python -m wsp.editor_server DOMAIN ORIGINAL PRACTICE_ROOT SESSION [--grader GRADER_CLIENT]`. The GPU setup installs the pinned MCP SDK. Register the service as the Claude Code session's sole tool server and disable general-purpose editor tools. Point `PRACTICE_ROOT` at a separately staged tree containing only the `practice/` directory. The grader client takes a bundle directory argument and writes the isolated grader's JSON response to stdout. Keep the model and grader credentials in the trusted service. Practice generation uses Transformers so in-memory weight changes take effect immediately. Formal evaluation always uses vLLM.

### Isolated grading from RunPod

The GPU Pod can submit a coding bundle using `scripts/queue-code-grade.sh /path/to/bundle-directory`. Run `scripts/runpod-grading-bridge.sh root@POD_HOST POD_SSH_PORT [NUMBER_OF_BUNDLES]` on one separate Docker host. It retrieves the bundle over authenticated SSH, executes the offline grader, and sends back JSON grades. The GPU Pod never executes generated Python. Pass the absolute path to `queue-code-grade.sh` as the editor server's `--grader` argument for coding practice.
