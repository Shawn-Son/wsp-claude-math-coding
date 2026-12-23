# Running each stage

The study ran on two machines: a GPU cluster (one A40 in a Slurm GPU
partition, Singularity, no Docker) for the model, and a Mac for the editor process, the controller and
the Docker grader. The Mac-side code reads the project directory on the cluster from `WSP_ROOT` (`wsp/launch_editor.py`,
`wsp/controller.py`, `scripts/eval-collect.sh`, `scripts/launch-chain.sh` and the gate scripts), the cluster
login host from `WSP_CLUSTER_HOST`, and the Slurm account and GPU partition of `launch-chain.sh` from
`WSP_ACCOUNT` and `WSP_PARTITION`. The SSH control socket (`~/.ssh/cm-cluster`) and the cluster checkout
(`~/wsp-cluster`) are fixed names in the scripts.
Dataset and model revisions and the generation settings are in `protocol.json`.

## 1. Cluster set-up

Run from a checkout visible to the compute nodes, with `WSP_ROOT` an absolute project directory on scratch.

```bash
export WSP_ROOT=/scratch/ACCOUNT/USER/wsp
mkdir -p "$WSP_ROOT/logs"
sbatch -A ACCOUNT -p standard -t 01:00:00 -c 8 --mem=24G \
  --output="$WSP_ROOT/logs/setup-%j.log" \
  --wrap="module load mamba/py3.12 singularity && bash '$PWD/scripts/cluster.sh' '$WSP_ROOT' data && bash '$PWD/scripts/cluster.sh' '$WSP_ROOT' image && bash '$PWD/scripts/cluster.sh' '$WSP_ROOT' setup"
```

Set-up uses the official vLLM 0.34.0 container pinned by digest. Dataset preparation has its own Python
environment so that EvalPlus dependencies stay out of the inference runtime. It downloads the pinned Qwen
snapshot, checks the prepared data, creates a separate practice tree for the editor, and writes the resolved
package versions. A GPU smoke job then checks the CUDA runtime and the long context on one GSM8K and one
MBPP practice problem:

```bash
sbatch -A ACCOUNT -p PARTITION --gres=gpu:1 -t 00:30:00 -c 4 --mem=24G \
  --output="$WSP_ROOT/logs/smoke-%j.log" \
  --wrap="module load singularity && bash '$PWD/scripts/cluster.sh' '$WSP_ROOT' smoke"
```

## 2. Formal evaluation (baseline or edited checkpoint)

```bash
bash scripts/cluster.sh "$WSP_ROOT" formal math500   RUN_DIR [CHECKPOINT]
bash scripts/cluster.sh "$WSP_ROOT" formal humaneval RUN_DIR [CHECKPOINT]
```

Submit it through `sbatch --wrap` on one A40 as above. Each prompt is sent to vLLM with three samples; the
runner stores the three indexed responses in one file per task and resumes at missing tasks when
resubmitted with the same arguments. `WSP_SEED=N` (or `--seed N` on `python -m wsp.run`) changes the seed;
without it the seed is the protocol's 0. Use one run directory per dataset and checkpoint.

`scripts/eval-queue.sh ROOT LIST` runs a fixed list of evaluations one after another inside the cluster:
each job queues its own successor, so nothing depends on the Mac staying awake. `scripts/eval-collect.sh`
fetches finished runs to the Mac, grades the HumanEval+ ones and copies the grades back.

### Grading

MATH-500 is graded by the job itself with Math-Verify. Generated code is never executed on the GPU machine.
For HumanEval+ the job writes one EvalPlus bundle per sample, and the bundles are graded on a Docker host:

```bash
docker build -f Dockerfile.grader -t wsp-grader .
for sample in 0 1 2; do
  scripts/grade-code.sh "GRADE_DIR/sample-$sample" > "GRADE_DIR/sample-$sample/grades.json"
done
python -m wsp.grade summarize RUN_DIR GRADE_DIR
```

The run-1 baseline's HumanEval+ bundles were graded this way from the Mac with
`GL_SSH="ssh -S ~/.ssh/cm-cluster CLUSTER_HOST" scripts/cluster-grade-code.sh GRADE_DIR`, which fetches
each bundle, grades it locally and writes the grades back. Every later evaluation was graded by
`scripts/eval-collect.sh`.

The container runs non-root without networking, host credentials, checkpoint mounts or write access to its
input. The pinned EvalPlus 0.3.1 image patches the `find_zero` special oracle to record a successful
residual check before continuing; the acceptance tolerance and inputs are unchanged. The grader can be
checked without any model generation:

```bash
PYTHONPATH=. python tests/grader_fixture.py runs/fixture
scripts/grade-code.sh runs/fixture/mbpp
scripts/grade-code.sh runs/fixture/humaneval
```

The summary reports the score and token-limit rate over all responses and the score per sample index. The
denominators are 1,500 for MATH-500 and 492 for HumanEval+.

## 3. Editing sessions

Method: [`method.md`](method.md). The editor is a
headless Claude Code session (`--effort max`) whose only tools come from `wsp.controller`, an MCP server on
the Mac: `run_python`, `forward_pass`, `status` and `finalize`. Limits are in `protocol.json` under
`editor`.

Inside one held A40 job the controller drives two processes over an SSH control socket. `wsp.kernel` runs in
a container that sees only the model files, the practice pool and the session's `work/` folder, with no GPU
and no network. `wsp.worker` holds a vLLM engine (practice generation with the evaluation sampling
settings) and an HF model (teacher forcing) and makes both match `work/edits/` before every pass. Answers
of the unedited model to the practice pools are computed once (`cluster.sh ROOT pool`) and reused as the
"original" side of paired comparisons. The controller keeps the pass journal, every code cell, the tool-call
log and the grades under `runs/editing/<editor>-<domain>-r<N>/`. A worker or kernel failure never costs a
pass.

```bash
ssh -M -S ~/.ssh/cm-cluster -o ControlPersist=24h CLUSTER_HOST      # one interactive login
export WSP_ROOT=ROOT                                                    # the cluster project directory
python -m wsp.pool data runs/practice-pool                              # practice pools (once)
rsync -a -e "ssh -S ~/.ssh/cm-cluster" runs/practice-pool/ CLUSTER_HOST:ROOT/practice-pool/
scripts/cluster-sync.sh                                                      # code to the cluster checkout
ssh -S ~/.ssh/cm-cluster CLUSTER_HOST \
  'sbatch -A ACCOUNT -p PARTITION --gres=gpu:1 -c 8 --mem=64G -t 08:00:00 -J wsp-edit \
   --wrap "bash ~/wsp-cluster/scripts/cluster.sh ROOT hold"'
python -m wsp.launch_editor opus math 1 --job JOBID
python scripts/audit_cells.py runs/editing/opus-math-r1
python scripts/watch_editor.py                                          # read-only live view
```

`cluster.sh ROOT kernel-setup` installs the kernel's analysis libraries once. `scripts/gate_kernel.py
JOBID` checks the kernel's isolation and `scripts/gate_worker.py JOBID --full` the edit path, both
forward-pass types and throughput. `--smoke-max-tokens N` runs a capped session that cannot export. The
final checkpoint is written on the cluster under `editing/<session>/checkpoint` and evaluated with the
unchanged `formal` action. Do not run `cluster-sync.sh` while a session is running.

### Continued sessions (round 2)

A continued session starts from an edited checkpoint and uses its own practice data and cluster checkout:

```bash
python tools/round2_data.py                       # data-r2/practice/, runs/practice-pool-r2/, docs/round2-pool.json
rsync -a -e "ssh -S ~/.ssh/cm-cluster" data-r2/ CLUSTER_HOST:ROOT/data-r2/
rsync -a -e "ssh -S ~/.ssh/cm-cluster" runs/practice-pool-r2/ CLUSTER_HOST:ROOT/practice-pool-r2/
# inside a held job: the starting model's answers to the new practice problems ("original" side)
bash ~/wsp-cluster/scripts/cluster.sh ROOT pool-base ROOT/editing/fable-math-r1/checkpoint \
  ROOT/data-r2 ROOT/pool-r2/fable-math-r1/gsm8k gsm8k
scripts/cluster-sync-r2.sh                             # round-2 checkout: round-1 checkout + 7 harness files
python scripts/gate_kernel.py JOBID fable-math-r1 # kernel gate of a continued session
python scripts/gate_worker.py JOBID --continue-from fable-math-r1 --full
WSP_ACCOUNT=ACCOUNT WSP_PARTITION=PARTITION scripts/launch-chain.sh fable math 1 --continue-from fable-math-r1
```

`scripts/launch-chain.sh` holds a job, waits until it runs, starts the session in it and cancels the job at
the end; `scripts/launch-round2.sh` ran the two round-2 sessions of 2026-12-06 one after the other. The
starting checkpoint's SHA-256 is read from `runs/checkpoints/checkpoint-sha256.txt` and checked by every
process. The finished checkpoint is evaluated with the unchanged `formal` action, as in round 1. Never run
`cluster-sync-r2.sh` while a session is running.

## 4. Analysis

See [`analysis/README.md`](../analysis/README.md). In short:

```bash
.venv/bin/python -m analysis.run_all              # all deterministic steps
.venv/bin/python -m analysis.run_all --heavy      # + checkpoint hashing and teacher forcing (C3)
.venv/bin/python -m analysis.rounds               # round 2: T20-T27, F11
.venv/bin/python -m analysis.gains                # the cut answers and the split of the gains (results/gains/)
.venv/bin/python -m analysis.gains --tables       # the same tables from the stored per-answer files; works from a clone
.venv/bin/python -m pytest tests/
```

Except for `analysis.gains --tables` and `analysis.readme_figs`, the pipeline reads the evaluation folders and session
records under `runs/`, which are not distributed with this repository.
