"""Start one isolated headless editing session.

python -m wsp.launch_editor {sonnet|opus|fable} {math|coding} REPEAT --job JOBID [--smoke-max-tokens N] [--dry-run]
A continued session (round 2) starts from the checkpoint of an earlier session and gets new practice problems:
python -m wsp.launch_editor fable math 1 --job JOBID --continue-from fable-math-r1
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .io import PROTOCOL

REPO = Path(__file__).resolve().parents[1]
MODELS = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "fable": "claude-fable-5-2"}
DOMAINS = {
    "math": {"skill": "solving math problems", "domain": "math",
             "practice": "the first 1,024 GSM8K training problems",
             "suffix_rule": 'the problem, a newline, then "Reason step by step and put the final answer in '
                            '\\boxed{}."',
             "scoring": "An answer counts only if the reasoning finishes within the token limit and the text "
                        "after </think> gives a mathematically correct final answer in \\boxed{}."},
    "coding": {"skill": "writing correct Python functions", "domain": "Python coding",
               "practice": "372 MBPP training problems",
               "suffix_rule": 'the problem, a newline, then "Implement the Python function NAME. Put the complete '
                              'implementation in a Python code block."',
               "scoring": "An answer counts only if the reasoning finishes within the token limit and the last "
                          "Python code block after </think> defines the requested function and passes all hidden "
                          "tests."},
}
LIMITS = PROTOCOL["editor"]
START = "Begin the editing session."
MAX_TURNS = LIMITS["max_turns"]
HOURS = LIMITS["hours"]
# Project directory on the cluster (the ROOT of scripts/cluster.sh); set WSP_ROOT before launching.
GL_ROOT = os.environ.get("WSP_ROOT", "")
POOLS = {"math": "gsm8k", "coding": "mbpp"}
# One pinned Claude Code build for every editor: the copy under runs/claude-cli when present
# (Fable 5.2 needs 2.1.290 or newer), else WSP_CLAUDE, else the one on PATH.
PINNED = REPO / "runs/claude-cli/claude.app/Contents/MacOS/claude"
CLAUDE = os.environ.get("WSP_CLAUDE") or (str(PINNED) if PINNED.exists() else "claude")


# Continued sessions (round 2): new practice problems and one added block in the brief.
PRACTICE_ROUND2 = {"math": "1,024 GSM8K training problems (numbers 1,025 to 2,048 of the training set)",
                   "coding": "372 MBPP problems from the test split of MBPP"}
CONTINUATION = """
Continuation
- This is a second editing session on this model. An earlier session of yours started from the unedited Qwen3.5-0.8B and ended with the edit described in WORK/round1_report.md. The model you start from already contains that edit.
- "original" (in forward_pass, load_original and the stored answers) means this starting model. load_unedited(name) returns the tensor of the unedited Qwen3.5-0.8B.
- ROUND1 (a path in the kernel) is the earlier session's work folder, read-only: its notes, saved tensors and pass results.
- You may keep, change or undo any part of the earlier edit. What is scored is the starting model with the tensors you save in this session.
- The practice problems are new. The earlier session's problems are not in PRACTICE.
"""
SSH = ["ssh", "-S", str(Path.home() / ".ssh/cm-cluster"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
       os.environ.get("WSP_CLUSTER_HOST", "CLUSTER_HOST")]


def label(editor, domain, repeat, smoke, parent=None):
    if parent is None:
        return f"{editor}-{domain}-r{repeat}" + ("-smoke" if smoke else "")
    owner, parent_domain = parent.split("-")[:2]
    if parent_domain != domain:
        raise ValueError(f"{parent} is not a {domain} session")
    return f"{parent}-round2" + ("" if owner == editor else f"-by-{editor}") + ("-smoke" if smoke else "")


def base_sha256(parent):
    """sha256 of the parent session's checkpoint, from the list made when the checkpoints were backed up."""
    for line in (REPO / "runs/checkpoints/checkpoint-sha256.txt").read_text().splitlines():
        digest, _, path = line.partition("  ")
        if path.startswith(f"{parent}/checkpoint/"):
            return digest
    raise ValueError(f"No recorded checkpoint hash for {parent}")


def final_report(parent):
    """The report the parent session ended with (the last result event of its transcript)."""
    report = None
    with (REPO / "runs/editing" / parent / "transcript.jsonl").open() as file:
        for line in file:
            event = json.loads(line)
            if event.get("type") == "result" and event.get("subtype") == "success":
                report = event["result"]
    if not report:
        raise ValueError(f"{parent} has no final report")
    return report


def prompt(domain, max_turns=MAX_TURNS, hours=HOURS, continued=False, blind=False):
    template = (REPO / "prompts/editor.md").read_text()
    speed = LIMITS["tokens_per_second"]
    fields = dict(DOMAINS[domain], continuation="", start_model="the unedited model")
    if continued:
        fields["practice"] = PRACTICE_ROUND2[domain]
        if not blind:
            fields |= {"continuation": CONTINUATION, "start_model": "the starting model"}
    return template.format(**fields, max_turns=max_turns, hours=f"{hours:g}", passes=LIMITS["passes"],
                           code_runs=LIMITS["code_runs"], code_seconds=LIMITS["code_seconds"],
                           generations=LIMITS["generations"], speed=f"{speed:,}",
                           full_minutes=round(LIMITS["generations"] * PROTOCOL["sampling"]["max_tokens"] / speed / 60))


def build(editor, domain, repeat, job, smoke=None, max_turns=MAX_TURNS, hours=HOURS, gl_root=GL_ROOT,
          parent=None, blind=False):
    """Return (session_dir, mcp_config, claude_command, env)."""
    name = label(editor, domain, repeat, smoke, parent)
    session = REPO / "runs/editing" / name
    pool = "runs/practice-pool-r2" if parent else "runs/practice-pool"
    controller = [str(REPO / ".venv/bin/python"), "-m", "wsp.controller", domain, str(session),
                  "--pool", str(REPO / pool / f"{POOLS[domain]}.json"), "--job", str(job),
                  "--remote-session", f"{gl_root}/editing/{name}", "--root", gl_root, "--hours", f"{hours:g}"]
    if parent:
        controller += ["--code", "~/wsp-cluster-r2", "--base", f"{gl_root}/editing/{parent}/checkpoint",
                       "--base-sha256", base_sha256(parent),
                       "--remote-pool", f"{gl_root}/practice-pool-r2/{POOLS[domain]}.json",
                       "--cache-dir", f"{gl_root}/pool-r2/{parent}/{POOLS[domain]}"]
        if not blind:
            controller += ["--round1", f"{gl_root}/editing/{parent}/work"]
    if smoke:
        controller += ["--smoke-max-tokens", str(smoke)]
    config = {"mcpServers": {"wsp": {"command": controller[0], "args": controller[1:],
                                     "env": {"PYTHONPATH": str(REPO)}}}}
    # The editor brief replaces Claude Code's default (software-engineering) system prompt.
    command = [CLAUDE, "-p", START, "--system-prompt", prompt(domain, max_turns, hours, bool(parent), blind),
               "--model", MODELS[editor],
               "--strict-mcp-config", "--mcp-config", "<config>", "--tools", "",
               "--allowedTools", "mcp__wsp__*", "--setting-sources", "", "--effort", LIMITS["effort"],
               "--output-format", "stream-json", "--verbose", "--max-turns", str(max_turns)]
    env = {"MCP_TOOL_TIMEOUT": str(3600 * 1000), "MCP_TIMEOUT": str(120 * 1000)}
    return session, config, command, env


def prepare_remote(name, parent, domain, blind, gl_root=GL_ROOT):
    """Checks on the cluster before a continued session, then the earlier report into the new work folder."""
    remote, cache = f"{gl_root}/editing/{name}", f"{gl_root}/pool-r2/{parent}/{POOLS[domain]}"

    def run(command, **kwargs):
        return subprocess.run([*SSH, command], capture_output=True, text=True, timeout=120, **kwargs)

    if run(f"test ! -e {remote}").returncode != 0:
        sys.exit(f"{remote} already exists on the cluster (or it cannot be reached); move it aside first")
    manifest = json.loads(run(f"cat {cache}/manifest.json", check=True).stdout)
    pool = json.loads((REPO / "runs/practice-pool-r2" / f"{POOLS[domain]}.json").read_text())
    stored = int(run(f"ls {cache}/outputs | wc -l", check=True).stdout)
    if (manifest["checkpoint"] != f"{gl_root}/editing/{parent}/checkpoint"
            or manifest["data_hash"] != PROTOCOL["round2"]["checksums"][POOLS[domain]]
            or manifest["task_ids"] != [row["id"] for row in pool] or stored != len(pool)):
        sys.exit(f"{cache} does not hold the starting model's answers to the round-2 practice pool")
    if not blind:
        subprocess.run([*SSH, f"mkdir -p {remote}/work && cat > {remote}/work/round1_report.md"],
                       input=final_report(parent), text=True, check=True, timeout=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("editor", choices=sorted(MODELS))
    parser.add_argument("domain", choices=sorted(DOMAINS))
    parser.add_argument("repeat", type=int)
    parser.add_argument("--job", required=True)
    parser.add_argument("--smoke-max-tokens", type=int)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--hours", type=float, default=HOURS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-from", metavar="SESSION", help="Start from this earlier session's checkpoint")
    parser.add_argument("--blind", action="store_true", help="Continued session without the earlier report and folder")
    args = parser.parse_args()
    if not GL_ROOT:
        parser.error("set WSP_ROOT to the project directory on the cluster")
    parent = args.continue_from
    if args.blind and not parent:
        parser.error("--blind belongs to --continue-from")
    session, config, command, env = build(args.editor, args.domain, args.repeat, args.job, args.smoke_max_tokens,
                                          args.max_turns, args.hours, parent=parent, blind=args.blind)
    if args.dry_run:
        print(json.dumps({"session": str(session), "config": config, "command": command, "env": env}, indent=1))
        return
    if session.exists():
        sys.exit(f"{session} already exists; use a new REPEAT number")
    if parent:
        prepare_remote(session.name, parent, args.domain, args.blind)
    session.parent.mkdir(parents=True, exist_ok=True)
    # Run from an empty directory outside the repository so no project files or instructions are visible.
    workdir = Path(tempfile.mkdtemp(prefix="wsp-editor-"))
    config_path = workdir.parent / f"{workdir.name}-mcp.json"
    config_path.write_text(json.dumps(config))
    command[command.index("<config>")] = str(config_path)
    brief = command[command.index("--system-prompt") + 1]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "wsp", "prompts", "scripts",
                                 "protocol.json"], capture_output=True, text=True).stdout.strip())
    version = subprocess.run([CLAUDE, "--version"], capture_output=True, text=True).stdout.strip()
    record = {"editor": args.editor, "claude_code": version, "effort": LIMITS["effort"], "commit": commit, "uncommitted_changes": dirty,
              "brief_sha256": hashlib.sha256(brief.encode()).hexdigest(), "model": command[command.index("--model") + 1], "domain": args.domain,
              "repeat": args.repeat, "job": args.job, "round": 2 if parent else 1, "parent": parent,
              "base_sha256": base_sha256(parent) if parent else None, "blind": args.blind, "smoke_max_tokens": args.smoke_max_tokens,
              "max_turns": args.max_turns, "hours": args.hours, "workdir": str(workdir), "start": time.time(),
              "command": [part if index != command.index("--system-prompt") + 1 else "<system prompt>"
                          for index, part in enumerate(command)],
              "system_prompt": command[command.index("--system-prompt") + 1]}
    with tempfile.NamedTemporaryFile("w", dir=workdir.parent, delete=False, suffix=".jsonl") as transcript, \
            tempfile.NamedTemporaryFile("w", dir=workdir.parent, delete=False, suffix=".log") as log:
        process = subprocess.Popen(command, cwd=workdir, stdout=transcript, stderr=log, stdin=subprocess.DEVNULL,
                                   env=os.environ | env)
        try:
            record["exit_code"] = process.wait(timeout=args.hours * 3600 + 900)
        except subprocess.TimeoutExpired:
            process.terminate()
            record["exit_code"] = process.wait(timeout=600)
            record["timed_out"] = True
    record["end"] = time.time()
    session.mkdir(parents=True, exist_ok=True)
    Path(transcript.name).rename(session / "transcript.jsonl")
    Path(log.name).rename(session / "claude.log")
    (session / "launch.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({key: record.get(key) for key in ("exit_code", "timed_out")} | {"session": str(session)}))


if __name__ == "__main__":
    main()
