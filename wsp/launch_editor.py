"""Start one isolated headless editing session.

python -m wsp.launch_editor {sonnet|opus|fable} {math|coding} REPEAT --job JOBID [--smoke-max-tokens N] [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "fable": "claude-fable-5-2"}
DOMAINS = {
    "math": {"skill": "solving math problems", "domain": "math", "practice": "GSM8K training problems",
             "scoring": "An answer counts only if the reasoning finishes within the token limit and the final "
                        "answer is given in \\boxed{} and is mathematically correct."},
    "coding": {"skill": "writing correct Python functions", "domain": "Python coding",
               "practice": "MBPP training problems",
               "scoring": "An answer counts only if the reasoning finishes within the token limit and the final "
                          "answer contains a Python code block defining the requested function that passes all "
                          "hidden tests."},
}
START = "Begin the editing session."
MAX_TURNS = 200
HOURS = 6
GL_ROOT = "/scratch/stats_dept_root/stats_dept1/minhyeok/wsp"


def label(editor, domain, repeat, smoke):
    return f"{editor}-{domain}-r{repeat}" + ("-smoke" if smoke else "")


def prompt(domain, max_turns=MAX_TURNS, hours=HOURS):
    template = (REPO / "prompts/editor.md").read_text()
    return template.format(**DOMAINS[domain], max_turns=max_turns, hours=hours)


def build(editor, domain, repeat, job, smoke=None, max_turns=MAX_TURNS, hours=HOURS, gl_root=GL_ROOT):
    """Return (session_dir, mcp_config, claude_command, env)."""
    name = label(editor, domain, repeat, smoke)
    session = REPO / "runs/editing" / name
    controller = [str(REPO / ".venv/bin/python"), "-m", "wsp.controller", domain, str(session),
                  "--practice", str(REPO / "data"), "--job", str(job),
                  "--remote-session", f"{gl_root}/editing/{name}", "--root", gl_root]
    if smoke:
        controller += ["--smoke-max-tokens", str(smoke)]
    config = {"mcpServers": {"wsp": {"command": controller[0], "args": controller[1:],
                                     "env": {"PYTHONPATH": str(REPO)}}}}
    # The editor brief replaces Claude Code's default (software-engineering) system prompt.
    command = ["claude", "-p", START, "--system-prompt", prompt(domain, max_turns, hours), "--model", MODELS[editor],
               "--strict-mcp-config", "--mcp-config", "<config>", "--tools", "",
               "--allowedTools", "mcp__wsp__*", "--setting-sources", "",
               "--output-format", "stream-json", "--verbose", "--max-turns", str(max_turns)]
    env = {"MCP_TOOL_TIMEOUT": str(3600 * 1000), "MCP_TIMEOUT": str(120 * 1000)}
    return session, config, command, env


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
    args = parser.parse_args()
    session, config, command, env = build(args.editor, args.domain, args.repeat, args.job, args.smoke_max_tokens,
                                          args.max_turns, args.hours)
    if args.dry_run:
        print(json.dumps({"session": str(session), "config": config, "command": command, "env": env}, indent=1))
        return
    if session.exists():
        sys.exit(f"{session} already exists; use a new REPEAT number")
    session.parent.mkdir(parents=True, exist_ok=True)
    # Run from an empty directory outside the repository so no project files or instructions are visible.
    workdir = Path(tempfile.mkdtemp(prefix="wsp-editor-"))
    config_path = workdir.parent / f"{workdir.name}-mcp.json"
    config_path.write_text(json.dumps(config))
    command[command.index("<config>")] = str(config_path)
    record = {"editor": args.editor, "model": command[command.index("--model") + 1], "domain": args.domain,
              "repeat": args.repeat, "job": args.job, "smoke_max_tokens": args.smoke_max_tokens,
              "max_turns": args.max_turns, "hours": args.hours, "workdir": str(workdir), "start": time.time(),
              "command": [part if index != command.index("--system-prompt") + 1 else "<system prompt>"
                          for index, part in enumerate(command)],
              "system_prompt": command[command.index("--system-prompt") + 1]}
    with tempfile.NamedTemporaryFile("w", dir=workdir.parent, delete=False, suffix=".jsonl") as transcript, \
            tempfile.NamedTemporaryFile("w", dir=workdir.parent, delete=False, suffix=".log") as log:
        process = subprocess.Popen(command, cwd=workdir, stdout=transcript, stderr=log, stdin=subprocess.DEVNULL,
                                   env=os.environ | env)
        try:
            record["exit_code"] = process.wait(timeout=args.hours * 3600)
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
