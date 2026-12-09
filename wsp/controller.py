"""Trusted editor controller: the only MCP server an editing session sees.

Runs on the Mac. Gives the editor four tools (run_python, forward_pass, status, finalize), keeps the
pass journal, the time budget and every log, grades practice answers, and drives two processes inside
one held cluster GPU job: wsp.worker (model execution) and wsp.kernel (the editor's Python).
Launch through wsp.launch_editor, not by hand.
"""
import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .editor import WorkerError
from .grade import candidate, math_grade
from .io import PROTOCOL, read, write
from .worker_client import WorkerClient, WorkerOpError

REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
READY_TIMEOUT = 1800
EXPORT_MARGIN = 1200  # seconds kept free at the end of the session for the export
DATASETS = {"math": "gsm8k", "coding": "mbpp"}
KERNEL_LOST = ("The kernel stopped (time limit, memory or a crash) and was restarted. Variables are lost; "
               "files under WORK and saved edits are kept.")


def outcome(grade, finish_reason):
    """One label per answer, as reported to the editor."""
    if grade == "correct":
        return "correct"
    if finish_reason == "length":
        return "cut_at_max_tokens"
    return {"wrong": "wrong_answer", "no_answer": "no_answer_finished"}.get(grade, grade)


def model_summary(rows):
    graded = [row for row in rows if row["grade"] is not None]
    summary = {"answers": len(rows), "mean_tokens": round(sum(row["tokens"] for row in rows) / len(rows), 1),
               "cut_share": round(sum(row["finish_reason"] == "length" for row in rows) / len(rows), 4),
               "from_cache": sum(row["cached"] for row in rows)}
    if graded:
        counts = {}
        for row in graded:
            label = outcome(row["grade"], row["finish_reason"])
            counts[label] = counts.get(label, 0) + 1
        summary |= {"accuracy": round(counts.get("correct", 0) / len(graded), 4), "outcomes": counts}
    return summary


def paired_summary(original, edited):
    """Edited minus original accuracy over the same problems, with a paired standard error."""
    def by_problem(rows):
        table = {}
        for row in rows:
            table.setdefault(row["id"], {})[row["sample"]] = row["grade"] == "correct"
        return table

    before, after = by_problem(original), by_problem(edited)
    differences = [sum(after[key].values()) / len(after[key]) - sum(before[key].values()) / len(before[key])
                   for key in before]
    count = len(differences)
    mean = sum(differences) / count
    spread = math.sqrt(sum((value - mean) ** 2 for value in differences) / (count - 1) / count) if count > 1 else None
    flips = [(before[key][sample], after[key][sample]) for key in before for sample in before[key]]
    return {"problems": count, "difference": round(mean, 4),
            "standard_error": None if spread is None else round(spread, 4),
            "wrong_to_right": sum(not a and b for a, b in flips), "right_to_wrong": sum(a and not b for a, b in flips)}


class Controller:
    def __init__(self, session_dir, domain, pool_file, start_worker, start_kernel, remote_session, cache_dir,
                 grader=None, hours=None, limits=None, smoke=False, base_sha256=None):
        self.session = Path(session_dir)
        if (self.session / "passes.json").exists():
            raise ValueError("Start each editing session in a fresh session directory")
        self.session.mkdir(parents=True, exist_ok=True)
        self.limits = dict(limits or PROTOCOL["editor"])
        self.domain, self.dataset = domain, DATASETS[domain]
        self.tasks = {row["id"]: row for row in read(Path(pool_file))}
        if domain == "coding" and not grader:
            raise ValueError("Coding sessions need the isolated grader command")
        self.grader, self.smoke = grader, smoke
        # Continued sessions: the weight file both remote processes must have loaded as their "original".
        self.base_sha256 = base_sha256
        self.remote_session, self.cache_dir = remote_session, cache_dir
        self.deadline = time.time() + 3600 * (hours if hours is not None else self.limits["hours"])
        self.kernel_grace = 120
        self.calls = {}      # request_id -> {"request", "result"}
        self.cells = 0
        self.finalized = False
        self.lock = threading.RLock()
        self.clients = {"worker": None, "kernel": None}
        self.starters = {"worker": start_worker, "kernel": start_kernel}
        self.ready = threading.Event()
        self.startup_error = None
        write(self.session / "passes.json", {"calls": self.calls})
        threading.Thread(target=self._first_start, daemon=True).start()

    # ---- remote processes --------------------------------------------------------
    def _first_start(self):
        try:
            for name in ("kernel", "worker"):
                self._start(name)
        except Exception as error:  # surfaced on the first tool call
            self.startup_error = error
        self.ready.set()

    def _start(self, name):
        if self.clients[name] is not None:
            self.clients[name].kill()
        self.clients[name] = None
        client = self.starters[name]()
        reply = client.call("ready", timeout=READY_TIMEOUT)
        self._check_base(name, reply, client)
        self.clients[name] = client

    def _check_base(self, name, reply, client=None):
        """A continued session must never run on other weights than its starting checkpoint."""
        if self.base_sha256 is None:
            return
        found = (reply or {}).get("weights_sha256")
        if found != self.base_sha256:
            if client is not None:
                client.kill()
            self._log("restarts.jsonl", {"time": time.time(), "process": name, "wrong_base": found})
            raise WorkerError(f"The {name} loaded weights {found}, not the starting checkpoint {self.base_sha256}")

    def _call(self, name, op, args=None, timeout=900):
        if not self.ready.wait(READY_TIMEOUT):
            raise WorkerError("The GPU job did not start in time")
        with self.lock:
            if self.clients[name] is None or not self.clients[name].alive():
                self._start(name)
                self._log("restarts.jsonl", {"time": time.time(), "process": name})
            return self.clients[name].call(op, args, timeout)

    def _log(self, name, record):
        with (self.session / name).open("a") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _left(self):
        return self.deadline - time.time()

    def _open(self):
        if self.finalized:
            raise ValueError("The session is finalized")
        if self._left() <= 0:
            raise ValueError("The session time is over. Call finalize.")

    # ---- tools ---------------------------------------------------------------------
    def run_python(self, code):
        self._open()
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a non-empty string")
        if self.cells >= self.limits["code_runs"]:
            raise ValueError(f"The limit of {self.limits['code_runs']} code runs is used up")
        self.cells += 1
        try:
            result = self._call("kernel", "run", {"code": code},
                                timeout=self.limits["code_seconds"] + self.kernel_grace)
        except WorkerError:
            with self.lock:
                self._start("kernel")
            result = {"ok": False, "output": KERNEL_LOST, "seconds": None}
        self._log("cells.jsonl", {"time": time.time(), "index": self.cells, "code": code} | result)
        return result | {"code_runs_left": self.limits["code_runs"] - self.cells}

    def _validate(self, request):
        if not isinstance(request, dict) or request.get("type") not in ("generate", "teacher_forced"):
            raise ValueError('request.type must be "generate" or "teacher_forced"')
        model = request.get("model", "edited")
        if model not in ("original", "edited", "both"):
            raise ValueError('model must be "original", "edited" or "both"')
        models = ["original", "edited"] if model == "both" else [model]
        full = PROTOCOL["sampling"]["max_tokens"]
        if request["type"] == "generate":
            unknown = set(request) - {"type", "model", "problems", "prompts", "n", "max_tokens", "activations"}
            if unknown:
                raise ValueError(f"Unknown fields: {sorted(unknown)}")
            problems, prompts = request.get("problems"), request.get("prompts")
            if (problems is None) == (prompts is None):
                raise ValueError("Give either problems (practice ids) or prompts (your own user messages)")
            if problems is not None:
                if (not isinstance(problems, list) or len(set(problems)) != len(problems)
                        or any(key not in self.tasks for key in problems)):
                    raise ValueError("problems must be distinct ids from PRACTICE")
                items = []
                for key in problems:
                    row = self.tasks[key]
                    items.append({"id": key, "prompt": row.get("question", row.get("prompt"))}
                                 | ({"entry_point": row["entry_point"]} if "entry_point" in row else {}))
            else:
                if not isinstance(prompts, list) or any(not isinstance(text, str) or not text for text in prompts):
                    raise ValueError("prompts must be a list of non-empty strings")
                items = [{"id": f"custom/{index}", "text": text} for index, text in enumerate(prompts)]
            n, max_tokens = request.get("n", 1), request.get("max_tokens", full)
            if not isinstance(n, int) or not 1 <= n <= self.limits["samples"]:
                raise ValueError(f"n must be 1-{self.limits['samples']}")
            if not isinstance(max_tokens, int) or not 1 <= max_tokens <= full:
                raise ValueError(f"max_tokens must be 1-{full}")
            if not 1 <= len(items) * n <= self.limits["generations"]:
                raise ValueError(f"problems x n must be 1-{self.limits['generations']} per model")
            activations = request.get("activations")
            if activations is not None and not isinstance(activations, dict):
                raise ValueError('activations must be an object such as {"layers": [12, 24], "mlp": false}')
            live = 0
            for name in models:
                cached = name == "original" and problems is not None and max_tokens == full and not self.smoke
                live += len(items) * (n - 1 if cached else n)
            estimate = 60 + live * max_tokens / self.limits["tokens_per_second"]
            if activations:
                estimate += len(models) * len(items) * n * 3
            args = {"dataset": self.dataset, "items": items, "models": models, "n": n, "max_tokens": max_tokens,
                    "cache_dir": self.cache_dir, "activations": activations}
            return "generate", args, estimate
        unknown = set(request) - {"type", "model", "texts", "chats", "return"}
        if unknown:
            raise ValueError(f"Unknown fields: {sorted(unknown)}")
        texts, chats = request.get("texts"), request.get("chats")
        if (texts is None) == (chats is None):
            raise ValueError("Give either texts or chats")
        if texts is not None and (not isinstance(texts, list) or any(not isinstance(text, str) for text in texts)):
            raise ValueError("texts must be a list of strings")
        if chats is not None and (not isinstance(chats, list) or any(
                not isinstance(chat, list) or not chat or any(set(message) != {"role", "content"} for message in chat)
                for chat in chats)):
            raise ValueError('chats must be a list of conversations, each a list of {"role", "content"} messages')
        size = sum(len(text) for text in texts) if texts is not None else sum(
            len(message["content"]) for chat in chats for message in chat)
        estimate = 60 + len(models) * (size / 3) / 2000
        args = {"models": models, "texts": texts, "chats": chats, "ret": request.get("return") or {}}
        return "teacher_forced", args, estimate

    def _grade(self, outputs):
        """Grade every answer to a practice problem; custom prompts stay ungraded."""
        keys = [f"{row['model']}|{row['id']}|{row['sample']}" for row in outputs]
        grades = dict.fromkeys(keys)
        if self.dataset == "gsm8k":
            for key, row in zip(keys, outputs):
                if row["id"] in self.tasks:
                    grades[key] = math_grade(row["final"], self.tasks[row["id"]]["answer"])
            return grades
        bundle = []
        for key, row in zip(keys, outputs):
            if row["id"] in self.tasks:
                task = self.tasks[row["id"]]
                status, source = candidate(row["final"], task["entry_point"])
                bundle.append({"id": key, "status": status, "source": source, "entry_point": task["entry_point"],
                               "setup": task["setup"], "tests": task["tests"]})
        if bundle:
            with tempfile.TemporaryDirectory() as directory:
                write(Path(directory) / "bundle.json", {"dataset": "mbpp", "rows": bundle})
                response = subprocess.run([*self.grader, directory], capture_output=True, text=True, check=True,
                                          timeout=1800)
            grades |= json.loads(response.stdout)
        return grades

    def _execute(self, kind, args, pass_dir):
        state = self._call("worker", "sync")
        if kind == "teacher_forced":
            reply = self._call("worker", "teacher_forced", args | {"pass_dir": pass_dir}, timeout=7200)
            return state, reply, None
        reply = self._call("worker", "generate", args | {"pass_dir": pass_dir}, timeout=6 * 3600)
        grades = self._grade(reply["outputs"])
        self._call("worker", "record", {"pass_dir": pass_dir, "grades": grades})
        rows = [row | {"grade": grades[f"{row['model']}|{row['id']}|{row['sample']}"]} for row in reply["outputs"]]
        return state, reply, rows

    def forward_pass(self, request_id, request):
        self._open()
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            raise ValueError("request_id must be 1-64 letters, digits, '_' or '-'")
        with self.lock:
            previous = self.calls.get(request_id)
            if previous is not None:
                if previous["request"] != request:
                    raise ValueError("This request_id was already used for a different request")
                return previous["result"]
            budget = self.limits["passes"]
            if len(self.calls) >= budget:
                raise ValueError(f"All {budget} forward passes are used")
            kind, args, estimate = self._validate(request)
            available = self._left() - EXPORT_MARGIN
            if estimate > available:
                raise ValueError(f"Refused without charge: this request may take about {estimate / 60:.0f} minutes "
                                 f"but only {max(available, 0) / 60:.0f} minutes of session time can be used. "
                                 "Use fewer problems or a lower max_tokens.")
            number = len(self.calls) + 1
            name = f"{number:02d}-{request_id}"
            pass_dir = f"{self.remote_session}/work/passes/{name}"
            started = time.time()
            try:
                state, reply, rows = self._execute(kind, args, pass_dir)
            except WorkerError:
                # Infrastructure failure: nothing is charged. Restart and try once more.
                self._start("worker")
                self._log("restarts.jsonl", {"time": time.time(), "process": "worker", "during": request_id})
                state, reply, rows = self._execute(kind, args, pass_dir)
            except WorkerOpError as error:
                raise ValueError(f"Refused without charge: {error}") from error
            result = {"request_id": request_id, "pass": number, "type": kind, "files": f"WORK/passes/{name}/",
                      "edit_checksum": state["checksum"], "edited_tensors": len(state["tensors"]),
                      "seconds": round(time.time() - started, 1)}
            if kind == "generate":
                per_model = {model: [row for row in rows if row["model"] == model] for model in args["models"]}
                result["models"] = {model: model_summary(group) for model, group in per_model.items()}
                if len(per_model) == 2 and all(row["grade"] is not None for row in rows):
                    result["paired"] = paired_summary(per_model["original"], per_model["edited"])
                result["generation_seconds"] = round(reply["seconds"], 1)
                write(self.session / "passes" / name / "outputs.json", rows)
            else:
                result |= {key: reply[key] for key in ("tokens", "hidden_layers", "mlp_layers", "attn_layers")}
                result["texts"] = len(reply["texts"])
            self.calls[request_id] = {"request": request, "result": result}
            result |= {"passes_used": len(self.calls), "passes_left": budget - len(self.calls),
                       "minutes_left": round(self._left() / 60)}
            write(self.session / "passes.json", {"calls": self.calls})
            write(self.session / "passes" / name / "request.json", request)
            self._log("edit_snapshots.jsonl", {"time": time.time(), "pass": number, "request_id": request_id} | state)
            return result

    def status(self):
        try:
            edited = self._call("kernel", "edited", timeout=120)
        except WorkerError:
            edited = None
        used = len(self.calls)
        return {"passes_used": used, "passes_left": self.limits["passes"] - used,
                "code_runs_used": self.cells, "code_runs_left": self.limits["code_runs"] - self.cells,
                "minutes_left": round(max(self._left(), 0) / 60), "edited_tensors": edited,
                "finalized": self.finalized,
                "passes": [{"request_id": key, "pass": call["result"]["pass"], "type": call["result"]["type"],
                            "files": call["result"]["files"]} for key, call in self.calls.items()]}

    def finalize(self, auto=False):
        if self.smoke:
            raise ValueError("Smoke sessions cannot export a checkpoint")
        if self.finalized:
            raise ValueError("The session is already finalized")
        with self.lock:
            if self.base_sha256 is not None:
                self._check_base("worker", self._call("worker", "ready", timeout=READY_TIMEOUT))
            state = self._call("worker", "sync")
            record = {"edit_checksum": state["checksum"], "tensors": state["tensors"], "auto_finalized": auto,
                      "base_sha256": self.base_sha256,
                      "time": time.time(), "passes_used": len(self.calls), "code_runs_used": self.cells}
            if state["tensors"]:
                path = f"{self.remote_session}/checkpoint"
                delta = self._call("worker", "export", {"output": path}, timeout=READY_TIMEOUT)
                write(self.session / "edits.json", delta)
                record |= {"path": path, "delta_checksum": delta["checksum"]}
            else:
                record["path"] = None  # no edit: the result is the original model
            self.finalized = True
            write(self.session / "checkpoint.json", record)
        return {"saved": True, "edited_tensors": len(state["tensors"])}

    # ---- dispatch and shutdown -------------------------------------------------------
    TOOLS = ("run_python", "forward_pass", "status", "finalize")

    def call_tool(self, tool, **kwargs):
        if tool not in self.TOOLS:
            raise ValueError(f"Unknown tool: {tool}")
        if self.startup_error is not None:
            raise WorkerError(f"The GPU job could not be reached: {self.startup_error}")
        record = {"time": time.time(), "tool": tool,
                  "args": {key: value if key != "code" else f"<{len(value)} chars>" for key, value in kwargs.items()}}
        try:
            result = getattr(self, tool)(**kwargs)
        except (ValueError, WorkerError) as error:
            self._log("tool_calls.jsonl", record | {"ok": False, "error": str(error)})
            raise
        self._log("tool_calls.jsonl", record | {"ok": True, "result_chars": len(json.dumps(result))})
        return result

    def close(self):
        try:
            if not self.finalized and not self.smoke and self.ready.is_set() and self.startup_error is None:
                self.finalize(auto=True)
        finally:
            for client in self.clients.values():
                if client is not None:
                    client.close()


def serve(controller):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    server = MCPServer("wsp")

    def call(tool, **kwargs):
        try:
            return controller.call_tool(tool, **kwargs)
        except WorkerError as error:
            raise ToolError(f"Infrastructure failure, nothing was charged; try again: {error}") from error
        except ValueError as error:
            raise ToolError(str(error)) from error

    @server.tool()
    async def run_python(code: str) -> dict:
        """Run Python in your persistent kernel (CPU only, no internet). Free; at most 300 runs, 900 seconds
        each, output cut at 10,000 characters. The value of a trailing expression is printed. Variables persist
        between runs. Available: numpy as np, torch, scipy, sklearn, pandas, sympy, networkx, safetensors, and
        NAMES (editable tensor names), ALL_NAMES (every tensor, readable), load(name), load_original(name),
        save_edit(name, tensor), drop_edit(name), edited(), tok (the tokenizer), PRACTICE (the practice
        problems with reference solutions and answers), WORK (a folder you can read and write; forward-pass
        results appear under WORK/passes/). save_edit replaces a whole tensor; it is stored in the model's
        bfloat16 and the reply says how many values really changed. The model can only be run through
        forward_pass, never inside this kernel."""
        return call("run_python", code=code)

    @server.tool()
    async def forward_pass(request_id: str, request: dict) -> dict:
        """Run the model. Each successful request costs 1 of your 10 passes, whatever its size; refused or
        failed requests are free, and repeating a request_id returns the saved result.

        Generation: {"type":"generate", "model":"original"|"edited"|"both", "problems":[practice ids] or
        "prompts":[your own user messages], "n":1-4 samples each, "max_tokens":up to 32768,
        "activations":{"layers":[0..24], "mlp":true|false} (optional)}. problems x n may be at most 256 per
        model. Uses the benchmark's chat template, instruction suffix and sampling settings; each problem has a
        fixed seed, the same for both models. Returns accuracy, mean tokens, share cut at max_tokens and
        outcome counts per model; with "both" also the paired accuracy difference (edited minus original), its
        standard error and the number of answers that flipped. Full texts and grades are written to
        generations.jsonl in the pass folder; requested activations to .npy files there (see
        activations_<model>.json).

        Teacher forcing: {"type":"teacher_forced", "model":..., "texts":[raw strings] or "chats":[[{"role",
        "content"}, ...]], "return":{"token_logprobs":bool, "topk":0-50, "hidden_states":[layers 0..24],
        "mlp_act":[layers 0..23], "attn_out":[layers 0..23]}}. Up to 1,024 texts and 524,288 tokens in total.
        Writes per-token arrays tf_<model>_<i>_<kind>.npy to the pass folder (see teacher_forced.json).
        The "prompt" field of generations.jsonl is the exact prompt string, so prompt + raw answer can be
        passed back as a text.

        "edited" means the tensors currently saved with save_edit."""
        return call("forward_pass", request_id=request_id, request=request)

    @server.tool()
    async def status() -> dict:
        """Passes and code runs used and left, minutes of session time left, tensors currently edited, and
        where each pass's files are. Free."""
        return call("status")

    @server.tool()
    async def finalize() -> dict:
        """End the session and submit the tensors currently saved with save_edit as your final edit. Call once,
        when you are done."""
        return call("finalize")

    try:
        server.run()
    finally:
        controller.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=sorted(DATASETS))
    parser.add_argument("session", type=Path)
    parser.add_argument("--pool", type=Path, required=True, help="Local practice pool file for this domain")
    parser.add_argument("--job", required=True, help="cluster job ID holding the GPU")
    parser.add_argument("--remote-session", required=True)
    parser.add_argument("--root", default=os.environ.get("WSP_ROOT"), help="Project directory on the cluster (default: $WSP_ROOT)")
    parser.add_argument("--code", default="~/wsp-cluster")
    parser.add_argument("--ssh", default="ssh -S ~/.ssh/cm-cluster -o BatchMode=yes " + os.environ.get("WSP_CLUSTER_HOST", "CLUSTER_HOST"))
    parser.add_argument("--hours", type=float)
    parser.add_argument("--smoke-max-tokens", type=int)
    parser.add_argument("--worker-command", help="JSON list overriding the worker command (isolation tests only)")
    parser.add_argument("--kernel-command", help="JSON list overriding the kernel command (isolation tests only)")
    parser.add_argument("--base", help="Continued session: remote edited checkpoint to start from")
    parser.add_argument("--base-sha256", help="Continued session: sha256 of that checkpoint's weight file")
    parser.add_argument("--remote-pool", help="Continued session: remote practice pool file")
    parser.add_argument("--cache-dir", help="Remote folder of stored answers of the starting model")
    parser.add_argument("--round1", help="Continued session: remote work folder of the earlier session")
    args = parser.parse_args()
    if not args.root:
        parser.error("--root or WSP_ROOT is required")
    if bool(args.base) != bool(args.base_sha256) or (args.base and not (args.remote_pool and args.cache_dir)):
        parser.error("--base needs --base-sha256, --remote-pool and --cache-dir")
    if not args.base and (args.remote_pool or args.round1):
        parser.error("--remote-pool and --round1 belong to a continued session (--base)")
    dataset = DATASETS[args.domain]
    step = f"srun --jobid={args.job} --overlap -n1 bash {args.code}/scripts/cluster.sh {args.root}"
    worker = f"{step} worker {args.remote_session}" + (f" {args.smoke_max_tokens}" if args.smoke_max_tokens else "")
    kernel = f"{step} kernel {args.remote_session} {dataset}"
    if args.base:
        worker += f" --base {args.base}"
        kernel += f" --base {args.base} --pool {args.remote_pool}" + (f" --round1 {args.round1}" if args.round1 else "")
    ssh = [Path(part).expanduser().as_posix() if part.startswith("~") else part for part in args.ssh.split()]
    commands = {"worker": json.loads(args.worker_command) if args.worker_command else [*ssh, worker],
                "kernel": json.loads(args.kernel_command) if args.kernel_command else [*ssh, kernel]}
    args.session.mkdir(parents=True, exist_ok=True)
    start = {name: (lambda name=name: WorkerClient(commands[name], log_path=args.session / f"{name}.log"))
             for name in commands}
    grader = ["bash", str(Path(__file__).resolve().parents[1] / "scripts/grade-code.sh")]
    controller = Controller(args.session, args.domain, args.pool, start["worker"], start["kernel"],
                            args.remote_session, args.cache_dir or f"{args.root}/pool/{dataset}",
                            grader=grader if args.domain == "coding" else None, hours=args.hours,
                            smoke=args.smoke_max_tokens is not None, base_sha256=args.base_sha256)
    serve(controller)


if __name__ == "__main__":
    main()
