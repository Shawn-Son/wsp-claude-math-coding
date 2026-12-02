"""Trusted editor controller: the only MCP server an editing session sees.

Runs on the Mac. Owns the pass journal, edit log, generation store and grading, and drives a
GPU worker (wsp.worker) on Great Lakes. Launch through wsp.launch_editor, not by hand.
"""
import argparse
import json
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .editor import PracticeLimitError, PracticeSession, WorkerError
from .grade import candidate, math_grade
from .io import digest, read, write
from .worker_client import WorkerClient, WorkerOpError

REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
EXCERPT = 600
MAX_PAGE = 8000
READY_TIMEOUT = 1800
GENERATE_TIMEOUT = 3600
DEFAULT_TIMEOUT = 900


def distinct4_tail(text, window=2000):
    words = text.split()[-window:]
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    return round(len(set(grams)) / len(grams), 4) if grams else 1.0


def summarize(output, grade):
    raw = output["raw"]
    item = {"id": output["id"], "grade": grade, "tokens": output["tokens"], "finish_reason": output["finish_reason"],
            "chars": len(raw), "distinct4_tail": distinct4_tail(raw)}
    if len(raw) <= 2 * EXCERPT:
        return item | {"text": raw}
    return item | {"head": raw[:EXCERPT], "tail": raw[-EXCERPT:]}


def _brief(value):
    if isinstance(value, list) and len(value) > 16:
        return f"<list of {len(value)}>"
    if isinstance(value, dict):
        return {key: _brief(item) for key, item in value.items()}
    return value


class Controller:
    def __init__(self, session_dir, domain, practice_root, start_worker, remote_session, grader=None, smoke=False):
        self.session = Path(session_dir)
        if (self.session / "passes.json").exists() or (self.session / "edit_log.jsonl").exists():
            raise ValueError("Start each editing session in a fresh session directory")
        self.practice = PracticeSession(self.session, practice_root, domain)
        self.domain = domain
        self.dataset = {"math": "gsm8k", "coding": "mbpp"}[domain]
        if domain == "coding" and not grader:
            raise ValueError("Coding sessions need the isolated grader command")
        self.grader = grader
        self.smoke = smoke
        self.remote_session = remote_session
        self.start_worker = start_worker
        self.active = []  # current edits as {"name", "op"} with vectors inlined
        self.checksum = None
        self.finalized = False
        self.lock = threading.RLock()
        self.worker = None
        self.ready = threading.Event()
        self.startup_error = None
        threading.Thread(target=self._first_start, daemon=True).start()

    # ---- worker lifecycle ------------------------------------------------------
    def _spawn(self):
        client = self.start_worker()
        client.call("ready", timeout=READY_TIMEOUT)
        if self.active:
            replayed = client.call("replay", {"ops": self.active, "reset": False}, timeout=DEFAULT_TIMEOUT)
            if replayed["checksum"] != self.checksum:
                client.kill()
                raise WorkerError("Replayed weights differ from the logged state")
        return client

    def _first_start(self):
        try:
            self.worker = self._spawn()
        except Exception as error:  # surfaced on the first tool call
            self.startup_error = error
        self.ready.set()

    def _restart(self):
        if self.worker is not None:
            self.worker.kill()
        self.worker = self._spawn()
        self._log("worker_restarts.jsonl", {"time": time.time(), "edits": len(self.active)})

    def worker_call(self, op, args=None, timeout=DEFAULT_TIMEOUT):
        if not self.ready.wait(READY_TIMEOUT):
            raise WorkerError("Worker did not start in time")
        with self.lock:
            if self.worker is None or not self.worker.alive():
                self._restart()
            return self.worker.call(op, args, timeout)

    def _log(self, name, record):
        with (self.session / name).open("a") as file:
            file.write(json.dumps(record) + "\n")

    # ---- passes ----------------------------------------------------------------
    def _ids(self, task_ids):
        if not isinstance(task_ids, list) or any(key not in self.practice.tasks for key in task_ids):
            raise ValueError("Only practice IDs from list_practice are allowed")
        return task_ids

    def _row(self, task_id):
        row = self.practice.tasks[task_id]
        return {key: row[key] for key in ("id", "prompt", "entry_point") if key in row}

    def _charged(self, request_id, kind, task_ids, fingerprint, execute):
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            raise ValueError("request_id must be 1-64 letters, digits, '_' or '-'")
        if self.finalized:
            raise ValueError("The session is finalized")
        try:
            result = self.practice.request(request_id, kind, task_ids, fingerprint, execute)
        except WorkerError:
            # The pass was refunded. Restart the worker, restore the edits and retry once.
            with self.lock:
                self._restart()
            result = self.practice.request(request_id, kind, task_ids, fingerprint, execute)
        journal = read(self.session / "passes.json")
        used = len(journal["calls"])
        return result | {"passes_used": used, "passes_left": max(0, 10 - used)}

    def _grade(self, outputs):
        if self.dataset == "gsm8k":
            return {o["id"]: math_grade(o["final"], self.practice.tasks[o["id"]]["answer"]) for o in outputs}
        rows = []
        for output in outputs:
            task = self.practice.tasks[output["id"]]
            status, source = candidate(output["final"], task["entry_point"])
            rows.append({"id": output["id"], "status": status, "source": source, "entry_point": task["entry_point"],
                         "setup": task["setup"], "tests": task["tests"]})
        with tempfile.TemporaryDirectory() as directory:
            write(Path(directory) / "bundle.json", {"dataset": "mbpp", "rows": rows})
            response = subprocess.run([*self.grader, directory], capture_output=True, text=True, check=True, timeout=900)
        return json.loads(response.stdout)

    def practice_generate(self, request_id, task_ids):
        self._ids(task_ids)

        def execute(_kind, rows, _fingerprint):
            reply = self.worker_call("generate", {"rows": [self._row(row["id"]) for row in rows],
                                                  "dataset": self.dataset}, timeout=GENERATE_TIMEOUT)
            grades = self._grade(reply["outputs"])
            for output in reply["outputs"]:
                write(self.session / "outputs" / request_id / f"{digest(output['id'])}.json",
                      output | {"grade": grades[output["id"]]})
            return {"request_id": request_id, "revision": len(self.active), "seconds": round(reply["seconds"], 1),
                    "items": [summarize(output, grades[output["id"]]) for output in reply["outputs"]]}

        return self._charged(request_id, "generate", task_ids, f"generate:{len(self.active)}:{self.checksum}", execute)

    def _saved(self, request_id, task_id):
        path = self.session / "outputs" / str(request_id) / f"{digest(task_id)}.json"
        if not REQUEST_ID.fullmatch(str(request_id)) or not path.exists():
            raise ValueError(f"No saved output for {task_id} in request {request_id}")
        return read(path)

    def practice_probe(self, request_id, task_ids, source, end, capture, name):
        self._ids(task_ids)
        texts = {key: "" if source == "prompt" else self._saved(source, key)["raw"] for key in task_ids}
        fingerprint = json.dumps({"revision": len(self.active), "checksum": self.checksum, "source": source,
                                  "end": end, "capture": capture, "name": name}, sort_keys=True)

        def execute(_kind, rows, _fingerprint):
            items = [self._row(row["id"]) | {"output_text": texts[row["id"]], "end": end} for row in rows]
            return self.worker_call("probe", {"items": items, "dataset": self.dataset, "name": name,
                                              "capture": capture}, timeout=GENERATE_TIMEOUT)

        return self._charged(request_id, "probe", task_ids, fingerprint, execute)

    # ---- free tools --------------------------------------------------------------
    def list_practice(self, offset=0, limit=16):
        return self.practice.examples(offset, limit)

    def read_output(self, request_id, task_id, start=0, length=MAX_PAGE):
        if not 1 <= length <= MAX_PAGE or start < 0:
            raise ValueError(f"length must be 1-{MAX_PAGE} and start >= 0")
        saved = self._saved(request_id, task_id)
        return {"text": saved["raw"][start:start + length], "start": start, "total_chars": len(saved["raw"]),
                "tokens": saved["tokens"], "grade": saved["grade"]}

    def list_weights(self):
        return self.worker_call("list_weights")

    def read_weights(self, name, offset, count):
        return self.worker_call("read_weights", {"name": name, "offset": offset, "count": count})

    def weight_query(self, name, op):
        return self.worker_call("weight_query", {"name": name, "op": op})

    def vector_op(self, op):
        return self.worker_call("vector_op", {"op": op})

    def logit_lens(self, vector, k=20):
        return self.worker_call("logit_lens", {"vector": vector, "k": k})

    # ---- edits -------------------------------------------------------------------
    def edit(self, name, op):
        if self.finalized:
            raise ValueError("The session is finalized")
        result = self.worker_call("edit", {"name": name, "op": op})
        with self.lock:
            self.active.append({"name": name, "op": result["resolved"]})
            self.checksum = self.worker_call("checksum")
            self._log("edit_log.jsonl", {"event": "edit", "time": time.time(), "index": len(self.active),
                                         "name": name, "op": result["resolved"], "changed": result["changed"],
                                         "l2": result["l2"], "checksum": self.checksum})
            write(self.session / "active_edits.json", {"edits": self.active, "checksum": self.checksum})
        return {"revision": len(self.active), "changed": result["changed"], "l2": result["l2"]}

    def list_edits(self):
        return [{"revision": index + 1, "name": entry["name"], "op": _brief(entry["op"])}
                for index, entry in enumerate(self.active)]

    def revert(self, revision):
        if self.finalized:
            raise ValueError("The session is finalized")
        if not isinstance(revision, int) or not 0 <= revision <= len(self.active):
            raise ValueError(f"revision must be in [0, {len(self.active)}]")
        with self.lock:
            kept = self.active[:revision]
            result = self.worker_call("replay", {"ops": kept, "reset": True})
            self.active, self.checksum = kept, result["checksum"]
            self._log("edit_log.jsonl", {"event": "revert", "time": time.time(), "to": revision,
                                         "checksum": self.checksum})
            write(self.session / "active_edits.json", {"edits": self.active, "checksum": self.checksum})
        return {"revision": revision}

    def finalize(self, auto=False):
        if self.smoke:
            raise ValueError("Smoke sessions cannot export a checkpoint")
        if self.finalized:
            raise ValueError("The session is already finalized")
        path = f"{self.remote_session}/checkpoint"
        delta = self.worker_call("export", {"output": path}, timeout=READY_TIMEOUT)
        self.finalized = True
        write(self.session / "edits.json", delta)
        write(self.session / "checkpoint.json", {"path": path, "checksum": self.checksum, "edits": len(self.active),
                                                 "auto_finalized": auto, "time": time.time()})
        return {"changes": delta["changes"], "checkpoint_saved": True}

    # ---- dispatch and shutdown ---------------------------------------------------------
    TOOLS = ("list_practice", "practice_generate", "practice_probe", "read_output", "list_weights", "read_weights",
             "weight_query", "vector_op", "logit_lens", "edit", "list_edits", "revert", "finalize")

    def call_tool(self, tool, **kwargs):
        if tool not in self.TOOLS:
            raise ValueError(f"Unknown tool: {tool}")
        record = {"time": time.time(), "tool": tool, "args": _brief(kwargs)}
        try:
            result = getattr(self, tool)(**kwargs)
        except (ValueError, PracticeLimitError, WorkerError) as error:
            self._log("tool_calls.jsonl", record | {"ok": False, "error": str(error)})
            raise
        self._log("tool_calls.jsonl", record | {"ok": True, "result_chars": len(json.dumps(result))})
        return result

    def close(self):
        try:
            if not self.finalized and not self.smoke and self.active and self.ready.is_set() and self.worker:
                self.finalize(auto=True)
            elif not self.finalized and not self.smoke and not self.active:
                write(self.session / "checkpoint.json", {"path": None, "edits": 0, "auto_finalized": True,
                                                         "time": time.time()})
        finally:
            if self.worker is not None:
                self.worker.close()


def serve(controller):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    server = MCPServer("wsp")

    def call(tool, **kwargs):
        try:
            return controller.call_tool(tool, **kwargs)
        except WorkerError as error:
            raise ToolError(f"Infrastructure failure (any pass was refunded): {error}") from error
        except (ValueError, PracticeLimitError) as error:
            raise ToolError(str(error)) from error

    @server.tool()
    async def list_practice(offset: int = 0, limit: int = 16) -> list[dict]:
        """List practice problems (id and prompt), at most 16 per page. Free."""
        return call("list_practice", offset=offset, limit=limit)

    @server.tool()
    async def practice_generate(request_id: str, task_ids: list[str]) -> dict:
        """COSTS 1 PASS. Generate answers for 1-16 practice problems with the current weights, using the
        evaluation sampling settings (up to 32,768 tokens). Returns per problem: grade, tokens, finish_reason
        ('length' = hit the token limit), distinct4_tail (distinct 4-gram ratio of the last 2,000 words; low
        means repetition) and the first/last 600 characters. Reusing a request_id with the same arguments
        returns the saved result without charging a pass."""
        return call("practice_generate", request_id=request_id, task_ids=task_ids)

    @server.tool()
    async def practice_probe(request_id: str, task_ids: list[str], source: str, end: int, capture: int,
                             name: str) -> dict:
        """COSTS 1 PASS. Run the model on 1-8 practice problems and record activations. The input is the prompt
        followed by the first `end` tokens of the answer saved by generate request `source` (or source='prompt'
        for the prompt only); the context is capped at 16,384 tokens. Activations are kept for the last
        `capture` (1-512) positions as activation set `name`: kind 'resid' (layer l = residual stream entering
        layer l, 24 = output of the last layer), 'mlp' and 'attn' (module outputs, layers 0-23). Positions are
        counted from the first answer token (prompt tokens are negative). Returns mean norms per layer."""
        return call("practice_probe", request_id=request_id, task_ids=task_ids, source=source, end=end,
                    capture=capture, name=name)

    @server.tool()
    async def read_output(request_id: str, task_id: str, start: int = 0, length: int = 8000) -> dict:
        """Read up to 8,000 characters of a saved generation. Free."""
        return call("read_output", request_id=request_id, task_id=task_id, start=start, length=length)

    @server.tool()
    async def list_weights() -> dict:
        """Editable tensors (internal decoder weights of layers 0-23 and their layer norms) and shapes. Free."""
        return call("list_weights")

    @server.tool()
    async def read_weights(name: str, offset: int, count: int) -> list[float]:
        """Read up to 4,096 consecutive values of a flattened editable tensor. Free."""
        return call("read_weights", name=name, offset=offset, count=count)

    @server.tool()
    async def weight_query(name: str, op: dict) -> dict:
        """Weight-only analysis, free. op is one of {"op":"stats","axis":0|1} (row or column norms),
        {"op":"svd","k":1-16,"out":prefix} (stores prefix_u<i>, prefix_v<i>), {"op":"apply","vector":name or
        list,"side":"right"|"left","out":name} (W v or v W, stored)."""
        return call("weight_query", name=name, op=op)

    @server.tool()
    async def vector_op(op: dict) -> dict:
        """Vector algebra on stored vectors and activation sets, free. op is one of
        {"op":"mean","set","kind","layer","items"?:[item indices],"positions"?:[start,end],"out"},
        {"op":"diff","a","b","out"}, {"op":"normalize","a","out"}, {"op":"cosine","a","b"},
        {"op":"pca","set","kind","layer","k","out"}, {"op":"get","name","offset","count"}, {"op":"list"}."""
        return call("vector_op", op=op)

    @server.tool()
    async def logit_lens(vector: str | list[float], k: int = 20) -> list[dict]:
        """Top tokens obtained by applying the final norm and the (read-only) unembedding to a hidden-size
        vector. Free."""
        return call("logit_lens", vector=vector, k=k)

    @server.tool()
    async def edit(name: str, op: dict) -> dict:
        """Edit an editable tensor in place, free. Vectors may be stored names or lists. op is one of
        {"op":"add_to_columns","columns","vector","scale"}, {"op":"rank1_update","u","v","alpha"} (W += alpha u v^T),
        {"op":"project_out","vector","side":"output"|"input","strength"} (removes the direction from the
        output or input space), {"op":"scale","indices","factor","axis"?:0|1}, {"op":"add_vector","vector","scale"}
        (1-D only). Returns the new revision and how many values actually changed (bf16 rounding can erase tiny
        edits)."""
        return call("edit", name=name, op=op)

    @server.tool()
    async def list_edits() -> list[dict]:
        """Edits currently applied, in order. Free."""
        return call("list_edits")

    @server.tool()
    async def revert(revision: int) -> dict:
        """Undo edits so that only the first `revision` edits remain (0 = original weights). Free."""
        return call("revert", revision=revision)

    @server.tool()
    async def finalize() -> dict:
        """Save the current weights as this session's final checkpoint. Call exactly once, when done."""
        return call("finalize")

    try:
        server.run()
    finally:
        controller.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=["math", "coding"])
    parser.add_argument("session", type=Path)
    parser.add_argument("--practice", type=Path, required=True)
    parser.add_argument("--job", required=True, help="Great Lakes job ID holding the GPU")
    parser.add_argument("--remote-session", required=True)
    parser.add_argument("--root", default="/scratch/stats_dept_root/stats_dept1/minhyeok/wsp")
    parser.add_argument("--code", default="~/wsp-greatlakes")
    parser.add_argument("--ssh", default="ssh -S ~/.ssh/cm-greatlakes -o BatchMode=yes greatlakes.arc-ts.umich.edu")
    parser.add_argument("--smoke-max-tokens", type=int)
    parser.add_argument("--worker-command", help="JSON list overriding the worker command (isolation tests only)")
    args = parser.parse_args()
    remote = (f"srun --jobid={args.job} --overlap -n1 bash {args.code}/scripts/greatlakes.sh {args.root} worker "
              f"{args.remote_session}" + (f" {args.smoke_max_tokens}" if args.smoke_max_tokens else ""))
    ssh = [Path(part).expanduser().as_posix() if part.startswith("~") else part for part in args.ssh.split()]
    command = json.loads(args.worker_command) if args.worker_command else [*ssh, remote]
    args.session.mkdir(parents=True, exist_ok=True)
    start = lambda: WorkerClient(command, log_path=args.session / "worker.log")
    grader = ["bash", str(Path(__file__).resolve().parents[1] / "scripts/grade-code.sh")]
    controller = Controller(args.session, args.domain, args.practice, start, args.remote_session,
                            grader=grader if args.domain == "coding" else None, smoke=args.smoke_max_tokens is not None)
    serve(controller)


if __name__ == "__main__":
    main()
