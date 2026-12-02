"""Controller-side client for wsp.worker over any byte pipe (local process or ssh + srun)."""
import json
import subprocess
import threading

from .editor import WorkerError

PREFIX = "WSPMSG "


class WorkerOpError(ValueError):
    """The worker rejected a request (bad arguments). Reported to the editor; no refund."""


class WorkerClient:
    def __init__(self, command, log_path=None):
        self.log = open(log_path, "a") if log_path else subprocess.DEVNULL
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, bufsize=1)
        self.replies = {}
        self.next_id = 0
        self.lock = threading.Lock()
        self.arrived = threading.Condition()
        self.closed = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            if not line.startswith(PREFIX):
                continue  # vLLM and other libraries may still print to stdout
            try:
                reply = json.loads(line[len(PREFIX):])
            except json.JSONDecodeError:
                continue
            with self.arrived:
                self.replies[reply.get("id")] = reply
                self.arrived.notify_all()
        with self.arrived:
            self.closed = True
            self.arrived.notify_all()

    def call(self, op, args=None, timeout=None):
        with self.lock:
            request_id = self.next_id
            self.next_id += 1
            try:
                self.process.stdin.write(json.dumps({"id": request_id, "op": op, "args": args or {}}) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise WorkerError(f"Worker connection lost: {error}") from error
            with self.arrived:
                if not self.arrived.wait_for(lambda: request_id in self.replies or self.closed, timeout):
                    self.kill()
                    raise WorkerError(f"Worker timed out on {op}")
                reply = self.replies.pop(request_id, None)
        if reply is None:
            raise WorkerError(f"Worker exited during {op} (code {self.process.poll()})")
        if not reply["ok"]:
            raise WorkerOpError(reply["error"])
        return reply["result"]

    def alive(self):
        return self.process.poll() is None and not self.closed

    def kill(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            try:
                stream.close()
            except OSError:
                pass

    def close(self, timeout=30):
        try:
            self.process.stdin.close()
            self.process.wait(timeout)
        except (OSError, subprocess.TimeoutExpired):
            pass
        self.kill()
        if self.log is not subprocess.DEVNULL:
            self.log.close()
