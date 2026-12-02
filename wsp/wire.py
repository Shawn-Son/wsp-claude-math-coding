"""JSON-lines wire protocol shared by the GPU worker and the editor kernel."""
import json
import os
import sys
import traceback

PREFIX = "WSPMSG "


def serve(handlers, stdin, out):
    """Answer requests until stdin closes. handlers maps op name -> callable(**args)."""
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            handler = handlers.get(request.get("op"))
            if handler is None:
                raise ValueError(f"Unknown op: {request.get('op')}")
            reply = {"id": request_id, "ok": True, "result": handler(**request.get("args", {}))}
        except Exception as error:  # report every failure to the controller
            traceback.print_exc(file=sys.stderr)
            reply = {"id": request_id, "ok": False, "error": f"{type(error).__name__}: {error}"}
        out.write(PREFIX + json.dumps(reply) + "\n")
        out.flush()


def protocol_stdout():
    """Keep a private handle on stdout for replies and send all other output to stderr."""
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out
