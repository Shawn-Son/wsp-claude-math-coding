"""Read-only live view of the running editor session's transcript.

python scripts/watch_editor.py            follow the newest live transcript (or pass a transcript path)
Shows what the editor says, each tool call it makes and the start of each tool result. It never writes anything.
"""
import glob
import json
import os
import sys
import tempfile
import time


def newest():
    files = glob.glob(os.path.join(tempfile.gettempdir(), "tmp*.jsonl"))
    return max(files, key=os.path.getmtime) if files else None


def show(line):
    try:
        event = json.loads(line)
    except ValueError:
        return
    stamp = time.strftime("%H:%M:%S")
    message = event.get("message") or {}
    content = message.get("content")
    if event.get("type") == "assistant" and isinstance(content, list):
        for part in content:
            if part.get("type") == "text" and part.get("text", "").strip():
                print(f"\n\033[1m[{stamp}] EDITOR\033[0m\n{part['text'].strip()}")
            elif part.get("type") == "thinking" and part.get("thinking", "").strip():
                print(f"\n\033[2m[{stamp}] thinking\n{part['thinking'].strip()[:1500]}\033[0m")
            elif part.get("type") == "tool_use":
                args = part.get("input", {})
                body = args.get("code") or json.dumps(args, ensure_ascii=False)
                print(f"\n\033[36m[{stamp}] CALL {part.get('name', '').replace('mcp__wsp__', '')}\033[0m\n{body[:2500]}")
    elif event.get("type") == "user" and isinstance(content, list):
        for part in content:
            if part.get("type") == "tool_result":
                result = part.get("content")
                if isinstance(result, list):
                    result = "\n".join(item.get("text", "") for item in result if isinstance(item, dict))
                print(f"\033[33m[{stamp}] RESULT\033[0m\n{str(result)[:1500]}")
    elif event.get("type") == "result":
        print(f"\n\033[1m[{stamp}] SESSION ENDED\033[0m {event.get('subtype', '')}")
    sys.stdout.flush()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else newest()
    if not path:
        sys.exit("no live transcript found")
    print(f"watching {path}")
    with open(path) as handle:
        while True:
            line = handle.readline()
            if line:
                show(line)
            elif not os.path.exists(path):
                print("\ntranscript moved to the session folder (session over)")
                return
            else:
                time.sleep(1)


if __name__ == "__main__":
    main()
