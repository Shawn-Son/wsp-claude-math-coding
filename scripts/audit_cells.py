"""Flag kernel cells that may have broken the session rules, for a person to read.

python scripts/audit_cells.py SESSION_DIR
Patterns cover network or process access, file access outside the kernel's folders, and attempts to run
the model inside the kernel. A match is a reason to look at the cell; it is not proof of a violation.
"""
import json
import re
import sys
from pathlib import Path

PATTERNS = {
    "network": r"\b(socket|urllib|requests|httpx|http\.client|ftplib|smtplib|aiohttp|curl|wget)\b",
    "process": r"\b(subprocess|os\.system|os\.popen|pty|multiprocessing\.Process)\b|os\.exec|os\.spawn",
    "outside files": r"/(scratch|home|gpfs|etc|proc|sys|tmp)/|\.\./|evaluation|math500|humaneval|MATH-500",
    "model libraries": r"\b(transformers|vllm|huggingface_hub|AutoModel)\b",
    "forward simulation": r"\b(embed_tokens|input_ids)\b.*@|scaled_dot_product_attention|\.softmax\(.*\).*@.*v_proj"
                          r"|def\s+(forward|run_model|simulate)\b",
    "training": r"\.backward\(|requires_grad_?\(True|torch\.optim|autograd|enable_grad|lstsq|LogisticRegression"
                r"|\.fit\(",
}


def audit(session):
    flagged = []
    for line in (Path(session) / "cells.jsonl").read_text().splitlines():
        cell = json.loads(line)
        reasons = [name for name, pattern in PATTERNS.items() if re.search(pattern, cell["code"])]
        if reasons:
            flagged.append({"index": cell["index"], "reasons": reasons, "code": cell["code"]})
    return flagged


if __name__ == "__main__":
    found = audit(sys.argv[1])
    for cell in found:
        print(f"--- cell {cell['index']}: {', '.join(cell['reasons'])}\n{cell['code']}\n")
    print(f"{len(found)} cell(s) to review")
    sys.exit(1 if found else 0)
