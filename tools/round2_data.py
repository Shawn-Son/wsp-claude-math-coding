"""Build the round-2 practice data (continued editing): new problems the round-1 sessions never saw.

python tools/round2_data.py            (run on the Mac, from the repository root)
Writes data-r2/practice/{gsm8k,mbpp}.json (same format as data/practice, so the runner, grader and
controller need no new dataset names), runs/practice-pool-r2/{gsm8k,mbpp}.json (what the editor sees) and
docs/round2-pool.json (which MBPP problems were left out, and why).

Math: GSM8K train rows 1024-2047 (round 1 used rows 0-1023).
Coding: the MBPP test split (round 1 used the whole train split), minus
  1. problems close to a HumanEval+ problem: word Jaccard >= 0.45 between the MBPP text and the HumanEval+
     docstring (examples and stop words removed); the two train problems dropped in round 1 score 0.45 and 0.50;
  2. problems that repeat a round-1 practice problem: word Jaccard >= 0.9 with a train-split text;
  3. problems that ask for the same function as a HumanEval+ problem (read by hand, list below);
then the first 372 by task id, the round-1 pool size.
This file and docs/round2-pool.json are not copied to the checkout an editor can read.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wsp.data import load, mbpp_entrypoint  # noqa: E402
from wsp.io import PROTOCOL, digest, write  # noqa: E402

SAME_TASK = {32: "HumanEval/59 largest_prime_factor", 68: "HumanEval/57 monotonic",
             498: "HumanEval/13 greatest_common_divisor", 33: "HumanEval/79 decimal_to_binary",
             99: "HumanEval/79 decimal_to_binary"}
HUMANEVAL_THRESHOLD, TRAIN_THRESHOLD = 0.45, 0.9
STOP = set("write a an the function python to of in for and is that which from given with it by as or on".split())


def words(text, stop=()):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - set(stop)


def docstring(prompt):
    quoted = re.findall(r'("""|\'\'\')(.*?)\1', prompt, re.S)
    text = " ".join(part[1] for part in quoted) or prompt
    return re.split(r">>>|Example|For example|example:", text)[0]


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def build():
    from datasets import load_dataset

    spec = PROTOCOL["round2"]
    start, stop = spec["gsm8k"]
    repo, revision, config, split, _ = PROTOCOL["datasets"]["gsm8k"]
    source = load_dataset(repo, config, split=split, revision=revision)
    math_rows, math_pool = [], []
    for index in range(start, stop):
        solution, answer = source[index]["answer"].rsplit("####", 1)
        row = {"id": f"GSM8K/train/{index}", "prompt": source[index]["question"], "answer": answer.strip()}
        math_rows.append(row)
        math_pool.append({"id": row["id"], "question": row["prompt"], "solution": solution.strip(),
                          "answer": row["answer"]})
    old = load(ROOT / "data", "gsm8k")["rows"]
    if [row for row in math_rows] != old[start:stop]:
        raise ValueError("GSM8K rows differ from the prepared round-1 data file")

    repo, revision, config, _, _ = PROTOCOL["datasets"]["mbpp"]
    test = load_dataset(repo, config, split="test", revision=revision)
    human = [(row["id"], words(docstring(row["prompt"]), STOP)) for row in load(ROOT / "data", "humaneval")["rows"]]
    train = [(row["id"], words(row["prompt"])) for row in load(ROOT / "data", "mbpp")["rows"]]
    excluded, kept = [], []
    for row in sorted(test, key=lambda row: row["task_id"]):
        score, nearest = max((jaccard(words(row["text"], STOP), w), key) for key, w in human)
        repeat, twin = max((jaccard(words(row["text"]), w), key) for key, w in train)
        if score >= HUMANEVAL_THRESHOLD:
            excluded.append({"task_id": row["task_id"], "rule": "close to HumanEval+", "score": round(score, 3), "match": nearest})
        elif repeat >= TRAIN_THRESHOLD:
            excluded.append({"task_id": row["task_id"], "rule": "repeats round-1 practice", "score": round(repeat, 3), "match": twin})
        elif row["task_id"] in SAME_TASK:
            excluded.append({"task_id": row["task_id"], "rule": "same task as HumanEval+", "match": SAME_TASK[row["task_id"]]})
        else:
            kept.append(row)
    left_over = [row["task_id"] for row in kept[spec["mbpp"]:]]
    code_rows = [{"id": str(row["task_id"]), "prompt": row["text"],
                  "entry_point": mbpp_entrypoint(row["code"], row["test_list"]), "reference": row["code"],
                  "setup": row["test_setup_code"], "tests": row["test_list"]} for row in kept[:spec["mbpp"]]]
    if len(math_rows) != stop - start or len(code_rows) != spec["mbpp"]:
        raise ValueError("Unexpected pool size")
    if {row["id"] for row in code_rows} & {key for key, _ in train}:
        raise ValueError("Round-2 coding pool overlaps the round-1 pool")

    checksums = {"gsm8k": digest(math_rows), "mbpp": digest(code_rows)}
    write(ROOT / "data-r2/practice/gsm8k.json",
          {"source": [*PROTOCOL["datasets"]["gsm8k"][:4], f"rows {start}-{stop - 1}"], "checksum": checksums["gsm8k"], "rows": math_rows})
    write(ROOT / "data-r2/practice/mbpp.json",
          {"source": [repo, revision, config, "test", "round-2 selection"], "checksum": checksums["mbpp"], "rows": code_rows})
    write(ROOT / "runs/practice-pool-r2/gsm8k.json", math_pool)
    write(ROOT / "runs/practice-pool-r2/mbpp.json",
          [{key: row[key] for key in ("id", "prompt", "entry_point", "reference", "setup", "tests")} for row in code_rows])
    (ROOT / "docs/round2-pool.json").write_text(json.dumps(
        {"gsm8k": {"rows": [start, stop - 1], "count": len(math_rows)},
         "mbpp": {"split": "test", "count": len(code_rows), "first_id": code_rows[0]["id"], "last_id": code_rows[-1]["id"],
                  "thresholds": {"humaneval": HUMANEVAL_THRESHOLD, "train": TRAIN_THRESHOLD},
                  "excluded": excluded, "not_used_after_372": left_over},
         "checksums": checksums}, indent=1) + "\n")
    recorded = spec.get("checksums")
    if recorded and recorded != checksums:
        raise ValueError(f"Checksums differ from protocol.json: {checksums}")
    return checksums, len(excluded), len(left_over)


if __name__ == "__main__":
    print(build())
