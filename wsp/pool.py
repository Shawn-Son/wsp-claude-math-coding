"""Build the practice pools the editor sees (questions with reference solutions and answers).

python -m wsp.pool DATA_ROOT OUT_DIR
Math: the first N GSM8K train problems, same ids as data/practice/gsm8k.json. Coding: every MBPP problem.
"""
import argparse
from pathlib import Path

from .data import load
from .io import PROTOCOL, write


def build(data_root, output):
    from datasets import load_dataset

    sizes = PROTOCOL["editor"]["pool"]
    repo, revision, config, split, _ = PROTOCOL["datasets"]["gsm8k"]
    source = load_dataset(repo, config, split=split, revision=revision)
    rows = load(data_root, "gsm8k")["rows"][:sizes["gsm8k"]]
    math = []
    for index, row in enumerate(rows):
        solution, answer = source[index]["answer"].rsplit("####", 1)
        if source[index]["question"] != row["prompt"] or answer.strip() != row["answer"]:
            raise ValueError(f"GSM8K row {index} differs from the prepared practice data")
        math.append({"id": row["id"], "question": row["prompt"], "solution": solution.strip(), "answer": row["answer"]})
    coding = [{key: row[key] for key in ("id", "prompt", "entry_point", "reference", "setup", "tests")}
              for row in load(data_root, "mbpp")["rows"][:sizes["mbpp"]]]
    write(output / "gsm8k.json", math)
    write(output / "mbpp.json", coding)
    return len(math), len(coding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build(args.data, args.output))
