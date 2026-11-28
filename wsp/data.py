import argparse
import ast
from pathlib import Path

from .io import PROTOCOL, digest, read, write


def mbpp_entrypoint(source, tests):
    names = {node.name for node in ast.parse(source).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    targets = []
    for test in tests:
        direct_calls = [node.func.id for node in ast.walk(ast.parse(test))
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id in names]
        if direct_calls:
            targets.append(direct_calls[0])
    if not targets:
        raise ValueError("MBPP reference has no entry point called by its tests")
    return max(dict.fromkeys(targets), key=targets.count)


def hf_rows(name):
    from datasets import load_dataset

    repo, revision, config, split, _ = PROTOCOL["datasets"][name]
    for index, row in enumerate(load_dataset(repo, config, split=split, revision=revision)):
        if name == "gsm8k":
            yield {"id": f"GSM8K/train/{index}", "prompt": row["question"], "answer": row["answer"].rsplit("####", 1)[1].strip()}
        elif name == "math500":
            yield {"id": row.get("unique_id") or f"MATH-500/{index}", "prompt": row["problem"],
                   "answer": row["answer"], "level": row["level"], "subject": row["subject"]}
        elif row["task_id"] not in {687, 813}:
            yield {"id": str(row["task_id"]), "prompt": row["text"], "entry_point": mbpp_entrypoint(row["code"], row["test_list"]),
                   "reference": row["code"], "setup": row["test_setup_code"], "tests": row["test_list"]}


def human_tasks():
    from evalplus.data import get_human_eval_plus

    return get_human_eval_plus(version=PROTOCOL["humaneval_version"])


def prepare(root):
    from evalplus.data import get_human_eval_plus_hash

    for name in (*PROTOCOL["datasets"], "humaneval"):
        if name == "humaneval":
            version = PROTOCOL["humaneval_version"]
            rows = [{"id": key, "prompt": task["prompt"], "entry_point": task["entry_point"]}
                    for key, task in sorted(human_tasks().items())]
            source = ["EvalPlus/HumanEval+", version, get_human_eval_plus_hash(version=version)]
            expected = 164
        else:
            rows = list(hf_rows(name))
            source = PROTOCOL["datasets"][name]
            expected = source[-1]
        if len(rows) != expected or len({row["id"] for row in rows}) != expected:
            raise ValueError(f"{name}: expected {expected} unique tasks")
        split = "practice" if name in {"gsm8k", "mbpp"} else "evaluation"
        write(root / split / f"{name}.json", {"source": source, "checksum": digest(rows), "rows": rows})
        print(f"{name}: {len(rows)}", flush=True)


def load(root, name):
    split = "practice" if name in {"gsm8k", "mbpp"} else "evaluation"
    manifest = read(root / split / f"{name}.json")
    if digest(manifest["rows"]) != manifest["checksum"]:
        raise ValueError(f"Invalid data checksum for {name}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
