import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .data import load
from .io import PROTOCOL, digest, read, write


def math_grade(final, answer):
    from math_verify import parse, verify

    if not final.strip():
        return "no_answer"
    candidate = parse(final, fallback_mode="no_fallback")
    if not candidate:
        return "no_answer"
    gold = parse(r"\boxed{" + answer + "}", fallback_mode="no_fallback")
    if not gold:
        raise ValueError(f"Could not parse gold answer: {answer}")
    return "correct" if verify(gold, candidate) else "wrong"


def candidate(final, entry_point):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", final, flags=re.I | re.S)
    source = blocks[-1].strip() if blocks else final.strip()
    if not source:
        return "no_code", ""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "syntax_error", ""
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == entry_point for node in tree.body):
        return "no_code", ""
    return "candidate", source


def mbpp_grade(row):
    source = "\n".join((row["source"], row["setup"] or "", *(row["tests"] or [])))
    try:
        result = subprocess.run([sys.executable, "-I", "-c", source],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=5, env={"PATH": "/usr/local/bin:/usr/bin:/bin"})
    except subprocess.TimeoutExpired:
        return "timeout"
    return "correct" if result.returncode == 0 else "test_failure"


def execute_bundle(input_dir):
    if not Path("/.dockerenv").exists():
        raise RuntimeError("Run code grading in the isolated grader container.")
    bundle = read(input_dir / "bundle.json")
    rows = bundle["rows"]
    if bundle["dataset"] == "mbpp":
        return {row["id"]: mbpp_grade(row) if row["status"] == "candidate" else row["status"]
                for row in rows}
    shutil.copytree("/opt/cache/evalplus", "/tmp/cache/evalplus")
    from evalplus.data import get_human_eval_plus_hash

    version = PROTOCOL["humaneval_version"]
    if get_human_eval_plus_hash(version=version) != bundle["test_hash"]:
        raise ValueError("HumanEval+ test release does not match the generation manifest")
    with Path("/tmp/samples.jsonl").open("w") as samples:
        for row in rows:
            solution = row["source"] or f'def {row["entry_point"]}(*args, **kwargs): raise NotImplementedError'
            samples.write(json.dumps({"task_id": row["id"], "solution": solution}) + "\n")
    subprocess.run(["evalplus.evaluate", "--dataset", "humaneval", "--samples", "/tmp/samples.jsonl",
                    "--version", version, "--parallel", "1"], check=True, stdout=sys.stderr)
    results = read(Path("/tmp/samples_eval_results.json"))["eval"]
    grades = {}
    for row in rows:
        states = results[row["id"]][0]
        if row["status"] != "candidate":
            grades[row["id"]] = row["status"]
        elif states["base_status"] == states["plus_status"] == "pass":
            grades[row["id"]] = "correct"
        elif "timeout" in (states["base_status"], states["plus_status"]):
            grades[row["id"]] = "timeout"
        else:
            grades[row["id"]] = "test_failure"
    return grades


def prepare(run_dir, data_root, output_dir):
    manifest = read(run_dir / "manifest.json")
    name = manifest["dataset"]
    data = load(data_root, name)
    if data["checksum"] != manifest["data_hash"]:
        raise ValueError("Dataset checksum differs from the run manifest")
    by_id = {row["id"]: row for row in data["rows"]}
    sample_count = manifest["n"]
    rows_by_sample = [[] for _ in range(sample_count)]
    for task_id in manifest["task_ids"]:
        row = by_id[task_id]
        output = read(run_dir / "outputs" / f"{digest(task_id)}.json")
        if output["task_id"] != task_id:
            raise ValueError(f"Result ID mismatch: {task_id}")
        samples = output.get("samples", [output])
        if [sample.get("index", 0) for sample in samples] != list(range(sample_count)):
            raise ValueError(f"Invalid sample indices for {task_id}")
        for rows, sample in zip(rows_by_sample, samples, strict=True):
            if name in {"gsm8k", "math500"}:
                rows.append({"id": task_id, "status": math_grade(sample["final"], row["answer"])})
            else:
                status, source = candidate(sample["final"], row["entry_point"])
                item = {"id": task_id, "status": status, "source": source, "entry_point": row["entry_point"]}
                if name == "mbpp":
                    item.update(setup=row["setup"], tests=row["tests"])
                rows.append(item)
    for index, rows in enumerate(rows_by_sample):
        destination = output_dir if sample_count == 1 else output_dir / f"sample-{index}"
        if name in {"gsm8k", "math500"}:
            write(destination / "grades.json", {row["id"]: row["status"] for row in rows})
        else:
            write(destination / "bundle.json", {"dataset": name, "rows": rows,
                  "test_hash": data["source"][-1] if name == "humaneval" else None})


def summarize(run_dir, grade_dir):
    from collections import Counter

    manifest = read(run_dir / "manifest.json")
    task_ids = manifest["task_ids"]
    sample_count = manifest["n"]
    by_sample = []
    status_totals = Counter()
    hits_by_sample = [0] * sample_count
    for task_id in task_ids:
        output = read(run_dir / "outputs" / f"{digest(task_id)}.json")
        samples = output.get("samples", [output])
        if output["task_id"] != task_id or [sample.get("index", 0) for sample in samples] != list(range(sample_count)):
            raise ValueError(f"Invalid samples for {task_id}")
        for index, sample in enumerate(samples):
            hits_by_sample[index] += sample["finish_reason"] == "length"
    for index in range(sample_count):
        directory = grade_dir if sample_count == 1 else grade_dir / f"sample-{index}"
        grades = read(directory / "grades.json")
        if grades.keys() != set(task_ids):
            raise ValueError(f"Grade IDs differ from the manifest for sample {index}")
        statuses = Counter(grades.values())
        status_totals.update(statuses)
        by_sample.append({"index": index, "correct": statuses["correct"], "total": len(task_ids),
                          "score": statuses["correct"] / len(task_ids), "token_limit_hits": hits_by_sample[index],
                          "statuses": statuses})
    total = len(task_ids) * sample_count
    limit_hits = sum(hits_by_sample)
    result = {"dataset": manifest["dataset"], "seed": manifest["sampling"].get("seed"),
              "metric": "accuracy" if manifest["dataset"] in {"gsm8k", "math500"} else "pass@1",
              "problems": len(task_ids), "correct": status_totals["correct"], "total": total,
              "score": status_totals["correct"] / total, "statuses": status_totals,
              "token_limit_hits": limit_hits, "token_limit_rate": limit_hits / total,
              "samples": by_sample}
    write(grade_dir / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("run", "data", "output"):
        prep.add_argument(name, type=Path)
    summary = commands.add_parser("summarize")
    summary.add_argument("run", type=Path)
    summary.add_argument("grades", type=Path)
    commands.add_parser("sandbox").add_argument("input", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run, args.data, args.output)
    elif args.command == "summarize":
        print(json.dumps(summarize(args.run, args.grades), sort_keys=True))
    else:
        print(json.dumps(execute_bundle(args.input), sort_keys=True))
