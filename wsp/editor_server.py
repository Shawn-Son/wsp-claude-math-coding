"""Practice-only MCP tools for an editor session. Launch explicitly after setup."""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from .editor import PracticeLimitError, PracticeSession, editable, export_checkpoint
from .grade import candidate, math_grade
from .io import PROTOCOL, write
from .run import partition, render, seed_for


def serve(args):
    import torch
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if (args.session / "passes.json").exists() or (args.session / "checkpoint").exists():
        raise ValueError("Start each live editor in a fresh session directory.")
    if args.domain == "coding" and not args.grader:
        raise ValueError("Coding requires the path to the isolated grader client.")
    practice = PracticeSession(args.session, args.practice_data, args.domain)
    name = {"math": "gsm8k", "coding": "mbpp"}[args.domain]
    tokenizer = AutoTokenizer.from_pretrained(args.original, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.original, local_files_only=True, dtype=torch.bfloat16
    ).to("cuda").eval().requires_grad_(False)
    params = {key: value for key, value in model.named_parameters() if editable(key)}
    changed_revision = 0
    changed_weights = set()
    closed = False
    server = MCPServer("wsp-practice")

    @server.tool()
    async def list_practice(offset: int = 0, limit: int = 16) -> list[dict]:
        """List practice problem IDs and prompts."""
        return practice.examples(offset, limit)

    @server.tool()
    async def list_weights() -> dict[str, list[int]]:
        """List editable internal weight names and shapes."""
        return {key: list(tensor.shape) for key, tensor in params.items()}

    @server.tool()
    async def read_weights(name: str, offset: int, count: int) -> list[float]:
        """Read at most 4096 consecutive values in a flattened internal tensor."""
        if name not in params:
            raise ToolError("Tensor is outside the editable allowlist")
        weight = params[name].view(-1)
        if not 0 <= offset < weight.numel() or not 1 <= count <= 4096 or offset + count > weight.numel():
            raise ValueError("Invalid tensor slice")
        return weight[offset:offset + count].float().tolist()

    @server.tool()
    async def add_to_columns(name: str, columns: list[int], vector: list[float], scale: float) -> int:
        """Add a scaled direction to selected columns of a two-dimensional internal tensor."""
        nonlocal changed_revision
        if name not in params:
            raise ToolError("Tensor is outside the editable allowlist")
        weight = params[name]
        if closed or weight.ndim != 2 or not columns or len(set(columns)) != len(columns):
            raise ValueError("Invalid edit or closed session")
        if min(columns) < 0 or max(columns) >= weight.shape[1] or len(vector) != weight.shape[0]:
            raise ValueError("Invalid column or direction shape")
        with torch.no_grad():
            direction = torch.tensor(vector, device=weight.device, dtype=torch.float32) * scale
            replacement = (weight[:, columns].float() + direction[:, None]).to(weight.dtype)
            if not torch.isfinite(replacement).all().item():
                raise ValueError("Non-finite edit")
            weight[:, columns] = replacement
        changed_weights.add(name)
        changed_revision += 1
        return changed_revision

    def tokenize(row):
        messages = [{"role": "user", "content": render(row, name)}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=True, return_dict=True, return_tensors="pt")
        return encoded.to(model.device)

    @torch.inference_mode()
    def execute(kind, rows, _revision):
        results, grading_rows = [], []
        for row in rows:
            encoded = tokenize(row)
            if kind == "probe":
                inputs = {key: value[..., :512] for key, value in encoded.items()}
                output = model(**inputs, output_hidden_states=True, use_cache=False)
                metrics = [layer[0, -1].float().norm().item() for layer in output.hidden_states]
                results.append({"id": row["id"], "layer_l2": metrics})
                continue
            config = PROTOCOL["sampling"]
            torch.manual_seed(seed_for(row["id"]))
            tokens = model.generate(**encoded, max_new_tokens=args.smoke_max_tokens or config["max_tokens"],
                                    do_sample=True,
                                    temperature=config["temperature"], top_p=config["top_p"],
                                    top_k=config["top_k"])
            answer = tokens[0, encoded["input_ids"].shape[-1]:]
            raw = tokenizer.decode(answer, skip_special_tokens=False)
            _, final = partition(raw)
            result = {"id": row["id"], "text": raw, "tokens": int(answer.numel())}
            if name == "gsm8k":
                result["grade"] = math_grade(final, row["answer"])
            else:
                status, source = candidate(final, row["entry_point"])
                grading_rows.append({"id": row["id"], "source": source, "status": status,
                                     "setup": row["setup"], "tests": row["tests"]})
            results.append(result)
        if grading_rows:
            with tempfile.TemporaryDirectory() as temp:
                write(Path(temp) / "bundle.json", {"dataset": "mbpp", "rows": grading_rows})
                response = subprocess.check_output([args.grader, temp], text=True)
                grades = json.loads(response)
            for result in results:
                result["grade"] = grades[result["id"]]
        return results

    @server.tool()
    async def practice_pass(request_id: str, kind: str, task_ids: list[str]) -> list[dict]:
        """Use one pass to generate and grade practice answers or to probe layer norms."""
        if closed or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request_id):
            raise ValueError("Invalid request ID or closed session")
        try:
            return practice.request(request_id, kind, task_ids, changed_revision, execute)
        except (ValueError, PracticeLimitError) as error:
            raise ToolError(str(error)) from error

    @server.tool()
    async def finalize() -> dict:
        """Save exactly one final checkpoint and validate its internal weight changes."""
        nonlocal closed
        output = args.session / "checkpoint"
        if args.smoke_max_tokens:
            raise ToolError("Smoke sessions cannot export a checkpoint for evaluation")
        if closed or output.exists():
            raise ToolError("This session already saved a checkpoint")
        closed = True
        delta = export_checkpoint(args.original, output, {name: params[name] for name in changed_weights})
        write(args.session / "edits.json", delta)
        return delta

    server.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=["math", "coding"])
    parser.add_argument("original", type=Path)
    parser.add_argument("practice_data", type=Path)
    parser.add_argument("session", type=Path)
    parser.add_argument("--grader")
    parser.add_argument("--smoke-max-tokens", type=int, choices=range(1, 1025), metavar="1..1024")
    args = parser.parse_args()
    serve(args)
