"""python -m analysis.gains [--tables]; see the package docstring."""
import sys
import time

from .. import config
from . import edits, equal_length, loops, robustness, rule_variants, stated_answers, wait_words, written_by_length


def main(only_tables):
    steps = [("stated_answers", stated_answers.run), ("equal_length", equal_length.run),
             ("written_by_length", written_by_length.run), ("robustness", robustness.run)]
    todo = [(n, lambda f=f: f(only_tables)) for n, f in steps]
    if not only_tables:
        todo = ([("loops", loops.run)] + todo
                + [("rule_variants", rule_variants.run), ("wait_words", wait_words.run)]
                + ([("edits", edits.run)] if (config.RUNS / "checkpoints").exists() else []))
    for name, step in todo:
        t = time.time()
        print(f"\n== {name}", flush=True)
        step()
        print(f"== {name} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main("--tables" in sys.argv)
