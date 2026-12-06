# Brief for error-type readers

You will classify wrong answers of a small language model (Qwen3.5-0.8B and edited versions of it; you are not
told which version wrote which answer). Every item is an answer that **finished** (the model stopped on its own)
and was graded **not correct**.

## What you may read

Only the items for your domain, printed in batches:

```bash
.venv/bin/python analysis/qual/print_items.py DOMAIN START COUNT      # e.g. math 0 8
```

Each item has: the problem, the reference answer (math) or the function name (coding), the grade status, the
length of the reasoning, the median reasoning length of correct answers to the same problem (if any model
solved it; a rough yardstick only), an excerpt of the reasoning (start and end), and the text after the
reasoning (the final answer). Do not open any other file in the repository, in particular nothing under
`runs/`, `docs/` or `analysis/out/` except through the command above, and never `errors_key.json`.

## Categories

Math (`status` is `wrong`):
- `early_closing`: the answer concludes before the work needed for it is done: a required step is skipped,
  a check is started and abandoned, or the final answer does not follow from the preceding computation.
- `calculation_error`: the approach is sound and carried through, but arithmetic or algebra goes wrong.
- `misread_problem`: solves a different question than the one asked (wrong quantity, wrong condition).
- `wrong_approach`: a method that cannot give the right answer, carried through.
- `format_or_extraction`: the content is right (or equivalent to the reference) but the grader could not match
  it, e.g. a different but equivalent form, the box holds an expression with units or extra text, or the box
  is missing although the answer is stated.
- `other`: none of the above (say what).

Coding (`status` is `test_failure`, `no_code`, `syntax_error` or `timeout`):
- `early_closing`: stops before writing a complete implementation (stub, partial function, only an outline).
- `logic_error`: complete implementation with wrong logic for the main case.
- `edge_case`: right for the main case, fails an edge case or special input.
- `misread_spec`: implements a different specification than the docstring asks.
- `format_or_extraction`: the code is fine but not usable by the grader: no fenced block, the wrong function
  name, extra prose inside the block, several blocks where the last one is not the solution, missing imports.
- `other`.

Pick the single category that best explains why the answer is wrong. Separately, mark `early_closing` true or
false for every item using the math definition above (for coding, the coding one), even when your chosen
category is something else.

## What to write

One JSON file, `analysis/out/qualitative/errors/labels-DOMAIN.CODER.json`: a list with one object per item,
for **every** item in the domain, in id order:

```json
[{"id": "E0001", "category": "calculation_error", "early_closing": false, "confidence": "high|medium|low",
  "note": "at most 30 words: the decisive mistake"}]
```

Write the file as you go (rewrite it after each batch) so that work is not lost. When done, check that the
number of objects equals the number of items, then reply with the category counts.
