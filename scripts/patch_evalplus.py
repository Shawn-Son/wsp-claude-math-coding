"""Fix successful find_zero test accounting in the pinned EvalPlus release."""
from importlib.util import find_spec
from pathlib import Path

source = Path(find_spec("evalplus.eval").origin)
text = source.read_text()
before = "                            assert abs(_poly(*inp, out)) <= atol\n                            continue"
after = ("                            assert abs(_poly(*inp, out)) <= atol\n"
         "                            details[i] = True\n"
         "                            progress.value += 1\n"
         "                            continue")
if text.count(before) != 1:
    raise RuntimeError("Expected exactly one untracked find_zero branch in EvalPlus 0.3.1")
source.write_text(text.replace(before, after))
