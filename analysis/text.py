"""Text features of one generated answer."""
import re

THINK = "</think>"
_MARKERS = {
    "wait": re.compile(r"\bwait\b", re.I),
    "alternatively": re.compile(r"\balternatively\b", re.I),
    "let_me_check": re.compile(r"\blet me (?:double[- ]?)?(?:check|verify|re-?check)\b", re.I),
    "hmm": re.compile(r"\bhmm+\b", re.I),
}
_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.I | re.S)


def loop(text, min_period=4, max_period=2000, min_repeats=3):
    """Verbatim repetition at the end of text: smallest period p whose copies fill the tail.

    If the text ends inside a run of spaces or dots that belongs to a longer repeated block, the onset is too late;
    analysis/gains/loops.py finds the earliest one (see "Known issue" in analysis/README.md).
    """
    none = {"is_loop": False, "period_chars": 0, "onset_char": -1, "repeats": 0.0}
    n = len(text)
    for p in range(min_period, min(max_period, n // min_repeats) + 1):
        if text[n - 2 * p:] != text[n - 3 * p:n - p]:
            continue
        j = n - 3 * p
        while j - p >= 0 and text[j - p:j] == text[j:j + p]:
            j -= p
        while j > 0 and text[j - 1] == text[j - 1 + p]:
            j -= 1
        repeats = (n - j) / p
        if repeats >= min_repeats:
            return {"is_loop": True, "period_chars": p, "onset_char": j, "repeats": round(repeats, 2)}
    return none


def distinct4(text, last_words=2000):
    words = text.split()[-last_words:]
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return len(set(grams)) / len(grams) if grams else float("nan")


def markers(text):
    return {k: len(r.findall(text)) for k, r in _MARKERS.items()}


def code_features(final):
    blocks = _BLOCK.findall(final)
    prose = _BLOCK.sub("", final).strip()
    stripped = final.lstrip()
    return {"blocks": len(blocks), "starts_with_fence": stripped.startswith("```"),
            "starts_with_here": bool(re.match(r"here\b", stripped, re.I)), "prose_chars": len(prose),
            "code_chars": sum(len(b) for b in blocks)}


def state(sample):
    if sample["finish_reason"] == "stop":
        return "finished"
    return "cut_answer" if THINK in sample["raw"] else "cut_think"
