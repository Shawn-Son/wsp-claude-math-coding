"""B8 (exploratory): how and where math answers end their thinking (T19, T19b).

For every math answer that writes </think>, the text just before it decides the close type:
    newline    - the thinking ends with a single line break (the only exit the original model uses)
    paragraph  - it ends with a blank line (a paragraph break)
    mid_line   - no line break at all (the close interrupts a line)
Per close type: share of closes, accuracy, whether the thinking's last 400 characters state a conclusion
(\\boxed, "final answer", "answer is", "the answer", "therefore", "thus", "so the"), and whether the reference
answer appears anywhere in the thinking (approximate string match after normalisation; reported separately for
references of at least three characters, where chance matches are rare).
T19b joins the blind error labels (T8) to the close type of each sampled finished-but-wrong answer.
"""
import json
import re

import numpy as np
import pandas as pd

from . import agreement, config, load, tables

CONCLUDE = re.compile(r"\\boxed|final answer|answer is|the answer|therefore|thus|so the", re.I)


def norm(s):
    s = re.sub(r"\\left|\\right|\\!|\\,|\\;|\$|\s|\\text\{[^}]*\}|\^\{?\\circ\}?|\\dfrac|\\tfrac", lambda m: "\\frac" if "frac" in m.group() else "", s)
    return s.replace("{", "").replace("}", "").lower()


def close_type(reasoning_end):
    if reasoning_end.endswith("\n\n"):
        return "paragraph"
    if reasoning_end.endswith("\n"):
        return "newline"
    return "mid_line"


def after_repeat(think):
    """The last non-empty line of the thinking already occurred verbatim at least twice before (a repetition exit)."""
    lines = [l.strip() for l in think.split("\n") if l.strip()]
    return bool(lines) and len(lines[-1]) >= 8 and lines[:-1].count(lines[-1]) >= 2


def gold_in(text, gold):
    g = norm(gold)
    if not g:
        return False
    t = norm(text)
    if re.fullmatch(r"-?\d+", g):
        return re.search(rf"(?<![\d.]){re.escape(g)}(?![\d.])", t) is not None
    return g in t


def rows():
    meta = load.problem_meta("math")
    smp = load.samples()
    smp = smp[smp.domain == "math"].set_index(["run", "session", "problem", "sample"])
    out = []
    for run in config.RUN_SEEDS:
        for session in ["baseline"] + [s.name for s in config.SESSIONS if s.domain == "math"]:
            path = load.eval_path("math", run, session)
            if path is None:
                continue
            for pid, samples in load.outputs(path).items():
                gold = meta[pid]["answer"]
                for x in samples:
                    raw = x["raw"]
                    i = raw.find("</think>")
                    if i < 0:
                        continue
                    think = raw[:i]
                    r = smp.loc[(run, session, pid, x["index"])]
                    out.append({"run": run, "session": session, "problem": pid, "sample": x["index"],
                                "close": close_type(think), "state": r.state, "correct": bool(r.correct),
                                "concluded": bool(CONCLUDE.search(think[-400:])), "after_repeat": after_repeat(think),
                                "gold_in_think": gold_in(think, gold), "gold_long": len(norm(gold)) >= 3,
                                "think_chars": len(think), "n_close": raw.count("</think>")})
    return pd.DataFrame(out)


def run():
    d = rows()
    d.to_csv(config.out("data", "closing.csv"), index=False)
    g = d.groupby(["session", "run", "close"])
    t = g.agg(n=("correct", "size"), accuracy=("correct", "mean"), finished=("state", lambda s: (s == "finished").mean()),
              concluded=("concluded", "mean"), after_repeat=("after_repeat", "mean"), gold_in_think=("gold_in_think", "mean"),
              median_think_chars=("think_chars", "median"), multi_close=("n_close", lambda s: (s > 1).mean())).reset_index()
    t["share"] = t.n / t.groupby(["session", "run"]).n.transform("sum")
    long_ = d[d.gold_long].groupby(["session", "run", "close"]).gold_in_think.mean().rename("gold_in_think_long")
    t = t.join(long_, on=["session", "run", "close"])
    # accuracy among answers that closed without the reference answer anywhere in the thinking
    blind = d[~d.gold_in_think].groupby(["session", "run", "close"]).correct.mean().rename("accuracy_gold_absent")
    t = t.join(blind, on=["session", "run", "close"])
    cols = ["session", "run", "close", "n", "share", "accuracy", "finished", "concluded", "after_repeat", "gold_in_think",
            "gold_in_think_long", "accuracy_gold_absent", "median_think_chars", "multi_close"]
    t = t[cols]
    tables.write(t, "T19_close_types", "Math answers that write </think>, by what precedes it: newline (single line break), "
                 "paragraph (blank line) or mid_line (no line break). share = of all closes in that session and run. "
                 "concluded = the thinking's last 400 characters state a conclusion (boxed, 'answer is', 'therefore', ...); "
                 "after_repeat = its last line already occurred verbatim twice before (an exit from a repetition). "
                 "gold_in_think = the reference answer appears in the thinking (normalised string match; _long: only "
                 "references of 3+ characters). accuracy_gold_absent = accuracy when it does not. multi_close = share with "
                 "more than one </think>. Exploratory (B8).")
    r = d[d.close == "newline"].groupby(["session", "run", "after_repeat"]).agg(
        n=("correct", "size"), accuracy=("correct", "mean"), gold_in_think=("gold_in_think", "mean"),
        multi_close=("n_close", lambda x: (x > 1).mean()), median_think_chars=("think_chars", "median")).reset_index()
    r["share_of_closes"] = r.n / r.groupby(["session", "run"]).n.transform("sum")
    smp = load.samples()
    base = smp[(smp.domain == "math") & (smp.session == "baseline")].groupby(["run", "problem"]).correct.mean()
    nl = d[d.close == "newline"].join(base.rename("baseline_problem_accuracy"), on=["run", "problem"])
    r = r.join(nl.groupby(["session", "run", "after_repeat"]).baseline_problem_accuracy.mean(),
               on=["session", "run", "after_repeat"])
    tables.write(r, "T19c_repeat_exits", "Newline closes split by whether the close follows a line already written twice "
                 "(an exit from a repetition) or not. baseline_problem_accuracy = the baseline's accuracy on the same problems "
                 "(same run), i.e. what these answers would score without the edit.")
    kf = config.OUT / "qualitative" / "errors_key.json"
    if not kf.exists() or agreement.labels("math", "C2") is None:
        return t, None
    key = json.loads(kf.read_text())
    lab = agreement.final_labels("math")
    lab = lab.assign(**{c: lab.id.map(lambda i, c=c: key[i][c]) for c in ("session", "problem", "sample")})
    j = lab.merge(d[d.run == "s0"], on=["session", "problem", "sample"], how="left")
    b = j.groupby(["session", "close"]).agg(n=("id", "size"), early_closing=("early_closing", lambda s: (s == "True").mean()),
                                           concluded=("concluded", "mean"), after_repeat=("after_repeat", "mean"),
                                           gold_in_think=("gold_in_think", "mean")).reset_index()
    tables.write(b, "T19b_close_type_errors", "The blindly labelled finished-but-wrong math answers of run 1 (T8 sample), by "
                 "close type: share labelled early_closing, share whose thinking ends on a stated conclusion, share whose "
                 "thinking contains the reference answer.")
    return t, b


if __name__ == "__main__":
    t, b = run()
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(t.round(3).to_string())
        print(b.round(3).to_string() if b is not None else "no labels")
