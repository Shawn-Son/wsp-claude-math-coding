"""E1 automatic timeline (cell categories, passes, edits) and G1 effort table."""
import json
import re

import numpy as np
import pandas as pd

from . import config, figs, load, tables

CATS = [  # first match wins
    ("edit", r"save_edit\(|drop_edit\("),
    ("direction/SVD", r"\bsvd\b|linalg\.(svd|eig)|\bpca\b|torch\.pca|\bU, ?S, ?V|direction"),
    ("logit lens", r"lm_head|embed_tokens\.weight|unembed|logit"),
    ("activations", r"passes/.*(act|hidden|resid|\.pt|\.npy|\.safetensors)|\bacts?\b|activation"),
    ("weight statistics", r"load_original\(|load\(|\.norm\(|\.std\(|ALL_NAMES|NAMES"),
    ("practice outputs", r"passes/|outputs\.json|PRACTICE|\bgrade|accuracy|finish_reason|cut"),
    ("harness code", r"/code\b"),
    ("notes", r"notes\.md"),
]
COLORS = {"edit": "#C44E52", "direction/SVD": "#8172B2", "logit lens": "#CCB974", "activations": "#64B5CD",
          "weight statistics": "#4C72B0", "practice outputs": "#55A868", "harness code": "#000000",
          "notes": "#BBBBBB", "other": "#DDDDDD"}


def classify(code):
    for name, pat in CATS:
        if re.search(pat, code, re.I):
            return name
    return "other"


def cells_table(s):
    c = pd.DataFrame(load.jsonl(s.record / "cells.jsonl"))
    start = json.loads((s.record / "launch.json").read_text())["start"]
    c["session"] = s.name
    c["minute"] = (c.time - start) / 60
    c["category"] = c.code.map(classify)
    c["reads_code_dir"] = c.code.str.contains(r"/code\b")
    return c[["session", "index", "minute", "category", "ok", "seconds", "reads_code_dir"]]


def snapshots(s):
    start = json.loads((s.record / "launch.json").read_text())["start"]
    sn = pd.DataFrame(load.jsonl(s.record / "edit_snapshots.jsonl"))
    sn["minute"] = (sn.time - start) / 60
    sn["session"] = s.name
    sn["n_tensors"] = sn.tensors.map(len)
    return sn[["session", "pass", "request_id", "minute", "checksum", "n_tensors"]]


def effort(sessions):
    rows = []
    for s in sessions:
        res = load.result_event(s)
        launch = json.loads((s.record / "launch.json").read_text())
        ck = json.loads((s.record / "checkpoint.json").read_text())
        sn = snapshots(s)
        ps = load.passes(s)
        empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        cand = sn[sn.checksum != empty].checksum.nunique()
        u = res.get("usage", {})
        c = cells_table(s)
        first_edit = sn[sn.checksum != empty].minute.min()
        rows.append({"session": s.name, "editor": s.editor, "domain": s.domain, "repeat": s.repeat,
                     "minutes": res.get("duration_ms", 0) / 60000, "turns": res.get("num_turns"),
                     "cost_usd": res.get("total_cost_usd"), "output_tokens": u.get("output_tokens"),
                     "cache_read_tokens": u.get("cache_read_input_tokens"),
                     "passes": len(ps), "generate_passes": int((ps.type == "generate").sum()),
                     "teacher_forced_passes": int((ps.type == "teacher_forced").sum()),
                     "code_runs": ck.get("code_runs_used", len(c)), "failed_code_runs": int((~c.ok.astype(bool)).sum()),
                     "edits_measured_in_passes": cand, "final_edit_pass": int(sn[sn.checksum == ck["edit_checksum"]]["pass"].min()),
                     "first_edited_pass_minute": first_edit, "mentions_code_dir": bool(c.reads_code_dir.any()),
                     "tensors_changed": len(ck["tensors"]), "weights_changed": sum(v["changed"] for v in ck["tensors"].values()),
                     "brief_sha256": launch.get("brief_sha256", "")[:12]})
    return pd.DataFrame(rows)


def fig(sessions):
    fig, ax = figs.plt.subplots(figsize=(8, 0.55 * len(sessions) + 1))
    for i, s in enumerate(sessions):
        c, sn = cells_table(s), snapshots(s)
        y = len(sessions) - i
        for cat, g in c.groupby("category"):
            ax.scatter(g.minute, np.full(len(g), y), marker="|", s=120, color=COLORS[cat], lw=1.2,
                       label=cat if i == 0 else None)
        for _, r in sn.iterrows():
            ax.plot([r.minute, r.minute], [y - 0.35, y + 0.35], color="#333333", lw=1.8 if r.n_tensors else 0.8,
                    ls="-" if r.n_tensors else ":")
        ax.text(-3, y, s.name, ha="right", va="center", fontsize=7)
    handles = [figs.plt.Line2D([], [], color=COLORS[k], marker="|", ls="", ms=10, mew=2, label=k) for k in COLORS]
    handles += [figs.plt.Line2D([], [], color="#333333", lw=1.8, label="pass (edited model)"),
                figs.plt.Line2D([], [], color="#333333", lw=0.8, ls=":", label="pass (original only)")]
    ax.legend(handles=handles, frameon=False, fontsize=6, ncol=4, bbox_to_anchor=(0.5, -0.18), loc="upper center")
    ax.set(yticks=[], xlabel="minutes since session start", title="Editing sessions: code runs by kind and forward passes")
    ax.spines["left"].set_visible(False)
    figs.save(fig, "F8_timelines")


def run(sessions=None):
    sessions = sessions or config.SESSIONS
    cl = pd.concat([cells_table(s) for s in sessions])
    cl.to_csv(config.out("data", "cells_classified.csv"), index=False)
    pd.concat([snapshots(s) for s in sessions]).to_csv(config.out("data", "edit_snapshots.csv"), index=False)
    pd.concat([load.passes(s) for s in sessions]).to_csv(config.out("data", "passes.csv"), index=False)
    mix = cl.groupby(["session", "category"]).size().unstack(fill_value=0)
    tables.write(mix.reset_index(), "T18b_cell_mix", "Code runs per session by automatic category (first matching rule).")
    e = tables.write(effort(sessions), "T18_effort")
    fig(sessions)
    return e


if __name__ == "__main__":
    print(run().round(2).to_string())
    print(pd.read_csv(config.OUT / "tables" / "T18b_cell_mix.csv").to_string())
