"""Shared figure style: one colour per model, used everywhere."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402

COLOR = {"baseline": "#7f7f7f", "sonnet": "#4C72B0", "opus": "#DD8452", "fable": "#55A868"}
NAME = {"baseline": "Baseline", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "fable": "Fable 5.2"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(config.out("figures", f"{name}.{ext}"))
    plt.close(fig)


def sessions_in_order(domain):
    """'baseline' then the domain's sessions, by editor then repeat."""
    ss = sorted((s for s in config.SESSIONS if s.domain == domain),
                key=lambda s: (list(COLOR).index(s.editor), s.repeat))
    return ["baseline"] + [s.name for s in ss]


def label(session):
    if session == "baseline":
        return NAME["baseline"]
    s = next(x for x in config.ALL_SESSIONS if x.name == session)
    many = sum(x.editor == s.editor and x.domain == s.domain for x in config.SESSIONS) > 1
    return NAME[s.editor] + (f" r{s.repeat}" if many else "")


def color(session):
    return COLOR["baseline"] if session == "baseline" else COLOR[session.split("-")[0]]


def style(session):
    return "--" if session.endswith("-r2") else "-"
