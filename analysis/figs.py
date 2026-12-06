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
