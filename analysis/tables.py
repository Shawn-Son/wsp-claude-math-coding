"""Write a table as CSV and Markdown."""
import pandas as pd

from . import config


def write(df: pd.DataFrame, name: str, note: str = ""):
    df.to_csv(config.out("tables", f"{name}.csv"), index=False)
    md = df.to_markdown(index=False, floatfmt=".4g") if len(df) else "(empty)"
    config.out("tables", f"{name}.md").write_text((f"{note}\n\n" if note else "") + md + "\n")
    return df
