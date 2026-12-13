# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.9,<4"]
# ///
"""Optional figure for the published report. Run with uv run scripts/plot.py."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


COLORS = {"Normal · active": "#23558D", "Normal · flat": "#DFE7EF",
          "Recovery · active": "#CB541C", "Recovery · flat": "#F9DAC5"}


def group_counts(row, size):
    """Counts per batch, sorted by status rather than task identity."""
    flat = row["degenerate_groups"]
    recovery = row.get("recovery/groups", 0)
    recovery_flat = row.get("recovery/degenerate_groups", 0)
    normal_flat = flat - recovery_flat
    values = [size - recovery - normal_flat, normal_flat, recovery - recovery_flat, recovery_flat]
    if min(values) < 0 or sum(values) != size:
        raise ValueError("Inconsistent group counts")
    return values


def plot(directory):
    config = json.loads((directory / "summary.json").read_text("utf-8"))["protocol"]
    size = config["training"]["groups_per_batch"]
    rows = [json.loads(s) for s in (directory / "training.jsonl").read_text("utf-8").splitlines()]
    max_batch = max(r["batch"] for r in rows)
    navy = "#132C46"
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.7), facecolor="white")
    fig.subplots_adjust(left=.045, right=.955, top=.74, bottom=.135, hspace=.92)
    fig.text(.045, .902, "Which groups contributed to training?", size=20, weight="bold", color=navy)
    fig.text(.045, .841, "Each column is one sampled batch. Each tile is one group. "
             "Flat groups had equal rewards across branches.", size=11, color="#41556C")
    for ax, (policy, title) in zip(axes, [("grpo", "GRPO"), ("recovery", "GRPO + recovery")]):
        data = [r for r in rows if r["policy"] == policy]
        active = 0
        for row in data:
            counts = group_counts(row, size)
            active += counts[0] + counts[2]
            y = 0
            for color, count in zip(COLORS.values(), counts, strict=True):
                for _ in range(count):
                    ax.add_patch(Rectangle((row["batch"] - .445, y + .06), .89, .88,
                                           facecolor=color, edgecolor="none"))
                    y += 1
        ax.set_title(title, loc="left", fontsize=13, color=navy, weight="bold", pad=7)
        ax.set_title(f"{active}/{len(data) * size} active groups   |   "
                     f"{data[-1]['updates']} updates in {len(data)} batches",
                     loc="right", fontsize=11, color="#41556C", pad=7)
        last = data[-1]["batch"]
        ticks = [data[0]["batch"], *range(5, last + 1, 5)]
        if last - ticks[-1] >= 2:
            ticks.append(last)
        ax.set(xlim=(.5, max_batch + .5), ylim=(0, size), yticks=[], xticks=ticks)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#41556C", labelsize=10)
    fig.legend(handles=[Patch(facecolor=c, label=s) for s, c in COLORS.items()],
               loc="lower center", ncol=4, frameon=False, labelcolor=navy, fontsize=10.5)
    fig.savefig(directory / "groups.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/mvp"))
    plot(parser.parse_args().report)
