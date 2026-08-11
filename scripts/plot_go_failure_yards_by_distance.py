"""Plot failed fourth-down yardage distributions by yards-to-go group."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


LOWER_TAIL = -15
UPPER_TAIL = 15
GROUPS = [
    ("Fourth-and-2 or less", lambda frame: frame["ydstogo"].le(2)),
    ("Fourth-and-3 to 5", lambda frame: frame["ydstogo"].between(3, 5)),
    ("Fourth-and-6+", lambda frame: frame["ydstogo"].ge(6)),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/go_failure_yards_by_distance.png"),
    )
    return parser.parse_args()


def distribution(yards: pd.Series, order: list[str]) -> pd.Series:
    rounded = yards.round().astype(int)
    labels = rounded.astype(str)
    labels.loc[rounded.lt(LOWER_TAIL)] = f"<{LOWER_TAIL}"
    labels.loc[rounded.gt(UPPER_TAIL)] = f">{UPPER_TAIL}"
    return labels.value_counts().reindex(order, fill_value=0) / len(labels) * 100


def main():
    args = parse_args()
    path = args.database.expanduser().resolve()
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        frame = pd.read_sql_query(
            """
            SELECT ydstogo, yards_gained
            FROM nfl_data_1
            WHERE season BETWEEN 2016 AND 2025
              AND down = 4
              AND play = 1
              AND COALESCE(play_deleted, 0) = 0
              AND COALESCE(aborted_play, 0) = 0
              AND fourth_down_failed = 1
              AND ydstogo IS NOT NULL
              AND yards_gained IS NOT NULL
            """,
            connection,
        )
    finally:
        connection.close()

    order = [
        f"<{LOWER_TAIL}",
        *map(str, range(LOWER_TAIL, UPPER_TAIL + 1)),
        f">{UPPER_TAIL}",
    ]
    colors = [
        "#c35b52" if label.startswith("-") or label.startswith("<") else "#284d72"
        for label in order
    ]
    figure, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True, sharey=True)
    for axis, (title, group_filter) in zip(axes, GROUPS):
        group = frame.loc[group_filter(frame)].copy()
        percentages = distribution(group["yards_gained"], order)
        axis.bar(range(len(order)), percentages, color=colors, width=0.86)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylabel("Share (%)")
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        axis.text(
            0.99,
            0.91,
            (
                f"n = {len(group):,}   "
                f"mean = {group['yards_gained'].mean():.2f}   "
                f"median = {group['yards_gained'].median():.0f}"
            ),
            transform=axis.transAxes,
            ha="right",
            va="top",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#bbbbbb",
            },
        )
    axes[-1].set_xticks(range(len(order)))
    axes[-1].set_xticklabels(order, rotation=45, ha="right")
    axes[-1].set_xlabel("Recorded yards gained")
    figure.suptitle(
        "Yards Gained on Failed Fourth-Down Go Attempts by Distance, 2016–2025",
        fontsize=17,
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
