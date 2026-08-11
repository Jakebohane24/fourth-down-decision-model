"""Plot natural post-whistle runoff after successful fourth-down conversions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.train_go_conversion_runoff import (
    build_runoff_frame,
    load_next_scrimmage_states,
)
from src.go_model.data import load_go_frame_from_sqlite


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/go_conversion_runoff_distribution.png"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    go = load_go_frame_from_sqlite(args.database, start_season=2022, end_season=2025)
    frame = build_runoff_frame(go, load_next_scrimmage_states(args.database))
    runoff = frame["post_whistle_runoff"].to_numpy()
    stopped = np.mean(runoff <= 3)
    long = np.mean(runoff >= 31)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bins = np.arange(-0.5, 46.5, 1)
    ax.hist(runoff, bins=bins, color="#2563eb", edgecolor="white", linewidth=0.45)
    ax.axvspan(-0.5, 3.5, color="#16a34a", alpha=0.13, label=f"0–3 sec: {stopped:.1%}")
    ax.axvspan(30.5, 45.5, color="#dc2626", alpha=0.10, label=f"31+ sec: {long:.1%}")
    ax.set(
        title=(
            "Post-whistle game-clock runoff after a converted fourth down\n"
            "Non-touchdown conversions, no timeout before next snap; "
            "boundary-censored plays excluded"
        ),
        xlabel="Seconds from whistle to next snap removed from game clock",
        ylabel="Number of plays",
        xlim=(-0.5, 45.5),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    print(f"rows={len(frame)} stopped_0_3={stopped:.6f} long_31_plus={long:.6f}")
    print(frame["post_whistle_runoff"].describe(percentiles=[.1,.25,.5,.75,.9]).to_string())


if __name__ == "__main__":
    main()
