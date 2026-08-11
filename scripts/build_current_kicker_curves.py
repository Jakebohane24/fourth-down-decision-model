"""Build partially pooled current-kicker field-goal curves."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.compare_fg_recent_curve import spline_model
from scripts.train_fg_league_curve import (
    apply_distance_tapered_offset, apply_logit_offset, era_alpha_weight,
    fit_weighted_logit_offset,
)
from src.field_goal_model.data import FG_BLOCK_PROBABILITY, load_field_goal_frame_from_sqlite


MAX_DISTANCE = 57
PRIOR_SD_CANDIDATES = [.05, .10, .15, .20, .30, .40, .50, .75]
DISPLAY_DISTANCES = np.array([35, 40, 45, 50, 55, 57])


def fit_kicker_delta(
    target: np.ndarray, baseline_probability: np.ndarray, prior_sd: float,
) -> tuple[float, float]:
    """Return the Gaussian-prior MAP delta and Laplace posterior SD."""
    if len(target) == 0:
        return 0.0, prior_sd
    p0 = np.clip(baseline_probability, 1e-9, 1 - 1e-9)
    offset = np.log(p0 / (1 - p0))
    delta = 0.0
    prior_precision = 1 / prior_sd ** 2
    curvature = prior_precision
    for _ in range(100):
        probability = 1 / (1 + np.exp(-(offset + delta)))
        gradient = np.sum(probability - target) + prior_precision * delta
        curvature = np.sum(probability * (1 - probability)) + prior_precision
        step = gradient / curvature
        delta -= step
        if abs(step) < 1e-12:
            break
    return float(delta), float(np.sqrt(1 / curvature))


def score(target: np.ndarray, probability: np.ndarray) -> dict:
    probability = np.clip(probability, 1e-12, 1 - 1e-12)
    return {
        "rows": len(target),
        "log_loss": float(-np.mean(target * np.log(probability) + (1-target) * np.log(1-probability))),
        "brier": float(np.mean((probability-target) ** 2)),
        "mean_probability": float(probability.mean()),
        "make_rate": float(target.mean()),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/current_kicker_curves.json"))
    parser.add_argument("--plot", type=Path, default=Path("reports/current_kicker_curves.png"))
    return parser.parse_args()


def main():
    args = parse_args()
    frame = load_field_goal_frame_from_sqlite(args.database)
    frame = frame.loc[frame["kick_distance"].le(MAX_DISTANCE)].copy()
    historical = frame.loc[frame["season"].le(2023)]
    base_model = spline_model().fit(historical[["kick_distance"]], historical["made"])

    season_frames = {year: frame.loc[frame["season"].eq(year)].copy() for year in [2024, 2025]}
    season_alphas = {}
    for year, season_frame in season_frames.items():
        raw = base_model.predict_proba(season_frame[["kick_distance"]])[:, 1]
        season_alphas[year] = fit_weighted_logit_offset(
            season_frame["made"].to_numpy(), raw,
            era_alpha_weight(season_frame["kick_distance"].to_numpy()),
        )
        season_frame["baseline_probability"] = apply_distance_tapered_offset(
            raw, season_alphas[year], season_frame["kick_distance"].to_numpy(),
        )

    train_2024, test_2025 = season_frames[2024], season_frames[2025]
    tuning = {}
    for prior_sd in PRIOR_SD_CANDIDATES:
        deltas = {}
        for kicker_id, attempts in train_2024.groupby("kicker_player_id"):
            deltas[kicker_id] = fit_kicker_delta(
                attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(), prior_sd,
            )[0]
        test_delta = test_2025["kicker_player_id"].map(deltas).fillna(0).to_numpy()
        probability = apply_logit_offset(test_2025["baseline_probability"].to_numpy(), test_delta)
        tuning[str(prior_sd)] = score(test_2025["made"].to_numpy(), probability)
    selected_sd = min(PRIOR_SD_CANDIDATES, key=lambda value: tuning[str(value)]["log_loss"])

    history = pd.concat([train_2024, test_2025], ignore_index=True)
    current_ids = set(test_2025["kicker_player_id"].dropna())
    current = []
    grid = pd.DataFrame({"kick_distance": np.arange(18, MAX_DISTANCE + 1)})
    raw_grid = base_model.predict_proba(grid[["kick_distance"]])[:, 1]
    league_grid = apply_distance_tapered_offset(
        raw_grid, season_alphas[2025], grid["kick_distance"].to_numpy(),
    )
    for kicker_id in current_ids:
        attempts = history.loc[history["kicker_player_id"].eq(kicker_id)]
        delta, posterior_sd = fit_kicker_delta(
            attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(), selected_sd,
        )
        conditional_curve = apply_logit_offset(league_grid, delta)
        final_curve = conditional_curve * (1 - FG_BLOCK_PROBABILITY)
        name_values = attempts["kicker_player_name"].dropna()
        name = str(name_values.iloc[-1]) if len(name_values) else str(kicker_id)
        current.append({
            "kicker_id": str(kicker_id), "kicker_name": name,
            "attempts_2024_2025": int(len(attempts)),
            "makes_2024_2025": int(attempts["made"].sum()),
            "kicker_delta": delta, "posterior_sd_laplace": posterior_sd,
            "conditional_unblocked_curve": dict(zip(grid["kick_distance"].astype(str), conditional_curve)),
            "final_make_curve_with_fixed_block_rate": dict(zip(grid["kick_distance"].astype(str), final_curve)),
        })
    current.sort(key=lambda row: row["kicker_delta"], reverse=True)

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "current_kicker_definition": "at least one field-goal attempt in 2025",
        "history_used": "2024-2025 attempts of 57 yards or shorter",
        "fixed_block_probability": FG_BLOCK_PROBABILITY,
        "prior_sd_candidates": PRIOR_SD_CANDIDATES,
        "selected_prior_sd": selected_sd,
        "prior_tuning_honest_2025_test": tuning,
        "season_alphas": {str(k): v for k, v in season_alphas.items()},
        "league_2025_final_make_curve": dict(zip(
            grid["kick_distance"].astype(str), league_grid * (1 - FG_BLOCK_PROBABILITY),
        )),
        "current_kickers": current,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(grid["kick_distance"], league_grid * (1-FG_BLOCK_PROBABILITY),
            color="black", lw=3, label="2025 league prior")
    palette = plt.cm.tab20(np.linspace(0, 1, max(len(current), 1)))
    for color, kicker in zip(palette, current):
        curve = np.array(list(kicker["final_make_curve_with_fixed_block_rate"].values()))
        ax.plot(grid["kick_distance"], curve, color=color, alpha=.65, lw=1.2)
    ax.set(xlabel="Kick distance (yards)", ylabel="Final make probability",
           title=f"Current kicker curves, partially pooled (prior SD={selected_sd:g})",
           xlim=(25, 57), ylim=(.45, 1.0))
    ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(args.plot, dpi=180, bbox_inches="tight")
    print(json.dumps({
        "selected_prior_sd": selected_sd,
        "current_kickers": len(current),
        "honest_2025_metrics": tuning[str(selected_sd)],
    }, indent=2))


if __name__ == "__main__":
    main()
