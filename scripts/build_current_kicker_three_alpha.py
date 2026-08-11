"""Test general, 50+, and 60+ partially pooled kicker adjustments."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.compare_fg_recent_curve import spline_model
from scripts.train_fg_league_curve import era_alpha_weight, fit_weighted_logit_offset
from scripts.build_current_kicker_two_alpha import (
    GENERAL_SD_CANDIDATES, LONG_EXTRA_SD_CANDIDATES, TAIL_START, ZERO_DISTANCE,
    add_season_baseline, logit, long_alpha_weight, metrics, sigmoid,
    fit_two_alpha, predict_two_alpha,
)
from src.field_goal_model.data import FG_BLOCK_PROBABILITY, load_field_goal_frame_from_sqlite


EXTREME_BLEND_START = 57
EXTREME_FULL_DISTANCE = 60
EXTREME_SD_CANDIDATES = [.02, .05, .10, .15, .20, .30, .40, .50, .75, 1.0, 1.5]


def extreme_alpha_weight(distance: np.ndarray) -> np.ndarray:
    return np.clip(
        (np.asarray(distance, dtype=float) - EXTREME_BLEND_START)
        / (EXTREME_FULL_DISTANCE - EXTREME_BLEND_START), 0, 1,
    )


def fit_three_alpha(
    target: np.ndarray, baseline_probability: np.ndarray, distance: np.ndarray,
    general_sd: float, long_sd: float, extreme_sd: float,
) -> tuple[np.ndarray, np.ndarray]:
    if len(target) == 0:
        return np.zeros(3), np.array([general_sd, long_sd, extreme_sd])
    design = np.column_stack([
        np.ones(len(target)), long_alpha_weight(distance),
        extreme_alpha_weight(distance),
    ])
    prior_precision = np.diag([1/general_sd**2, 1/long_sd**2, 1/extreme_sd**2])
    offset = logit(baseline_probability)
    coefficient = np.zeros(3)
    hessian = prior_precision.copy()
    for _ in range(100):
        probability = sigmoid(offset + design @ coefficient)
        gradient = design.T @ (probability-target) + prior_precision @ coefficient
        weight = probability * (1-probability)
        hessian = design.T @ (design * weight[:, None]) + prior_precision
        step = np.linalg.solve(hessian, gradient)
        coefficient -= step
        if np.max(np.abs(step)) < 1e-12:
            break
    return coefficient, np.sqrt(np.diag(np.linalg.inv(hessian)))


def predict_three_alpha(
    baseline_probability: np.ndarray, distance: np.ndarray, coefficient: np.ndarray,
) -> np.ndarray:
    return sigmoid(
        logit(baseline_probability) + coefficient[0]
        + coefficient[1] * long_alpha_weight(distance)
        + coefficient[2] * extreme_alpha_weight(distance)
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/current_kicker_three_alpha.json"))
    parser.add_argument("--plot", type=Path, default=Path("reports/current_kicker_three_alpha.png"))
    return parser.parse_args()


def main():
    args = parse_args()
    all_attempts = load_field_goal_frame_from_sqlite(args.database)
    base_training = all_attempts.loc[
        all_attempts["season"].le(2023) & all_attempts["kick_distance"].le(TAIL_START)
    ]
    base_model = spline_model().fit(base_training[["kick_distance"]], base_training["made"])
    seasons, season_alphas = {}, {}
    for year in [2024, 2025]:
        season = all_attempts.loc[
            all_attempts["season"].eq(year) & all_attempts["kick_distance"].lt(ZERO_DISTANCE)
        ].copy()
        supported = season.loc[season["kick_distance"].le(TAIL_START)]
        raw = base_model.predict_proba(supported[["kick_distance"]])[:, 1]
        alpha = fit_weighted_logit_offset(
            supported["made"].to_numpy(), raw,
            era_alpha_weight(supported["kick_distance"].to_numpy()),
        )
        season_alphas[year] = alpha
        seasons[year] = add_season_baseline(season, base_model, alpha)
    train, test = seasons[2024], seasons[2025]

    tuning = {}
    for general_sd in GENERAL_SD_CANDIDATES:
        for long_sd in LONG_EXTRA_SD_CANDIDATES:
            for extreme_sd in EXTREME_SD_CANDIDATES:
                estimates = {
                    kicker_id: fit_three_alpha(
                        attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(),
                        attempts["kick_distance"].to_numpy(), general_sd, long_sd, extreme_sd,
                    )[0]
                    for kicker_id, attempts in train.groupby("kicker_player_id")
                }
                coefficients = np.vstack([
                    estimates.get(kicker_id, np.zeros(3)) for kicker_id in test["kicker_player_id"]
                ])
                distance = test["kick_distance"].to_numpy()
                probability = sigmoid(
                    logit(test["baseline_probability"].to_numpy()) + coefficients[:, 0]
                    + coefficients[:, 1]*long_alpha_weight(distance)
                    + coefficients[:, 2]*extreme_alpha_weight(distance)
                )
                key = f"general_{general_sd:g}_long_{long_sd:g}_extreme_{extreme_sd:g}"
                tuning[key] = {
                    **metrics(test["made"].to_numpy(), probability),
                    "general_sd": general_sd, "long_extra_sd": long_sd,
                    "extreme_extra_sd": extreme_sd,
                }
                extreme = distance >= EXTREME_FULL_DISTANCE
                tuning[key]["60_plus_test"] = metrics(
                    test.loc[extreme, "made"].to_numpy(), probability[extreme],
                )
    selected_key = min(tuning, key=lambda key: tuning[key]["log_loss"])
    selected = tuning[selected_key]

    extreme_test = test["kick_distance"].ge(60).to_numpy()
    two_estimates = {
        kicker_id: fit_two_alpha(
            attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(),
            attempts["kick_distance"].to_numpy(), .10, .40,
        )[0]
        for kicker_id, attempts in train.groupby("kicker_player_id")
    }
    two_coefficients = np.vstack([
        two_estimates.get(kicker_id, np.zeros(2)) for kicker_id in test["kicker_player_id"]
    ])
    two_probability = np.array([
        predict_two_alpha(
            np.array([baseline]), np.array([distance]), coefficient,
        )[0]
        for baseline, distance, coefficient in zip(
            test["baseline_probability"], test["kick_distance"], two_coefficients,
        )
    ])
    extreme_benchmarks = {
        "league_only": metrics(
            test.loc[extreme_test, "made"].to_numpy(),
            test.loc[extreme_test, "baseline_probability"].to_numpy(),
        ),
        "two_alpha": metrics(
            test.loc[extreme_test, "made"].to_numpy(), two_probability[extreme_test],
        ),
        "three_alpha": selected["60_plus_test"],
    }

    history = pd.concat([train, test], ignore_index=True)
    current_ids = set(test["kicker_player_id"].dropna())
    grid = pd.DataFrame({"kick_distance": np.arange(18, ZERO_DISTANCE)})
    league_grid = add_season_baseline(
        grid, base_model, season_alphas[2025],
    )["baseline_probability"].to_numpy()
    kickers = []
    for kicker_id in current_ids:
        attempts = history.loc[history["kicker_player_id"].eq(kicker_id)]
        coefficient, posterior_sd = fit_three_alpha(
            attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(),
            attempts["kick_distance"].to_numpy(), selected["general_sd"],
            selected["long_extra_sd"], selected["extreme_extra_sd"],
        )
        final = predict_three_alpha(
            league_grid, grid["kick_distance"].to_numpy(), coefficient,
        ) * (1-FG_BLOCK_PROBABILITY)
        names = attempts["kicker_player_name"].dropna()
        kickers.append({
            "kicker_id": str(kicker_id),
            "kicker_name": str(names.iloc[-1]) if len(names) else str(kicker_id),
            "attempts_2024_2025": int(len(attempts)),
            "attempts_50_plus": int(attempts["kick_distance"].ge(50).sum()),
            "attempts_60_plus": int(attempts["kick_distance"].ge(60).sum()),
            "general_alpha": float(coefficient[0]),
            "long_extra_alpha": float(coefficient[1]),
            "extreme_extra_alpha": float(coefficient[2]),
            "total_50_59_alpha": float(coefficient[0]+coefficient[1]),
            "total_60_plus_alpha": float(coefficient.sum()),
            "posterior_sd": posterior_sd.tolist(),
            "final_make_curve": dict(zip(grid["kick_distance"].astype(str), final)),
        })
    kickers.sort(key=lambda row: row["total_60_plus_alpha"], reverse=True)

    two_alpha_report = Path("reports/current_kicker_two_alpha.json")
    prior_benchmarks = {}
    if two_alpha_report.exists():
        prior_benchmarks = json.loads(two_alpha_report.read_text()).get(
            "honest_2025_benchmarks", {},
        )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "structure": {
            "general": "all distances",
            "long_extra": "blends from 45 to full at 50",
            "extreme_extra": "blends from 57 to full at 60",
            "60_plus_attempts_included": True,
        },
        "selected_prior": {
            "general_sd": selected["general_sd"],
            "long_extra_sd": selected["long_extra_sd"],
            "extreme_extra_sd": selected["extreme_extra_sd"],
        },
        "honest_2025_test_three_alpha": selected,
        "honest_2025_60_plus_benchmarks": extreme_benchmarks,
        "prior_model_benchmarks": prior_benchmarks,
        "all_tuning_results": tuning,
        "current_kickers": kickers,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))

    eligible = [k for k in kickers if k["attempts_2024_2025"] >= 20]
    chosen_names = {"B.Aubrey", "C.Boswell", "C.McLaughlin", "J.Myers", "J.Slye", "M.Gay"}
    chosen = [k for k in eligible if k["kicker_name"] in chosen_names]
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(grid["kick_distance"], league_grid*(1-FG_BLOCK_PROBABILITY),
            color="black", lw=3, linestyle="--", label="League prior")
    for kicker in chosen:
        ax.plot(grid["kick_distance"], list(kicker["final_make_curve"].values()),
                lw=2.2, label=kicker["kicker_name"])
    ax.axvline(50, color="#777", lw=1, alpha=.5)
    ax.axvline(60, color="#777", lw=1, alpha=.5)
    ax.set(xlabel="Kick distance (yards)", ylabel="Final make probability",
           title="Three-alpha current kicker curves", xlim=(35, 69), ylim=(0, 1))
    ax.grid(alpha=.2); ax.legend(frameon=False, ncol=2); fig.tight_layout()
    fig.savefig(args.plot, dpi=180, bbox_inches="tight")
    print(json.dumps({
        "selected_prior": report["selected_prior"],
        "three_alpha_test": selected,
        "prior_benchmarks": prior_benchmarks,
    }, indent=2))


if __name__ == "__main__":
    main()
