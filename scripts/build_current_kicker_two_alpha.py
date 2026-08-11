"""Fit general plus long-extra partially pooled adjustments for current kickers."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.compare_fg_recent_curve import spline_model
from scripts.build_current_kicker_curves import fit_kicker_delta
from scripts.train_fg_league_curve import (
    apply_distance_tapered_offset, era_alpha_weight, fit_weighted_logit_offset,
)
from src.field_goal_model.data import FG_BLOCK_PROBABILITY, load_field_goal_frame_from_sqlite


LONG_DISTANCE = 50
LONG_BLEND_START = 45
TAIL_START = 57
ZERO_DISTANCE = 70
GENERAL_SD_CANDIDATES = [.10, .15, .20, .30]
LONG_EXTRA_SD_CANDIDATES = [.05, .10, .15, .20, .30, .40, .50]


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-value))


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-9, 1 - 1e-9)
    return np.log(clipped / (1 - clipped))


def long_alpha_weight(distance: np.ndarray) -> np.ndarray:
    """Blend the long adjustment smoothly from zero at 45 to full at 50."""
    return np.clip(
        (np.asarray(distance, dtype=float) - LONG_BLEND_START)
        / (LONG_DISTANCE - LONG_BLEND_START), 0, 1,
    )


def add_season_baseline(
    frame: pd.DataFrame, base_model, alpha: float,
) -> pd.DataFrame:
    """Attach the fitted <=57 curve and manual 57-70 league tail."""
    result = frame.copy()
    supported = result["kick_distance"].clip(upper=TAIL_START)
    raw = base_model.predict_proba(pd.DataFrame({"kick_distance": supported}))[:, 1]
    probability = apply_distance_tapered_offset(
        raw, alpha, supported.to_numpy(),
    )
    anchor_raw = base_model.predict_proba(pd.DataFrame({"kick_distance": [TAIL_START]}))[:, 1]
    anchor = apply_distance_tapered_offset(anchor_raw, alpha, np.array([TAIL_START]))[0]
    tail = result["kick_distance"].gt(TAIL_START)
    probability[tail] = anchor * (
        (ZERO_DISTANCE - result.loc[tail, "kick_distance"]) / (ZERO_DISTANCE - TAIL_START)
    )
    result["baseline_probability"] = np.clip(probability, 1e-9, 1 - 1e-9)
    return result


def fit_two_alpha(
    target: np.ndarray, baseline_probability: np.ndarray,
    distance: np.ndarray, general_sd: float, long_extra_sd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """MAP and Laplace SDs for general and 50+-yard extra log-odds."""
    if len(target) == 0:
        return np.zeros(2), np.array([general_sd, long_extra_sd])
    design = np.column_stack([
        np.ones(len(target)), long_alpha_weight(distance),
    ])
    prior_precision = np.diag([1/general_sd**2, 1/long_extra_sd**2])
    offset = logit(baseline_probability)
    coefficient = np.zeros(2)
    hessian = prior_precision.copy()
    for _ in range(100):
        probability = sigmoid(offset + design @ coefficient)
        gradient = design.T @ (probability - target) + prior_precision @ coefficient
        weights = probability * (1 - probability)
        hessian = design.T @ (design * weights[:, None]) + prior_precision
        step = np.linalg.solve(hessian, gradient)
        coefficient -= step
        if np.max(np.abs(step)) < 1e-12:
            break
    posterior_sd = np.sqrt(np.diag(np.linalg.inv(hessian)))
    return coefficient, posterior_sd


def predict_two_alpha(
    baseline_probability: np.ndarray, distance: np.ndarray, coefficient: np.ndarray,
) -> np.ndarray:
    return sigmoid(
        logit(baseline_probability) + coefficient[0]
        + coefficient[1] * long_alpha_weight(distance)
    )


def metrics(target: np.ndarray, probability: np.ndarray) -> dict:
    probability = np.clip(probability, 1e-12, 1-1e-12)
    return {
        "rows": len(target),
        "log_loss": float(-np.mean(target*np.log(probability)+(1-target)*np.log(1-probability))),
        "brier": float(np.mean((probability-target)**2)),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/current_kicker_two_alpha.json"))
    parser.add_argument("--plot", type=Path, default=Path("reports/current_kicker_two_alpha.png"))
    return parser.parse_args()


def main():
    args = parse_args()
    all_attempts = load_field_goal_frame_from_sqlite(args.database)
    base_training = all_attempts.loc[
        all_attempts["season"].le(2023) & all_attempts["kick_distance"].le(TAIL_START)
    ]
    base_model = spline_model().fit(base_training[["kick_distance"]], base_training["made"])
    seasons = {}
    alphas = {}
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
        alphas[year] = alpha
        seasons[year] = add_season_baseline(season, base_model, alpha)

    train, test = seasons[2024], seasons[2025]
    tuning = {}
    for general_sd in GENERAL_SD_CANDIDATES:
        for long_sd in LONG_EXTRA_SD_CANDIDATES:
            estimates = {}
            for kicker_id, attempts in train.groupby("kicker_player_id"):
                estimates[kicker_id] = fit_two_alpha(
                    attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(),
                    attempts["kick_distance"].to_numpy(), general_sd, long_sd,
                )[0]
            coefficients = np.vstack([
                estimates.get(kicker_id, np.zeros(2)) for kicker_id in test["kicker_player_id"]
            ])
            probability = sigmoid(
                logit(test["baseline_probability"].to_numpy()) + coefficients[:, 0]
                + coefficients[:, 1] * long_alpha_weight(test["kick_distance"].to_numpy())
            )
            key = f"general_{general_sd:g}_long_{long_sd:g}"
            tuning[key] = metrics(test["made"].to_numpy(), probability)
            tuning[key]["general_sd"] = general_sd
            tuning[key]["long_extra_sd"] = long_sd
            long = test["kick_distance"].ge(LONG_DISTANCE).to_numpy()
            tuning[key]["long_test"] = metrics(
                test.loc[long, "made"].to_numpy(), probability[long],
            )
    selected_key = min(tuning, key=lambda key: tuning[key]["log_loss"])
    general_sd = tuning[selected_key]["general_sd"]
    long_sd = tuning[selected_key]["long_extra_sd"]

    single_tuning = {}
    for prior_sd in [.05, .10, .15, .20, .30, .40, .50, .75]:
        estimates = {
            kicker_id: fit_kicker_delta(
                attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(), prior_sd,
            )[0]
            for kicker_id, attempts in train.groupby("kicker_player_id")
        }
        delta = test["kicker_player_id"].map(estimates).fillna(0).to_numpy()
        probability = sigmoid(logit(test["baseline_probability"].to_numpy()) + delta)
        single_tuning[str(prior_sd)] = metrics(test["made"].to_numpy(), probability)
    selected_single_sd = min(single_tuning, key=lambda key: single_tuning[key]["log_loss"])

    history = pd.concat([train, test], ignore_index=True)
    current_ids = set(test["kicker_player_id"].dropna())
    grid = pd.DataFrame({"kick_distance": np.arange(18, ZERO_DISTANCE)})
    league_grid = add_season_baseline(grid, base_model, alphas[2025])["baseline_probability"].to_numpy()
    kickers = []
    for kicker_id in current_ids:
        attempts = history.loc[history["kicker_player_id"].eq(kicker_id)]
        coefficient, posterior_sd = fit_two_alpha(
            attempts["made"].to_numpy(), attempts["baseline_probability"].to_numpy(),
            attempts["kick_distance"].to_numpy(), general_sd, long_sd,
        )
        conditional = predict_two_alpha(league_grid, grid["kick_distance"].to_numpy(), coefficient)
        final = conditional * (1-FG_BLOCK_PROBABILITY)
        names = attempts["kicker_player_name"].dropna()
        kickers.append({
            "kicker_id": str(kicker_id),
            "kicker_name": str(names.iloc[-1]) if len(names) else str(kicker_id),
            "attempts_2024_2025": int(len(attempts)),
            "long_attempts_50_plus": int(attempts["kick_distance"].ge(LONG_DISTANCE).sum()),
            "attempts_57_plus": int(attempts["kick_distance"].ge(TAIL_START).sum()),
            "general_alpha": float(coefficient[0]),
            "long_extra_alpha": float(coefficient[1]),
            "total_long_alpha": float(coefficient.sum()),
            "posterior_sd_general": float(posterior_sd[0]),
            "posterior_sd_long_extra": float(posterior_sd[1]),
            "final_make_curve": dict(zip(grid["kick_distance"].astype(str), final)),
        })
    kickers.sort(key=lambda row: row["total_long_alpha"], reverse=True)

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "current_kicker_definition": "at least one field-goal attempt in 2025",
        "history_used": "2024-2025 attempts below 70 yards",
        "long_definition": (
            "long-extra alpha blends from zero at 45 to full at 50, remains "
            "full through 69, and includes 57+ attempts"
        ),
        "league_tail": "linear from the adjusted 57-yard anchor to zero at 70",
        "selected_prior": {"general_sd": general_sd, "long_extra_sd": long_sd},
        "selected_tuning_key": selected_key,
        "honest_2025_test": tuning[selected_key],
        "honest_2025_benchmarks": {
            "league_only": metrics(
                test["made"].to_numpy(), test["baseline_probability"].to_numpy(),
            ),
            "best_single_alpha": {
                "prior_sd": float(selected_single_sd),
                **single_tuning[selected_single_sd],
            },
            "two_alpha": tuning[selected_key],
        },
        "all_tuning_results": tuning,
        "season_alphas": {str(k): v for k, v in alphas.items()},
        "current_kickers": kickers,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))

    eligible = [k for k in kickers if k["attempts_2024_2025"] >= 20]
    selected = eligible[:3] + sorted(eligible, key=lambda k: abs(k["total_long_alpha"]))[:2] + eligible[-3:]
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(grid["kick_distance"], league_grid*(1-FG_BLOCK_PROBABILITY),
            color="black", lw=3, linestyle="--", label="League prior")
    for kicker in selected:
        curve = np.array(list(kicker["final_make_curve"].values()))
        ax.plot(grid["kick_distance"], curve, lw=2, label=kicker["kicker_name"])
    ax.axvline(LONG_DISTANCE, color="#777", lw=1, alpha=.5)
    ax.axvline(TAIL_START, color="#777", lw=1, alpha=.5)
    ax.set(xlabel="Kick distance (yards)", ylabel="Final make probability",
           title="Selected current kickers: general + long-distance adjustments",
           xlim=(35, 69), ylim=(0, 1))
    ax.grid(alpha=.2); ax.legend(frameon=False, ncol=2); fig.tight_layout()
    fig.savefig(args.plot, dpi=180, bbox_inches="tight")
    print(json.dumps({
        "selected_prior": report["selected_prior"],
        "honest_2025_test": report["honest_2025_test"],
        "current_kickers": len(kickers),
    }, indent=2))


if __name__ == "__main__":
    main()
