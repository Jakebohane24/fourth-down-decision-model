"""Select and evaluate a smooth league-average field-goal distance curve."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.field_goal_model.data import (
    FG_BLOCK_PROBABILITY, load_field_goal_frame_from_sqlite,
)


def candidate_models():
    yield "linear_C1", Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1, max_iter=2_000)),
    ]), {"family": "linear_logit", "C": 1.0}
    for knots in [4, 5, 6, 7]:
        for degree in [2, 3]:
            for c_value in [0.1, 1.0, 10.0]:
                name = f"spline_k{knots}_d{degree}_C{c_value:g}"
                model = Pipeline([
                    ("spline", SplineTransformer(
                        n_knots=knots, degree=degree, knots="quantile",
                        extrapolation="linear", include_bias=False,
                    )),
                    ("model", LogisticRegression(C=c_value, max_iter=2_000)),
                ])
                yield name, model, {
                    "family": "spline_logit", "n_knots": knots,
                    "degree": degree, "C": c_value,
                }


def probability_metrics(frame: pd.DataFrame, probability: np.ndarray) -> dict:
    target = frame["made"].to_numpy()
    clipped = np.clip(probability, 1e-12, 1 - 1e-12)
    return {
        "rows": len(frame),
        "make_rate": float(target.mean()),
        "mean_probability": float(probability.mean()),
        "log_loss": float(log_loss(target, clipped)),
        "brier": float(np.mean((probability - target) ** 2)),
    }


def fit_logit_offset(target: np.ndarray, baseline_probability: np.ndarray) -> float:
    """Fit one league-wide log-odds shift with the baseline curve as an offset."""
    clipped = np.clip(baseline_probability, 1e-9, 1 - 1e-9)
    baseline_logit = np.log(clipped / (1 - clipped))
    alpha = 0.0
    for _ in range(100):
        probability = 1 / (1 + np.exp(-(baseline_logit + alpha)))
        gradient = np.sum(probability - target)
        curvature = np.sum(probability * (1 - probability))
        step = gradient / max(curvature, 1e-12)
        alpha -= step
        if abs(step) < 1e-12:
            break
    return float(alpha)


def fit_weighted_logit_offset(
    target: np.ndarray, baseline_probability: np.ndarray, weight: np.ndarray,
) -> float:
    """Fit alpha when each observation receives a known alpha multiplier."""
    clipped = np.clip(baseline_probability, 1e-9, 1 - 1e-9)
    baseline_logit = np.log(clipped / (1 - clipped))
    weight = np.asarray(weight, dtype=float)
    alpha = 0.0
    for _ in range(100):
        probability = 1 / (1 + np.exp(-(baseline_logit + weight * alpha)))
        gradient = np.sum(weight * (probability - target))
        curvature = np.sum(weight ** 2 * probability * (1 - probability))
        step = gradient / max(curvature, 1e-12)
        alpha -= step
        if abs(step) < 1e-12:
            break
    return float(alpha)


def apply_logit_offset(probability: np.ndarray, alpha: float) -> np.ndarray:
    clipped = np.clip(probability, 1e-9, 1 - 1e-9)
    logits = np.log(clipped / (1 - clipped)) + alpha
    return 1 / (1 + np.exp(-logits))


def era_alpha_weight(distance: np.ndarray) -> np.ndarray:
    """Retain the full era shift through 50 yards and taper it through 57."""
    distance = np.asarray(distance, dtype=float)
    return np.where(distance <= 50, 1.0, np.clip((60 - distance) / 10, 0, 1))


def apply_distance_tapered_offset(
    probability: np.ndarray, alpha: float, distance: np.ndarray,
) -> np.ndarray:
    return apply_logit_offset(probability, alpha * era_alpha_weight(distance))


def fit_candidate(model, train, evaluation):
    model.fit(train[["kick_distance"]], train["made"])
    probability = model.predict_proba(evaluation[["kick_distance"]])[:, 1]
    return probability_metrics(evaluation, probability)


def plot_curve(model, train, output: Path, current_alpha: float = 0.0):
    grid = pd.DataFrame({"kick_distance": np.arange(18, 71)})
    grid["probability"] = model.predict_proba(grid[["kick_distance"]])[:, 1]
    empirical = train.groupby("kick_distance")["made"].agg(["mean", "size"]).reset_index()
    empirical = empirical.loc[empirical["size"].ge(15)]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.plot(grid["kick_distance"], grid["probability"], color="#dc2626", lw=2.5,
            label="Historical distance curve")
    current_probability = apply_distance_tapered_offset(
        grid["probability"].to_numpy(), current_alpha,
        grid["kick_distance"].to_numpy(),
    )
    ax.plot(grid["kick_distance"], current_probability, color="#16a34a", lw=2.5,
            linestyle="--", label="2025-centered prior curve")
    sizes = np.clip(empirical["size"] / 4, 12, 90)
    ax.scatter(empirical["kick_distance"], empirical["mean"], s=sizes,
               color="#2563eb", alpha=.65, label="Training make rate by distance")
    ax.set(xlabel="Kick distance (yards)", ylabel="Make probability",
           title="League-average unblocked field-goal make curve", ylim=(0, 1.02),
           xlim=(18, 70))
    ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/fg_league_curve.json"))
    parser.add_argument("--plot", type=Path, default=Path("reports/fg_league_curve.png"))
    return parser.parse_args()


def main():
    args = parse_args()
    frame = load_field_goal_frame_from_sqlite(args.database)
    train = frame.loc[frame["season"].le(2022)].copy()
    validation = frame.loc[frame["season"].eq(2023)].copy()
    test = frame.loc[frame["season"].isin([2024, 2025])].copy()
    candidates = {}
    fitted = {}
    for name, model, parameters in candidate_models():
        metrics = fit_candidate(model, train, validation)
        candidates[name] = {"parameters": parameters, "validation": metrics}
        fitted[name] = model
    selected_name = min(candidates, key=lambda name: candidates[name]["validation"]["log_loss"])
    selected = fitted[selected_name]
    test_probability = selected.predict_proba(test[["kick_distance"]])[:, 1]
    season_2025 = frame.loc[frame["season"].eq(2025)].copy()
    season_2025_baseline = selected.predict_proba(season_2025[["kick_distance"]])[:, 1]
    alpha_2025 = fit_weighted_logit_offset(
        season_2025["made"].to_numpy(), season_2025_baseline,
        era_alpha_weight(season_2025["kick_distance"].to_numpy()),
    )
    grid = pd.DataFrame({"kick_distance": np.arange(18, 71)})
    grid_probability = selected.predict_proba(grid[["kick_distance"]])[:, 1]
    current_prior_probability = apply_distance_tapered_offset(
        grid_probability, alpha_2025, grid["kick_distance"].to_numpy(),
    )
    increases = int(np.sum(np.diff(grid_probability) > 1e-6))
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_league_fg_curve",
        "target": "Made conditional on an unblocked field-goal attempt",
        "fixed_block_probability": FG_BLOCK_PROBABILITY,
        "partition_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "selected_model": selected_name,
        "selected_parameters": candidates[selected_name]["parameters"],
        "selected_validation": candidates[selected_name]["validation"],
        "selected_test": probability_metrics(test, test_probability),
        "current_prior": {
            "reference_season": 2025,
            "method": "league-wide logit offset from historical distance curve",
            "distance_weight": "1 through 50 yards; (60-distance)/10 from 51 onward",
            "alpha_prior_mean": alpha_2025,
            "odds_multiplier": float(np.exp(alpha_2025)),
            "reference_season_metrics_before_shift": probability_metrics(
                season_2025, season_2025_baseline,
            ),
            "reference_season_metrics_after_shift": probability_metrics(
                season_2025,
                apply_distance_tapered_offset(
                    season_2025_baseline, alpha_2025,
                    season_2025["kick_distance"].to_numpy(),
                ),
            ),
            "curve": {
                str(int(distance)): float(probability)
                for distance, probability in zip(
                    grid["kick_distance"], current_prior_probability,
                )
            },
            "evaluation_note": (
                "The after-shift 2025 metrics are calibration-fit diagnostics, "
                "not out-of-sample evaluation."
            ),
        },
        "test_by_season": {
            str(int(season)): probability_metrics(
                group,
                selected.predict_proba(group[["kick_distance"]])[:, 1],
            )
            for season, group in test.groupby("season")
        },
        "curve": {
            str(int(distance)): float(probability)
            for distance, probability in zip(grid["kick_distance"], grid_probability)
        },
        "monotonicity_increases_18_to_70": increases,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    plot_curve(selected, train, args.plot, alpha_2025)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
