"""Compare a historical FG shape plus current alpha with a recent-only curve."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

from scripts.train_fg_league_curve import (
    apply_distance_tapered_offset, era_alpha_weight, fit_weighted_logit_offset,
)
from src.field_goal_model.data import load_field_goal_frame_from_sqlite


MAX_SUPPORTED_DISTANCE = 57


def spline_model() -> Pipeline:
    return Pipeline([
        ("spline", SplineTransformer(
            n_knots=7, degree=3, knots="quantile", extrapolation="linear",
            include_bias=False,
        )),
        ("model", LogisticRegression(C=10, max_iter=2_000)),
    ])


def metrics(frame: pd.DataFrame, probability: np.ndarray) -> dict:
    target = frame["made"].to_numpy()
    return {
        "rows": len(frame),
        "make_rate": float(target.mean()),
        "mean_probability": float(probability.mean()),
        "log_loss": float(log_loss(target, np.clip(probability, 1e-12, 1 - 1e-12))),
        "brier": float(np.mean((probability - target) ** 2)),
    }


def fit(model: Pipeline, frame: pd.DataFrame) -> Pipeline:
    return model.fit(frame[["kick_distance"]], frame["made"])


def predictions(model: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame[["kick_distance"]])[:, 1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/fg_recent_curve_comparison.json"))
    parser.add_argument("--plot", type=Path, default=Path("reports/fg_recent_curve_comparison.png"))
    return parser.parse_args()


def main():
    args = parse_args()
    frame = load_field_goal_frame_from_sqlite(args.database)
    frame = frame.loc[frame["kick_distance"].le(MAX_SUPPORTED_DISTANCE)].copy()
    season_2024 = frame.loc[frame["season"].eq(2024)].copy()
    season_2025 = frame.loc[frame["season"].eq(2025)].copy()

    # Honest comparison: both approaches learn their current-era information
    # from 2024 and are evaluated untouched on 2025.
    historical_eval = fit(spline_model(), frame.loc[frame["season"].le(2023)])
    p24_historical = predictions(historical_eval, season_2024)
    alpha_2024 = fit_weighted_logit_offset(
        season_2024["made"].to_numpy(), p24_historical,
        era_alpha_weight(season_2024["kick_distance"].to_numpy()),
    )
    p25_historical_alpha = apply_distance_tapered_offset(
        predictions(historical_eval, season_2025), alpha_2024,
        season_2025["kick_distance"].to_numpy(),
    )
    recent_eval = fit(spline_model(), season_2024)
    p25_recent = predictions(recent_eval, season_2025)

    # Production candidates using all information requested by the user.
    historical_final = fit(spline_model(), frame.loc[frame["season"].le(2023)])
    alpha_2025 = fit_weighted_logit_offset(
        season_2025["made"].to_numpy(), predictions(historical_final, season_2025),
        era_alpha_weight(season_2025["kick_distance"].to_numpy()),
    )
    recent_final = fit(spline_model(), frame.loc[frame["season"].isin([2024, 2025])])
    grid = pd.DataFrame({"kick_distance": np.arange(18, MAX_SUPPORTED_DISTANCE + 1)})
    historical_final_curve = apply_distance_tapered_offset(
        predictions(historical_final, grid), alpha_2025,
        grid["kick_distance"].to_numpy(),
    )
    recent_final_curve = predictions(recent_final, grid)

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "distance_cap": MAX_SUPPORTED_DISTANCE,
        "architecture": "spline logistic, 7 knots, degree 3, C=10",
        "era_alpha_weight": "1 through 50 yards; (60-distance)/10 for 51-57",
        "honest_2025_test": {
            "historical_shape_plus_2024_alpha": {
                "alpha": alpha_2024,
                **metrics(season_2025, p25_historical_alpha),
            },
            "curve_trained_on_2024_only": metrics(season_2025, p25_recent),
        },
        "final_fitted_candidates": {
            "historical_shape_plus_2025_alpha": {
                "alpha": alpha_2025,
                "curve": dict(zip(grid["kick_distance"].astype(str), historical_final_curve)),
            },
            "curve_trained_on_2024_2025": {
                "curve": dict(zip(grid["kick_distance"].astype(str), recent_final_curve)),
            },
        },
        "important_note": (
            "The final fitted candidates use 2025 and cannot be compared using "
            "in-sample 2025 scores; use honest_2025_test for model selection."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.plot(grid["kick_distance"], historical_final_curve, lw=2.5,
            label="Historical shape + 2025 alpha", color="#16a34a")
    ax.plot(grid["kick_distance"], recent_final_curve, lw=2.5,
            label="Curve fit on 2024–2025", color="#7c3aed")
    ax.set(xlabel="Kick distance (yards)", ylabel="Make probability",
           title="League field-goal curve comparison (57-yard cap)",
           xlim=(18, MAX_SUPPORTED_DISTANCE), ylim=(0.45, 1.01))
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=180, bbox_inches="tight")
    print(json.dumps(report["honest_2025_test"], indent=2))


if __name__ == "__main__":
    main()
