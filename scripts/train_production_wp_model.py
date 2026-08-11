"""Refit only the selected production win-probability artifact."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from src.production_models import (
    QuarterRoutedWPModel,
    SCORING_STATE_FEATURE,
    SCORE_TIME_INTERACTION_FEATURE,
    scoring_state_index,
)
from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite
from src.wp.training import fit_model, make_logistic_baseline


CONFIGS = {1: ("l1", .3), 2: ("l2", .3), 3: ("l2", 1.0), 4: ("l2", 3.0)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/wp_model.joblib"))
    args = parser.parse_args()

    frame = load_wp_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    frame[SCORING_STATE_FEATURE] = frame["score_differential"].map(scoring_state_index)
    frame[SCORE_TIME_INTERACTION_FEATURE] = (
        frame["game_seconds_remaining"] * frame["score_differential"]
    )
    base_features = [*WP_FEATURES, SCORING_STATE_FEATURE]
    features_by_quarter = {
        quarter: tuple(
            [*base_features, SCORE_TIME_INTERACTION_FEATURE]
            if quarter == 4 else base_features
        )
        for quarter in range(1, 5)
    }
    models = {}
    for quarter, (penalty, c_value) in CONFIGS.items():
        rows = frame.loc[frame["qtr"].eq(quarter)]
        features = list(features_by_quarter[quarter])
        models[quarter] = fit_model(
            make_logistic_baseline(features, C=c_value, penalty=penalty),
            rows,
            features,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        QuarterRoutedWPModel(
            models, tuple(base_features), features_by_quarter=features_by_quarter,
        ),
        args.output,
    )
    print(f"Saved production WP artifact to {args.output}")


if __name__ == "__main__":
    main()
