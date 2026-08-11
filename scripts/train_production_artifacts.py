"""Refit the selected WP, go, and punt models and save deployable artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from scripts.train_go_three_class import THREE_CLASSES
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageLogistic
from src.production_models import (
    HybridGoModel, ProductionPuntModel, QuarterRoutedWPModel,
    SCORING_STATE_FEATURE, scoring_state_index,
    SCORE_TIME_INTERACTION_FEATURE,
)
from src.punt_model.data import PUNT_FEATURES, PUNT_OUTCOME_CLASSES, load_punt_frame_from_sqlite
from src.go_model.training import OneStageBoosted
from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite
from src.wp.training import fit_model, make_logistic_baseline


def make_target(frame):
    original = frame["outcome_class"].copy()
    frame = frame.copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    frame.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    wp = load_wp_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    wp[SCORING_STATE_FEATURE] = wp["score_differential"].map(scoring_state_index)
    wp[SCORE_TIME_INTERACTION_FEATURE] = (
        wp["game_seconds_remaining"] * wp["score_differential"]
    )
    wp_features = [*WP_FEATURES, SCORING_STATE_FEATURE]
    wp_features_by_quarter = {
        q: tuple([*wp_features, SCORE_TIME_INTERACTION_FEATURE] if q == 4 else wp_features)
        for q in range(1, 5)
    }
    configs = {1: ("l1", .3), 2: ("l2", .3), 3: ("l2", 1.0), 4: ("l2", 3.0)}
    wp_models = {}
    for quarter, (penalty, c_value) in configs.items():
        rows = wp.loc[wp["qtr"].eq(quarter)]
        quarter_features = list(wp_features_by_quarter[quarter])
        wp_models[quarter] = fit_model(
            make_logistic_baseline(quarter_features, C=c_value, penalty=penalty),
            rows, quarter_features,
        )
    joblib.dump(
        QuarterRoutedWPModel(
            wp_models, tuple(wp_features), features_by_quarter=wp_features_by_quarter,
        ),
        args.output_dir/"wp_model.joblib",
    )

    go = make_target(load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025))
    go = go.copy()
    go["yardline_100"] = go["yardline_100"].clip(upper=50)
    go["ydstogo_band"] = go["ydstogo"].map(
        lambda value: "1_5" if value <= 5 else "6_9" if value <= 9 else "10_plus"
    )
    production_go_features = [*GO_MARKET_FEATURES, "ydstogo_band"]
    global_model = OneStageLogistic(
        production_go_features, THREE_CLASSES, C=.3, penalty="l1"
    ).fit(go)
    short_model = OneStageLogistic(production_go_features, THREE_CLASSES, C=.3, penalty="l1").fit(
        go.loc[go["ydstogo"].le(2)]
    )
    joblib.dump(
        HybridGoModel(
            global_model, short_model, tuple(THREE_CLASSES),
            yardline_100_cap=50, use_ydstogo_band=True,
        ),
        args.output_dir/"go_model.joblib",
    )

    punt = load_punt_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    punt_model = OneStageBoosted("catboost", PUNT_FEATURES, PUNT_OUTCOME_CLASSES).fit(punt)
    joblib.dump(ProductionPuntModel(punt_model), args.output_dir/"punt_model.joblib")
    print(f"Saved WP, go, and punt artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
