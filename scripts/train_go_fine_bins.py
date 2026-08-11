"""Compare coarse and fine yardage-bin go-outcome XGBoost models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageBoosted
from src.wp.training import SeasonSplit, split_frame


COARSE_CLASSES = [
    "failed_nonpositive",
    "failed_positive",
    "converted_short",
    "converted_medium",
    "converted_long",
    "touchdown",
]
FINE_CLASSES = [
    "failed_loss_5plus",
    "failed_loss_1_4",
    "failed_zero",
    "failed_gain_1_2",
    "failed_gain_3_5",
    "failed_gain_6plus",
    "converted_0_3_beyond",
    "converted_4_7_beyond",
    "converted_8_14_beyond",
    "converted_15_24_beyond",
    "converted_25plus_beyond",
    "touchdown",
]
FINE_CONVERTED = {name for name in FINE_CLASSES if name.startswith("converted_")} | {
    "touchdown"
}
FINE_TO_COARSE = {
    "failed_loss_5plus": "failed_nonpositive",
    "failed_loss_1_4": "failed_nonpositive",
    "failed_zero": "failed_nonpositive",
    "failed_gain_1_2": "failed_positive",
    "failed_gain_3_5": "failed_positive",
    "failed_gain_6plus": "failed_positive",
    "converted_0_3_beyond": "converted_short",
    "converted_4_7_beyond": "converted_medium",
    "converted_8_14_beyond": "converted_medium",
    "converted_15_24_beyond": "converted_long",
    "converted_25plus_beyond": "converted_long",
    "touchdown": "touchdown",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/go_fine_bins.json"))
    return parser.parse_args()


def label_frames(frame):
    coarse = frame.copy()
    turnover = coarse["outcome_class"].eq("failed_turnover")
    coarse.loc[turnover & coarse["yards_gained"].le(0), "outcome_class"] = "failed_nonpositive"
    coarse.loc[turnover & coarse["yards_gained"].gt(0), "outcome_class"] = "failed_positive"

    fine = frame.copy()
    failed = fine["converted"].eq(0)
    converted = ~failed
    excess = fine["yards_gained"] - fine["ydstogo"]
    conditions = [
        failed & fine["yards_gained"].le(-5),
        failed & fine["yards_gained"].between(-4, -1),
        failed & fine["yards_gained"].eq(0),
        failed & fine["yards_gained"].between(1, 2),
        failed & fine["yards_gained"].between(3, 5),
        failed,
        converted & fine["outcome_class"].eq("touchdown"),
        converted & excess.le(3),
        converted & excess.le(7),
        converted & excess.le(14),
        converted & excess.le(24),
        converted,
    ]
    labels = [
        "failed_loss_5plus",
        "failed_loss_1_4",
        "failed_zero",
        "failed_gain_1_2",
        "failed_gain_3_5",
        "failed_gain_6plus",
        "touchdown",
        "converted_0_3_beyond",
        "converted_4_7_beyond",
        "converted_8_14_beyond",
        "converted_15_24_beyond",
        "converted_25plus_beyond",
    ]
    fine["outcome_class"] = np.select(conditions, labels, default=None)
    return coarse, fine


def aggregate_fine(probabilities):
    aggregated = np.zeros((len(probabilities), len(COARSE_CLASSES)))
    positions = {name: index for index, name in enumerate(COARSE_CLASSES)}
    for fine_index, fine_name in enumerate(FINE_CLASSES):
        aggregated[:, positions[FINE_TO_COARSE[fine_name]]] += probabilities[:, fine_index]
    return aggregated


def evaluate_partition(coarse_frame, fine_frame, coarse_model, fine_model):
    coarse_probabilities = coarse_model.predict_proba(coarse_frame)
    fine_probabilities = fine_model.predict_proba(fine_frame)
    return {
        "coarse_model_on_six_classes": outcome_metrics(
            coarse_frame, coarse_probabilities, COARSE_CLASSES
        ),
        "fine_model_aggregated_to_six_classes": outcome_metrics(
            coarse_frame, aggregate_fine(fine_probabilities), COARSE_CLASSES
        ),
        "fine_model_native_twelve_classes": outcome_metrics(
            fine_frame, fine_probabilities, FINE_CLASSES, FINE_CONVERTED
        ),
    }


def main():
    args = parse_args()
    frame = load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    coarse, fine = label_frames(frame)
    split = SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024, 2025))
    coarse_parts = split_frame(coarse, split)
    fine_parts = split_frame(fine, split)
    coarse_model = OneStageBoosted("xgboost", GO_MARKET_FEATURES, COARSE_CLASSES).fit(
        coarse_parts["train"]
    )
    fine_model = OneStageBoosted("xgboost", GO_MARKET_FEATURES, FINE_CLASSES).fit(
        fine_parts["train"]
    )
    evaluations = {
        name: evaluate_partition(coarse_parts[name], fine_parts[name], coarse_model, fine_model)
        for name in ["validation", "test"]
    }
    evaluations["test_by_season"] = {}
    for season in [2024, 2025]:
        coarse_season = coarse_parts["test"].loc[coarse_parts["test"]["season"].eq(season)]
        fine_season = fine_parts["test"].loc[fine_parts["test"]["season"].eq(season)]
        evaluations["test_by_season"][str(season)] = evaluate_partition(
            coarse_season, fine_season, coarse_model, fine_model
        )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_fine_bin_comparison",
        "features": GO_MARKET_FEATURES,
        "coarse_classes": COARSE_CLASSES,
        "fine_classes": FINE_CLASSES,
        "fair_comparison": "fine probabilities aggregated to the same six coarse targets",
        "evaluations": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
