"""Compare logistic, XGBoost, and CatBoost league-average punt models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.punt_model.data import (
    BLOCK_PROBABILITY,
    NORMAL_BLOCK_YARDS_BEHIND_LINE,
    PUNT_FEATURES,
    PUNT_OUTCOME_CLASSES,
    load_punt_frame_from_sqlite,
)
from src.wp.training import SeasonSplit, split_frame


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/punt_three_models.json")
    )
    return parser.parse_args()


def evaluate(model, partitions):
    model.fit(partitions["train"])

    def metrics(frame):
        probabilities = model.predict_proba(frame)
        target = frame["outcome_class"].to_numpy()
        weights = frame["game_weight"].to_numpy()
        one_hot = np.column_stack(
            [target == name for name in PUNT_OUTCOME_CLASSES]
        ).astype(float)
        positions = {name: index for index, name in enumerate(PUNT_OUTCOME_CLASSES)}
        observed = np.clip(
            probabilities[np.arange(len(frame)), [positions[name] for name in target]],
            1e-12, 1.0,
        )
        return {
            "rows": len(frame),
            "multiclass_log_loss": float(np.average(-np.log(observed), weights=weights)),
            "multiclass_brier": float(np.average(
                np.sum((probabilities - one_hot) ** 2, axis=1), weights=weights
            )),
            "class_brier": {
                name: float(np.average(
                    (probabilities[:, index] - one_hot[:, index]) ** 2,
                    weights=weights,
                ))
                for index, name in enumerate(PUNT_OUTCOME_CLASSES)
            },
            "class_rows": {
                name: int((target == name).sum()) for name in PUNT_OUTCOME_CLASSES
            },
        }

    report = {
        "validation": metrics(partitions["validation"]),
        "test": metrics(partitions["test"]),
        "test_by_season": {},
    }
    for season, frame in partitions["test"].groupby("season"):
        report["test_by_season"][str(int(season))] = metrics(frame)
    return report


def main():
    args = parse_args()
    frame = load_punt_frame_from_sqlite(args.database)
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023,
                    test_seasons=(2024, 2025)),
    )
    models = {
        "logistic": OneStageLogistic(PUNT_FEATURES, PUNT_OUTCOME_CLASSES),
        "xgboost": OneStageBoosted("xgboost", PUNT_FEATURES, PUNT_OUTCOME_CLASSES),
        "catboost": OneStageBoosted("catboost", PUNT_FEATURES, PUNT_OUTCOME_CLASSES),
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_league_average_punt_model",
        "features": PUNT_FEATURES,
        "outcome_classes": PUNT_OUTCOME_CLASSES,
        "target_definition": (
            "Non-blocked final punt state reconstructed from the next scrimmage "
            "snap. No punter identity or history."
        ),
        "block_overlay": {
            "fixed_probability": BLOCK_PROBABILITY,
            "normal_result_yards_behind_line": NORMAL_BLOCK_YARDS_BEHIND_LINE,
            "conditional_outcomes": [
                "blocked_touchdown", "blocked_safety", "blocked_normal"
            ],
            "note": "Main-model probabilities are multiplied by 0.995.",
        },
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "class_rows": frame["outcome_class"].value_counts().to_dict(),
        "models": {name: evaluate(model, partitions) for name, model in models.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
