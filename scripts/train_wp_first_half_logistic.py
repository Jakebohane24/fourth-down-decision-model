"""Compare one first-half logistic model with separate Q1/Q2 models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite
from src.wp.evaluation import probability_metrics
from src.wp.training import (
    SeasonSplit,
    fit_model,
    make_logistic_baseline,
    predict_probabilities,
    split_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--train-through", type=int, default=2022)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wp_first_half_logistic.json")
    )
    return parser.parse_args()


def metrics(frame, probabilities):
    return probability_metrics(
        frame["possession_team_won"].to_numpy(),
        probabilities,
        sample_weight=frame["game_weight"].to_numpy(),
    )


def evaluate(frame, probabilities):
    q1 = frame["qtr"].eq(1).to_numpy()
    q2 = frame["qtr"].eq(2).to_numpy()
    return {
        "first_half": metrics(frame, probabilities),
        "q1": metrics(frame.loc[q1], probabilities[q1]),
        "q2": metrics(frame.loc[q2], probabilities[q2]),
    }


def routed_predictions(q1_model, q2_model, frame):
    probabilities = np.full(len(frame), np.nan)
    q1 = frame["qtr"].eq(1).to_numpy()
    q2 = frame["qtr"].eq(2).to_numpy()
    probabilities[q1] = predict_probabilities(q1_model, frame.loc[q1], WP_FEATURES)
    probabilities[q2] = predict_probabilities(q2_model, frame.loc[q2], WP_FEATURES)
    if np.isnan(probabilities).any():
        raise ValueError("At least one first-half play was not routed")
    return probabilities


def main() -> None:
    args = parse_args()
    frame = load_wp_frame_from_sqlite(
        args.database,
        start_season=args.start_season,
        end_season=max(args.test_seasons),
    )
    partitions = split_frame(
        frame,
        SeasonSplit(
            train_through=args.train_through,
            validation_season=args.validation_season,
            test_seasons=tuple(args.test_seasons),
        ),
    )
    first_half = {
        name: partition.loc[partition["qtr"].le(2)].copy()
        for name, partition in partitions.items()
    }

    half_model = make_logistic_baseline(WP_FEATURES)
    fit_model(half_model, first_half["train"], WP_FEATURES)
    q1_train = first_half["train"].loc[first_half["train"]["qtr"].eq(1)]
    q2_train = first_half["train"].loc[first_half["train"]["qtr"].eq(2)]
    q1_model = make_logistic_baseline(WP_FEATURES)
    q2_model = make_logistic_baseline(WP_FEATURES)
    fit_model(q1_model, q1_train, WP_FEATURES)
    fit_model(q2_model, q2_train, WP_FEATURES)

    model_reports = {"single_first_half_logistic": {}, "split_q1_q2_logistic": {}}
    for partition_name in ["validation", "test"]:
        partition = first_half[partition_name]
        model_reports["single_first_half_logistic"][partition_name] = evaluate(
            partition, predict_probabilities(half_model, partition, WP_FEATURES)
        )
        model_reports["split_q1_q2_logistic"][partition_name] = evaluate(
            partition, routed_predictions(q1_model, q2_model, partition)
        )

    for model_name in model_reports:
        model_reports[model_name]["test_by_season"] = {}
    for season, partition in first_half["test"].groupby("season"):
        key = str(int(season))
        model_reports["single_first_half_logistic"]["test_by_season"][key] = evaluate(
            partition, predict_probabilities(half_model, partition, WP_FEATURES)
        )
        model_reports["split_q1_q2_logistic"]["test_by_season"][key] = evaluate(
            partition, routed_predictions(q1_model, q2_model, partition)
        )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_first_half_logistic_comparison",
        "features": WP_FEATURES,
        "training_rows": {
            "single_first_half": len(first_half["train"]),
            "q1": len(q1_train),
            "q2": len(q2_train),
        },
        "models": model_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
