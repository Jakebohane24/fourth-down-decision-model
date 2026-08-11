"""Compare raw score margin with a signed scoring-state index in WP models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite
from src.wp.training import fit_model, make_logistic_baseline, predict_probabilities


CONFIGS = {1: ("l1", .3), 2: ("l2", .3), 3: ("l2", 1.0), 4: ("l2", 3.0)}


def scoring_state_index(score_differential):
    values = np.asarray(score_differential, dtype=float)
    margin = np.abs(values)
    magnitude = np.select(
        [margin.eq(0) if hasattr(margin, "eq") else margin == 0,
         margin <= 3, margin <= 8, margin <= 11, margin <= 15],
        [0, 1, 2, 3, 4],
        default=margin / 3.5,
    )
    return np.sign(values) * magnitude


def fit_routed(train, features):
    models = {}
    for quarter, (penalty, c_value) in CONFIGS.items():
        rows = train.loc[train["qtr"].eq(quarter)]
        model = make_logistic_baseline(features, C=c_value, penalty=penalty)
        models[quarter] = fit_model(model, rows, features)
    return models


def predict_routed(models, frame, features):
    probabilities = np.full(len(frame), np.nan)
    for quarter in range(1, 5):
        mask = (
            frame["qtr"].ge(4) if quarter == 4 else frame["qtr"].eq(quarter)
        ).to_numpy()
        probabilities[mask] = predict_probabilities(models[quarter], frame.loc[mask], features)
    if np.isnan(probabilities).any():
        raise ValueError("At least one play was not routed to a regulation-quarter model")
    return probabilities


def metrics(frame, probabilities):
    target = frame["possession_team_won"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    return {
        "rows": len(frame),
        "log_loss": float(log_loss(target, probabilities, sample_weight=weights)),
        "brier_score": float(np.average((probabilities-target)**2, weights=weights)),
        "roc_auc": float(roc_auc_score(target, probabilities, sample_weight=weights)),
    }


def subsets(frame, probabilities):
    masks = {
        "all": np.ones(len(frame), dtype=bool),
        "q1": frame["qtr"].eq(1).to_numpy(),
        "q2": frame["qtr"].eq(2).to_numpy(),
        "q3": frame["qtr"].eq(3).to_numpy(),
        "q4": frame["qtr"].eq(4).to_numpy(),
        "final_two_minutes": (
            frame["qtr"].eq(4) & frame["game_seconds_remaining"].le(120)
        ).to_numpy(),
        "margin_16_plus": frame["score_differential"].abs().ge(16).to_numpy(),
    }
    return {
        name: metrics(frame.loc[mask], probabilities[mask])
        for name, mask in masks.items() if mask.sum() > 1
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/wp_scoring_state_comparison.json"))
    args = parser.parse_args()
    frame = load_wp_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    frame["scoring_state_index"] = scoring_state_index(frame["score_differential"])
    train = frame.loc[frame["season"].le(2022)]
    partitions = {
        "validation_2023": frame.loc[frame["season"].eq(2023)],
        "test_2024_2025": frame.loc[frame["season"].isin([2024, 2025])],
    }
    without_raw = [
        "scoring_state_index" if feature == "score_differential" else feature
        for feature in WP_FEATURES
    ]
    specifications = {
        "raw_score_differential_only": WP_FEATURES,
        "scoring_state_index_only": without_raw,
        "raw_plus_scoring_state_index": [*WP_FEATURES, "scoring_state_index"],
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "training_seasons": "2016-2022",
        "scoring_state_definition": {
            "0": 0, "1_to_3": 1, "4_to_8": 2, "9_to_11": 3,
            "12_to_15": 4, "16_plus": "absolute_margin / 3.5",
            "sign": "positive when possession team leads; negative when trailing",
        },
        "models": {},
    }
    for name, features in specifications.items():
        models = fit_routed(train, features)
        report["models"][name] = {"features": features, "partitions": {}}
        for partition_name, partition in partitions.items():
            probabilities = predict_routed(models, partition, features)
            report["models"][name]["partitions"][partition_name] = subsets(
                partition, probabilities
            )
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
