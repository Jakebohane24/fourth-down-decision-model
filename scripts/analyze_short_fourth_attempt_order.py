"""Analyze short fourth-down success above expected by within-game attempt order."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.train_go_three_class import THREE_CLASSES
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageLogistic


FEATURES = [*GO_MARKET_FEATURES, "ydstogo_band"]


def prepare(frame):
    frame = frame.copy()
    original = frame["outcome_class"].copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    frame.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    frame["yardline_100"] = frame["yardline_100"].clip(upper=50)
    frame["ydstogo_band"] = np.select(
        [frame["ydstogo"].le(5), frame["ydstogo"].le(9)],
        ["1_5", "6_9"], default="10_plus",
    )
    return frame


def fit_hybrid(train):
    global_model = OneStageLogistic(FEATURES, THREE_CLASSES, C=.3, penalty="l1").fit(train)
    short_model = OneStageLogistic(FEATURES, THREE_CLASSES, C=.3, penalty="l1").fit(
        train.loc[train["ydstogo"].le(2)]
    )
    return global_model, short_model


def conversion_probability(models, frame):
    global_model, short_model = models
    values = global_model.predict_proba(frame)
    short = frame["ydstogo"].le(2).to_numpy()
    if short.any():
        values[short] = short_model.predict_proba(frame.loc[short])
    positions = {name: i for i, name in enumerate(THREE_CLASSES)}
    return values[:, positions["converted_non_touchdown"]] + values[:, positions["touchdown"]]


def summarize(frame):
    result = []
    for attempt, group in frame.groupby("short_attempt_number", sort=True):
        residual = group["converted"] - group["expected_conversion"]
        standard_error = residual.std(ddof=1) / np.sqrt(len(group)) if len(group) > 1 else None
        result.append({
            "attempt_number": int(attempt),
            "attempts": int(len(group)),
            "offense_games": int(group["offense_game"].nunique()),
            "unique_nfl_games": int(group["game_id"].nunique()),
            "actual_conversion_rate": float(group["converted"].mean()),
            "expected_conversion_rate": float(group["expected_conversion"].mean()),
            "success_rate_above_expected": float(residual.mean()),
            "approximate_95pct_ci": (
                [float(residual.mean()-1.96*standard_error), float(residual.mean()+1.96*standard_error)]
                if standard_error is not None else None
            ),
            "mean_ydstogo": float(group["ydstogo"].mean()),
        })
    return result


def paired_comparisons(frame):
    residuals = frame.pivot(index="offense_game", columns="short_attempt_number", values="residual")
    comparisons = []
    for attempt in range(2, int(frame["short_attempt_number"].max()) + 1):
        paired = residuals.loc[:, [1, attempt]].dropna()
        differences = paired[attempt] - paired[1]
        if differences.empty:
            continue
        standard_error = differences.std(ddof=1) / np.sqrt(len(differences)) if len(differences) > 1 else None
        comparisons.append({
            "later_attempt": attempt,
            "paired_offense_games": int(len(paired)),
            "first_attempt_srae_in_same_games": float(paired[1].mean()),
            "later_attempt_srae": float(paired[attempt].mean()),
            "later_minus_first_srae": float(differences.mean()),
            "approximate_95pct_ci_for_difference": (
                [float(differences.mean()-1.96*standard_error), float(differences.mean()+1.96*standard_error)]
                if standard_error is not None else None
            ),
        })
    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/short_fourth_attempt_order.json"))
    args = parser.parse_args()

    frame = prepare(load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025))
    models = fit_hybrid(frame.loc[frame["season"].le(2022)])
    test = frame.loc[frame["season"].ge(2023) & frame["ydstogo"].le(5)].copy()
    test = test.sort_values(["game_id", "posteam", "play_id"])
    test["offense_game"] = test["game_id"].astype(str) + "|" + test["posteam"].astype(str)
    test["short_attempt_number"] = test.groupby(["game_id", "posteam"]).cumcount() + 1
    test["expected_conversion"] = conversion_probability(models, test)
    test["residual"] = test["converted"] - test["expected_conversion"]

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "definition": "Fourth-and-5-or-shorter go attempts, numbered separately for each offense within each game.",
        "training_seasons": "2016-2022",
        "evaluation_seasons": "2023-2025",
        "expected_model": "Production hybrid logistic specification; <=2 specialist and global model otherwise; yardline capped at 50; distance bands included.",
        "groups": summarize(test),
        "paired_within_offense_game": paired_comparisons(test),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
