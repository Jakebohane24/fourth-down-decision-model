"""Test prior-five EPA matchup edges in leading one-stage go models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageBoosted
from src.wp.data import TEAM_EPA_FEATURES
from src.wp.training import SeasonSplit, split_frame


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--train-through", type=int, default=2022)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_team_epa.json")
    )
    return parser.parse_args()


def evaluate(model, partitions):
    model.fit(partitions["train"])
    evaluations = {}
    for name in ["validation", "test"]:
        evaluations[name] = outcome_metrics(
            partitions[name], model.predict_proba(partitions[name])
        )
    evaluations["test_by_season"] = {}
    for season, frame in partitions["test"].groupby("season"):
        evaluations["test_by_season"][str(int(season))] = outcome_metrics(
            frame, model.predict_proba(frame)
        )
    return evaluations


def main():
    args = parse_args()
    frame = load_go_frame_from_sqlite(
        args.database,
        start_season=args.start_season,
        end_season=max(args.test_seasons),
        include_team_epa=True,
    )
    partitions = split_frame(
        frame,
        SeasonSplit(
            train_through=args.train_through,
            validation_season=args.validation_season,
            test_seasons=tuple(args.test_seasons),
        ),
    )
    epa_features = [*GO_MARKET_FEATURES, *TEAM_EPA_FEATURES]
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_team_epa_ablation",
        "eligibility": "both teams have five prior current-season games",
        "epa_features": TEAM_EPA_FEATURES,
        "epa_definition": {
            "posteam_epa_matchup_edge": (
                "possession offense EPA/play minus opponent defense EPA/play allowed"
            ),
            "opponent_epa_matchup_edge": (
                "opponent offense EPA/play minus possession defense EPA/play allowed"
            ),
        },
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": {
            "xgboost_market": evaluate(
                OneStageBoosted("xgboost", GO_MARKET_FEATURES), partitions
            ),
            "xgboost_market_epa": evaluate(
                OneStageBoosted("xgboost", epa_features), partitions
            ),
            "catboost_market": evaluate(
                OneStageBoosted("catboost", GO_MARKET_FEATURES), partitions
            ),
            "catboost_market_epa": evaluate(
                OneStageBoosted("catboost", epa_features), partitions
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
