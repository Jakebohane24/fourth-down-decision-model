"""Fit and serialize the agreed production field-goal probability model."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.field_goal_model.data import load_field_goal_frame_from_sqlite
from src.field_goal_model.model import FieldGoalModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/field_goal_model.joblib"))
    parser.add_argument("--report", type=Path, default=Path("reports/field_goal_production_model.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    frame = load_field_goal_frame_from_sqlite(args.database)
    model = FieldGoalModel().fit(frame)
    model.save(args.artifact)
    distances = [30, 40, 50, 55, 57, 60, 65, 69, 70]
    ratings = sorted(
        model.ratings_table(), key=lambda row: row["general_alpha"]+row["long_extra_alpha"],
        reverse=True,
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "working_production_field_goal_model",
        "artifact": str(args.artifact),
        "training_rows": len(frame),
        "league_shape_seasons": "2016-2023",
        "current_era_reference": 2025,
        "kicker_history_seasons": [2024, 2025],
        "current_alpha": model.current_alpha,
        "season_alphas": model.season_alphas,
        "general_prior_sd": .10,
        "long_extra_prior_sd": .40,
        "known_kickers": len(ratings),
        "league_curve": {
            str(distance): float(model.league_probability([distance])[0])
            for distance in distances
        },
        "kicker_ratings": ratings,
        "sample_prediction": model.predict(kick_distance=55),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "artifact": str(args.artifact), "known_kickers": len(ratings),
        "current_alpha": model.current_alpha, "league_curve": report["league_curve"],
    }, indent=2))


if __name__ == "__main__":
    main()
