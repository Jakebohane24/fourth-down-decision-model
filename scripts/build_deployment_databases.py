"""Build compact read-only SQLite databases for the public application."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from src.decision_engine import DecisionEngine
from src.prediction_index import SCHEMA


PUBLIC_COLUMNS = (
    "game_id", "play_id", "season", "week", "season_type", "home_team",
    "away_team", "posteam", "defteam", "qtr", "down", "ydstogo", "yardline_100",
    "game_seconds_remaining", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "score_differential", "posteam_score",
    "defteam_score", "spread_line", "total_line", "kicker_player_id",
    "kicker_player_name", "desc", "field_goal_attempt", "punt_attempt",
    "fourth_down_converted", "fourth_down_failed", "play_deleted",
    "aborted_play", "kickoff_attempt",
)


def build_scenario_database(source: Path, output: Path) -> int:
    output.unlink(missing_ok=True)
    with sqlite3.connect(output) as target:
        target.execute("ATTACH DATABASE ? AS source", (str(source.resolve()),))
        selected = ", ".join(f'"{column}"' for column in PUBLIC_COLUMNS)
        target.execute(f'''CREATE TABLE nfl_data_1 AS SELECT {selected}
            FROM source.nfl_data_1
            WHERE season BETWEEN 2016 AND 2025 AND (
              (down=4 AND posteam IS NOT NULL AND defteam IS NOT NULL
               AND yardline_100 IS NOT NULL AND ydstogo IS NOT NULL
               AND game_seconds_remaining IS NOT NULL
               AND score_differential IS NOT NULL
               AND COALESCE(play_deleted,0)=0 AND COALESCE(aborted_play,0)=0
               AND (COALESCE(field_goal_attempt,0)=1
                    OR COALESCE(punt_attempt,0)=1
                    OR COALESCE(fourth_down_converted,0)=1
                    OR COALESCE(fourth_down_failed,0)=1))
              OR COALESCE(kickoff_attempt,0)=1
            )''')
        target.execute(
            "CREATE INDEX scenario_lookup ON nfl_data_1 "
            "(season, down, qtr, game_seconds_remaining)"
        )
        target.execute(
            "CREATE INDEX game_play_lookup ON nfl_data_1 (game_id, play_id)"
        )
        target.execute(
            "CREATE INDEX kickoff_lookup ON nfl_data_1 "
            "(game_id, kickoff_attempt, play_id)"
        )
        rows = target.execute("SELECT COUNT(*) FROM nfl_data_1").fetchone()[0]
        target.commit()
    return rows


def build_prediction_database(source: Path, output: Path, version: str) -> int:
    output.unlink(missing_ok=True)
    with sqlite3.connect(output) as target:
        target.executescript(SCHEMA)
        target.execute("ATTACH DATABASE ? AS source", (str(source.resolve()),))
        target.execute('''INSERT INTO fourth_down_predictions
            (game_id,play_id,model_version,recommendation,
             go_wp,field_goal_wp,punt_wp,created_at)
            SELECT game_id,play_id,model_version,recommendation,
                   go_wp,field_goal_wp,punt_wp,created_at
            FROM source.fourth_down_predictions WHERE model_version=?''', (version,))
        rows = target.execute(
            "SELECT COUNT(*) FROM fourth_down_predictions"
        ).fetchone()[0]
        target.commit()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_nfl", type=Path)
    parser.add_argument(
        "--prediction-source", type=Path,
        default=Path("data/fourth_down_predictions.sqlite"),
    )
    parser.add_argument(
        "--scenario-output", type=Path,
        default=Path("data/deployment_nfl.sqlite"),
    )
    parser.add_argument(
        "--prediction-output", type=Path,
        default=Path("data/deployment_predictions.sqlite"),
    )
    args = parser.parse_args()
    scenario_rows = build_scenario_database(args.source_nfl, args.scenario_output)
    prediction_rows = build_prediction_database(
        args.prediction_source, args.prediction_output, DecisionEngine().version,
    )
    print(f"Scenario database: {scenario_rows:,} rows -> {args.scenario_output}")
    print(f"Prediction database: {prediction_rows:,} rows -> {args.prediction_output}")


if __name__ == "__main__":
    main()
