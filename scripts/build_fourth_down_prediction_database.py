"""Build or resume the historical fourth-down prediction index."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from api.schemas import DecisionRequest
from src.decision_engine import DecisionEngine
from src.historical_scenarios import HistoricalScenarioStore, ScenarioFilters
from src.prediction_index import DEFAULT_PREDICTION_DATABASE, initialize_prediction_database


_worker_engine: DecisionEngine | None = None


def initialize_worker() -> None:
    global _worker_engine
    _worker_engine = DecisionEngine()


def evaluate_row(row: dict) -> tuple:
    if _worker_engine is None:
        initialize_worker()
    decision = _worker_engine.decide(request_from_row(row))
    win_probabilities = {action.action: action.expected_win_probability for action in decision.actions}
    return (
        row["game_id"], row["play_id"], decision.model_version, decision.recommendation,
        win_probabilities["go"], win_probabilities["field_goal"], win_probabilities["punt"],
    )


def request_from_row(row: dict) -> DecisionRequest:
    return DecisionRequest(
        possession_team=row["possession_team"], defensive_team=row["defensive_team"],
        yardline_100=row["yardline_100"], yards_to_go=row["ydstogo"],
        score_differential=row["score_differential"],
        game_seconds_remaining=row["game_seconds_remaining"],
        possession_timeouts=row["possession_timeouts"],
        defense_timeouts=row["defense_timeouts"],
        home_team_has_ball=row["home_team_has_ball"],
        opening_kicking_team=row["opening_kicking_team"],
        kicker_id=row["kicker_player_id"], possession_spread=row["possession_spread"],
        pregame_total=row["pregame_total"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path, help="Read-only nflverse SQLite database")
    parser.add_argument("--output", type=Path, default=DEFAULT_PREDICTION_DATABASE)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--end-season", type=int, default=2025)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    source = HistoricalScenarioStore(args.database)
    engine = DecisionEngine()
    connection = initialize_prediction_database(args.output)
    filters = ScenarioFilters(season_from=args.start_season, season_to=args.end_season)
    total, _ = source.search(filters, limit=1)
    completed = connection.execute(
        "SELECT COUNT(*) FROM fourth_down_predictions WHERE model_version = ?",
        (engine.version,),
    ).fetchone()[0]
    print(f"Indexing {total:,} plays for {engine.version}; {completed:,} already cached", flush=True)

    processed = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker) as pool:
        for offset in range(0, total, args.batch_size):
            _, rows = source.search(filters, limit=args.batch_size, offset=offset)
            keys = [(row["game_id"], row["play_id"], engine.version) for row in rows]
            existing = set()
            for game_id, play_id, version in keys:
                if connection.execute(
                    "SELECT 1 FROM fourth_down_predictions WHERE game_id=? AND play_id=? AND model_version=?",
                    (game_id, play_id, version),
                ).fetchone():
                    existing.add((game_id, play_id, version))
            missing = [row for row, key in zip(rows, keys) if key not in existing]
            inserts = list(pool.map(evaluate_row, missing, chunksize=2))
            connection.executemany(
                "INSERT OR REPLACE INTO fourth_down_predictions "
                "(game_id,play_id,model_version,recommendation,go_wp,field_goal_wp,punt_wp) "
                "VALUES (?,?,?,?,?,?,?)",
                inserts,
            )
            connection.commit()
            processed += len(inserts)
            print(f"Source rows {min(offset+len(rows), total):,}/{total:,}; added {processed:,}", flush=True)
    connection.close()
    print(f"Prediction database ready: {args.output}", flush=True)


if __name__ == "__main__":
    main()
