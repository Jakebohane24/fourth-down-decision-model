"""Read-only access to historical fourth-down decision situations."""

from __future__ import annotations

import os
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATABASE = Path(
    "/Users/jakebohane/anaconda_projects/MLProjects/NFL_Project2_clean/data/nfl.db"
)


@dataclass(frozen=True)
class ScenarioFilters:
    season_from: int = 2016
    season_to: int = 2025
    team: str | None = None
    quarters: tuple[int, ...] | None = None
    decision: str | None = None
    ydstogo_min: float | None = None
    ydstogo_max: float | None = None
    yardline_100_min: float | None = None
    yardline_100_max: float | None = None
    score_diff_min: int | None = None
    score_diff_max: int | None = None
    seconds_min: int | None = None
    seconds_max: int | None = None
    clock_seconds_min: int | None = None
    clock_seconds_max: int | None = None


class HistoricalScenarioStore:
    def __init__(self, database_path: str | Path | None = None) -> None:
        configured = database_path or os.getenv("NFL_DB_PATH") or DEFAULT_DATABASE
        self.path = Path(configured).expanduser().resolve()

    @property
    def available(self) -> bool:
        return self.path.exists()

    def _connect(self):
        if not self.available:
            raise FileNotFoundError(
                f"Historical database not found at {self.path}. Set NFL_DB_PATH."
            )
        return sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)

    @staticmethod
    def _decision_sql() -> str:
        return """CASE
            WHEN COALESCE(field_goal_attempt, 0) = 1 THEN 'field_goal'
            WHEN COALESCE(punt_attempt, 0) = 1 THEN 'punt'
            ELSE 'go' END"""

    def _where(self, filters: ScenarioFilters):
        clauses = [
            "season BETWEEN ? AND ?", "down = 4", "posteam IS NOT NULL",
            "defteam IS NOT NULL", "yardline_100 IS NOT NULL", "ydstogo IS NOT NULL",
            "game_seconds_remaining IS NOT NULL", "score_differential IS NOT NULL",
            "COALESCE(play_deleted, 0) = 0", "COALESCE(aborted_play, 0) = 0",
            "(COALESCE(field_goal_attempt, 0) = 1 OR COALESCE(punt_attempt, 0) = 1 "
            "OR COALESCE(fourth_down_converted, 0) = 1 OR COALESCE(fourth_down_failed, 0) = 1)",
        ]
        values: list[object] = [filters.season_from, filters.season_to]
        mappings = [
            (filters.team, "(posteam = ? OR defteam = ?)", 2),
            (filters.ydstogo_min, "ydstogo >= ?", 1),
            (filters.ydstogo_max, "ydstogo <= ?", 1),
            (filters.yardline_100_min, "yardline_100 >= ?", 1),
            (filters.yardline_100_max, "yardline_100 <= ?", 1),
            (filters.score_diff_min, "score_differential >= ?", 1),
            (filters.score_diff_max, "score_differential <= ?", 1),
            (filters.seconds_min, "game_seconds_remaining >= ?", 1),
            (filters.seconds_max, "game_seconds_remaining <= ?", 1),
            (
                filters.clock_seconds_min,
                "game_seconds_remaining - (4 - CAST(qtr AS INTEGER)) * 900 >= ?",
                1,
            ),
            (
                filters.clock_seconds_max,
                "game_seconds_remaining - (4 - CAST(qtr AS INTEGER)) * 900 <= ?",
                1,
            ),
        ]
        for value, clause, repeats in mappings:
            if value is not None:
                clauses.append(clause)
                values.extend([value] * repeats)
        if filters.quarters:
            placeholders = ",".join("?" for _ in filters.quarters)
            clauses.append(f"qtr IN ({placeholders})")
            values.extend(filters.quarters)
        if filters.decision:
            clauses.append(f"{self._decision_sql()} = ?")
            values.append(filters.decision)
        return " AND ".join(clauses), values

    def teams(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT team FROM (SELECT DISTINCT posteam team FROM nfl_data_1 "
                "UNION SELECT DISTINCT defteam team FROM nfl_data_1) "
                "WHERE team IS NOT NULL ORDER BY team"
            ).fetchall()
        return [row[0] for row in rows]

    def search(self, filters: ScenarioFilters, *, limit: int = 25, offset: int = 0):
        where, values = self._where(filters)
        columns = f"""
            game_id, CAST(play_id AS INTEGER) play_id, season, week, season_type,
            home_team, away_team, posteam, defteam, CAST(qtr AS INTEGER) qtr,
            ydstogo, yardline_100, CAST(game_seconds_remaining AS INTEGER) game_seconds_remaining,
            CAST(COALESCE(posteam_timeouts_remaining, 3) AS INTEGER) possession_timeouts,
            CAST(COALESCE(defteam_timeouts_remaining, 3) AS INTEGER) defense_timeouts,
            CAST(score_differential AS INTEGER) score_differential,
            CAST(COALESCE(posteam_score, 0) AS INTEGER) possession_score,
            CAST(COALESCE(defteam_score, 0) AS INTEGER) defense_score,
            spread_line, total_line, kicker_player_id, kicker_player_name, desc,
            {self._decision_sql()} actual_decision
        """
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            total = connection.execute(
                f"SELECT COUNT(*) FROM nfl_data_1 WHERE {where}", values
            ).fetchone()[0]
            rows = connection.execute(
                f"SELECT {columns} FROM nfl_data_1 WHERE {where} "
                "ORDER BY season DESC, week DESC, game_id DESC, play_id DESC LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
            game_ids = list({row["game_id"] for row in rows})
            opening_kickers = {}
            if game_ids:
                placeholders = ",".join("?" for _ in game_ids)
                kickoff_rows = connection.execute(
                    f"SELECT game_id, posteam, MIN(play_id) FROM nfl_data_1 "
                    f"WHERE game_id IN ({placeholders}) AND COALESCE(kickoff_attempt, 0) = 1 "
                    "GROUP BY game_id",
                    game_ids,
                ).fetchall()
                opening_kickers = {row[0]: row[1] for row in kickoff_rows}
        return total, [
            self._serialize(dict(row), opening_kickers.get(row["game_id"])) for row in rows
        ]

    def search_with_predictions(
        self, filters: ScenarioFilters, *, prediction_database: Path,
        model_version: str, recommendations: tuple[str, ...],
        limit: int = 25, offset: int = 0,
    ):
        """Search scenarios joined to a precomputed model-prediction index."""
        if not prediction_database.exists():
            raise FileNotFoundError(
                f"Prediction database not found at {prediction_database}. Build it before filtering."
            )
        where, values = self._where(filters)
        placeholders = ",".join("?" for _ in recommendations)
        columns = f"""
            n.game_id, CAST(n.play_id AS INTEGER) play_id, n.season, n.week, n.season_type,
            n.home_team, n.away_team, n.posteam, n.defteam, CAST(n.qtr AS INTEGER) qtr,
            n.ydstogo, n.yardline_100, CAST(n.game_seconds_remaining AS INTEGER) game_seconds_remaining,
            CAST(COALESCE(n.posteam_timeouts_remaining, 3) AS INTEGER) possession_timeouts,
            CAST(COALESCE(n.defteam_timeouts_remaining, 3) AS INTEGER) defense_timeouts,
            CAST(n.score_differential AS INTEGER) score_differential,
            CAST(COALESCE(n.posteam_score, 0) AS INTEGER) possession_score,
            CAST(COALESCE(n.defteam_score, 0) AS INTEGER) defense_score,
            n.spread_line, n.total_line, n.kicker_player_id, n.kicker_player_name, n.desc,
            {self._decision_sql()} actual_decision, p.recommendation model_recommendation
        """
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("ATTACH DATABASE ? AS prediction_cache", (str(prediction_database),))
            joined = (
                "nfl_data_1 n JOIN prediction_cache.fourth_down_predictions p "
                "ON p.game_id=n.game_id AND p.play_id=CAST(n.play_id AS INTEGER) "
                "AND p.model_version=?"
            )
            query_values = [model_version, *values, *recommendations]
            recommendation_clause = f"p.recommendation IN ({placeholders})"
            total = connection.execute(
                f"SELECT COUNT(*) FROM {joined} WHERE {where} AND {recommendation_clause}",
                query_values,
            ).fetchone()[0]
            rows = connection.execute(
                f"SELECT {columns} FROM {joined} WHERE {where} AND {recommendation_clause} "
                "ORDER BY n.season DESC, n.week DESC, n.game_id DESC, n.play_id DESC LIMIT ? OFFSET ?",
                [*query_values, limit, offset],
            ).fetchall()
            game_ids = list({row["game_id"] for row in rows})
            opening_kickers = {}
            if game_ids:
                game_placeholders = ",".join("?" for _ in game_ids)
                kickoff_rows = connection.execute(
                    f"SELECT game_id, posteam, MIN(play_id) FROM nfl_data_1 "
                    f"WHERE game_id IN ({game_placeholders}) AND COALESCE(kickoff_attempt, 0) = 1 "
                    "GROUP BY game_id", game_ids,
                ).fetchall()
                opening_kickers = {row[0]: row[1] for row in kickoff_rows}
        return total, [
            self._serialize(dict(row), opening_kickers.get(row["game_id"])) for row in rows
        ]

    def random(self, filters: ScenarioFilters):
        total, _ = self.search(filters, limit=1)
        if total == 0:
            return None
        _, rows = self.search(filters, limit=1, offset=random.SystemRandom().randrange(total))
        return rows[0]

    @staticmethod
    def _serialize(row: dict, opening_kicking_team: str | None = None) -> dict:
        home_has_ball = row["posteam"] == row["home_team"]
        spread = row.pop("spread_line")
        row["home_team_has_ball"] = home_has_ball
        row["possession_spread"] = float(spread if home_has_ball else -spread)
        row["pregame_total"] = float(row.pop("total_line"))
        row["opening_kicking_team"] = opening_kicking_team or row["home_team"]
        row["possession_team"] = row.pop("posteam")
        row["defensive_team"] = row.pop("defteam")
        return row
