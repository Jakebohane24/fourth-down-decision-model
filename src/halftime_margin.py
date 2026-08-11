"""Inference wrapper for the experimental first-half halftime-margin model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.go_model.post_whistle import ScrimmageState


class HalftimeMarginModel:
    def __init__(self, artifact_path: str | Path) -> None:
        artifact = joblib.load(artifact_path)
        self.model = artifact["model"]
        self.features = tuple(artifact["features"])
        self.model_name = artifact.get("model_name", "unknown")

    def predict(
        self, state: ScrimmageState, *, possession_spread: float,
        pregame_total: float,
    ) -> float:
        values = {
            "score_differential": state.score_differential,
            "game_seconds_remaining": state.game_seconds_remaining,
            "half_seconds_remaining": state.half_seconds_remaining,
            "qtr": state.qtr,
            "yardline_100": state.yardline_100,
            "down": state.down,
            "ydstogo": state.ydstogo,
            "goal_to_go": state.goal_to_go,
            "posteam_timeouts_remaining": state.possession_timeouts,
            "defteam_timeouts_remaining": state.defense_timeouts,
            "home_possession": state.home_possession,
            "possession_spread": possession_spread,
            "pregame_total": pregame_total,
            "score_time_to_half": (
                state.score_differential * state.half_seconds_remaining
            ),
            "field_position_time_to_half": (
                state.yardline_100 * state.half_seconds_remaining
            ),
        }
        frame = pd.DataFrame([values])
        return float(self.model.predict(frame[list(self.features)])[0])
