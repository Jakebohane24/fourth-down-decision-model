"""Serializable routed production-model containers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.go_model.post_whistle import ScrimmageState
from src.punt_model.data import PUNT_FEATURES, PUNT_OUTCOME_CLASSES
from src.wp.data import WP_FEATURES


SCORING_STATE_FEATURE = "scoring_state_index"
SCORE_TIME_INTERACTION_FEATURE = "score_time_interaction"


def scoring_state_index(score_differential: float) -> float:
    """Map a possession-relative score margin to the selected scoring-state scale."""
    margin = abs(float(score_differential))
    if margin == 0:
        magnitude = 0.0
    elif margin <= 3:
        magnitude = 1.0
    elif margin <= 8:
        magnitude = 2.0
    elif margin <= 11:
        magnitude = 3.0
    elif margin <= 15:
        magnitude = 4.0
    else:
        magnitude = margin / 3.5
    return magnitude if score_differential > 0 else -magnitude


def state_features(state: ScrimmageState, *, possession_spread: float, pregame_total: float) -> dict:
    return {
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
        SCORING_STATE_FEATURE: scoring_state_index(state.score_differential),
        SCORE_TIME_INTERACTION_FEATURE: (
            state.game_seconds_remaining * state.score_differential
        ),
    }


@dataclass
class QuarterRoutedWPModel:
    models: dict[int, object]
    features: tuple[str, ...] = tuple(WP_FEATURES)
    features_by_quarter: dict[int, tuple[str, ...]] | None = None

    def predict(self, state: ScrimmageState, *, possession_spread: float, pregame_total: float) -> float:
        frame = pd.DataFrame([state_features(
            state, possession_spread=possession_spread, pregame_total=pregame_total,
        )])
        # getattr keeps artifacts created before the feature list was serialized usable.
        quarter = min(4, state.qtr)
        features_by_quarter = getattr(self, "features_by_quarter", None)
        features = (
            features_by_quarter[quarter]
            if features_by_quarter is not None
            else getattr(self, "features", tuple(WP_FEATURES))
        )
        return float(self.models[quarter].predict_proba(frame[list(features)])[0, 1])


@dataclass
class HybridGoModel:
    global_model: object
    short_model: object
    classes: tuple[str, ...]
    yardline_100_cap: float | None = None
    use_ydstogo_band: bool = False

    def predict(self, features: dict) -> dict[str, float]:
        features = dict(features)
        if self.yardline_100_cap is not None:
            features["yardline_100"] = min(
                float(features["yardline_100"]), self.yardline_100_cap
            )
        if self.use_ydstogo_band:
            distance = float(features["ydstogo"])
            features["ydstogo_band"] = (
                "1_5" if distance <= 5 else "6_9" if distance <= 9 else "10_plus"
            )
        frame = pd.DataFrame([features])
        model = self.short_model if float(features["ydstogo"]) <= 2 else self.global_model
        values = model.predict_proba(frame)[0]
        return {name: float(values[i]) for i, name in enumerate(self.classes)}


@dataclass
class ProductionPuntModel:
    model: object

    def predict(self, features: dict) -> dict[str, float]:
        frame = pd.DataFrame([features])
        values = self.model.predict_proba(frame)[0]
        return {name: float(values[i]) for i, name in enumerate(PUNT_OUTCOME_CLASSES)}
