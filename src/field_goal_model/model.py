"""Production field-goal probability model with partially pooled kicker effects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

from src.field_goal_model.blocked import (
    apply_detailed_block_overlay, blocked_field_goal_scenarios,
)
from src.field_goal_model.duration import field_goal_duration_seconds


TAIL_START = 57
ZERO_DISTANCE = 70
GENERAL_PRIOR_SD = .10
LONG_EXTRA_PRIOR_SD = .40


def sigmoid(value):
    return 1 / (1 + np.exp(-np.asarray(value)))


def logit(probability):
    clipped = np.clip(probability, 1e-9, 1-1e-9)
    return np.log(clipped/(1-clipped))


def era_alpha_weight(distance):
    distance = np.asarray(distance, dtype=float)
    return np.where(distance <= 50, 1.0, np.clip((60-distance)/10, 0, 1))


def long_alpha_weight(distance):
    """Blend long-kick ability from zero at 45 to full at 50 yards."""
    return np.clip((np.asarray(distance, dtype=float)-45)/5, 0, 1)


def fit_weighted_offset(target, baseline_probability, weight) -> float:
    offset = logit(baseline_probability)
    weight = np.asarray(weight, dtype=float)
    alpha = 0.0
    for _ in range(100):
        probability = sigmoid(offset+weight*alpha)
        gradient = np.sum(weight*(probability-target))
        curvature = np.sum(weight**2*probability*(1-probability))
        step = gradient/max(curvature, 1e-12)
        alpha -= step
        if abs(step) < 1e-12:
            break
    return float(alpha)


def fit_kicker_effects(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    target = frame["made"].to_numpy()
    distance = frame["kick_distance"].to_numpy()
    design = np.column_stack([np.ones(len(frame)), long_alpha_weight(distance)])
    prior_precision = np.diag([1/GENERAL_PRIOR_SD**2, 1/LONG_EXTRA_PRIOR_SD**2])
    offset = logit(frame["baseline_probability"].to_numpy())
    coefficient = np.zeros(2)
    hessian = prior_precision.copy()
    for _ in range(100):
        probability = sigmoid(offset+design@coefficient)
        gradient = design.T@(probability-target)+prior_precision@coefficient
        variance = probability*(1-probability)
        hessian = design.T@(design*variance[:, None])+prior_precision
        step = np.linalg.solve(hessian, gradient)
        coefficient -= step
        if np.max(np.abs(step)) < 1e-12:
            break
    return coefficient, np.sqrt(np.diag(np.linalg.inv(hessian)))


def make_league_spline() -> Pipeline:
    return Pipeline([
        ("spline", SplineTransformer(
            n_knots=7, degree=3, knots="quantile", extrapolation="linear",
            include_bias=False,
        )),
        ("model", LogisticRegression(C=10, max_iter=2_000)),
    ])


@dataclass(frozen=True)
class KickerRating:
    kicker_id: str
    kicker_name: str
    attempts: int
    attempts_50_plus: int
    attempts_57_plus: int
    general_alpha: float
    long_extra_alpha: float
    posterior_sd_general: float
    posterior_sd_long_extra: float


class FieldGoalModel:
    """Current league curve, kicker effects, and physical outcome branches."""

    def fit(self, frame: pd.DataFrame) -> "FieldGoalModel":
        required = {
            "season", "kick_distance", "made", "kicker_player_id",
            "kicker_player_name",
        }
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"Missing field-goal columns: {missing}")
        historical = frame.loc[
            frame["season"].le(2023) & frame["kick_distance"].le(TAIL_START)
        ]
        self.league_model = make_league_spline().fit(
            historical[["kick_distance"]], historical["made"],
        )
        self.season_alphas = {}
        season_frames = []
        for season in [2024, 2025]:
            season_frame = frame.loc[
                frame["season"].eq(season) & frame["kick_distance"].lt(ZERO_DISTANCE)
            ].copy()
            supported = season_frame.loc[season_frame["kick_distance"].le(TAIL_START)]
            raw = self.league_model.predict_proba(supported[["kick_distance"]])[:, 1]
            alpha = fit_weighted_offset(
                supported["made"].to_numpy(), raw,
                era_alpha_weight(supported["kick_distance"].to_numpy()),
            )
            self.season_alphas[season] = alpha
            season_frame["baseline_probability"] = self._league_probability_for_alpha(
                season_frame["kick_distance"].to_numpy(), alpha,
            )
            season_frames.append(season_frame)
        self.current_alpha = self.season_alphas[2025]
        history = pd.concat(season_frames, ignore_index=True)
        self.kicker_ratings = {}
        for kicker_id, attempts in history.dropna(subset=["kicker_player_id"]).groupby("kicker_player_id"):
            coefficient, posterior_sd = fit_kicker_effects(attempts)
            names = attempts["kicker_player_name"].dropna()
            rating = KickerRating(
                kicker_id=str(kicker_id),
                kicker_name=str(names.iloc[-1]) if len(names) else str(kicker_id),
                attempts=len(attempts),
                attempts_50_plus=int(attempts["kick_distance"].ge(50).sum()),
                attempts_57_plus=int(attempts["kick_distance"].ge(57).sum()),
                general_alpha=float(coefficient[0]),
                long_extra_alpha=float(coefficient[1]),
                posterior_sd_general=float(posterior_sd[0]),
                posterior_sd_long_extra=float(posterior_sd[1]),
            )
            self.kicker_ratings[rating.kicker_id] = rating
        return self

    def _league_probability_for_alpha(self, distance, alpha: float) -> np.ndarray:
        distance = np.asarray(distance, dtype=float)
        clipped_distance = np.minimum(distance, TAIL_START)
        raw = self.league_model.predict_proba(
            pd.DataFrame({"kick_distance": clipped_distance})
        )[:, 1]
        supported = sigmoid(logit(raw)+era_alpha_weight(clipped_distance)*alpha)
        anchor_raw = self.league_model.predict_proba(
            pd.DataFrame({"kick_distance": [TAIL_START]})
        )[0, 1]
        anchor = float(sigmoid(
            logit(anchor_raw)+era_alpha_weight(np.array([TAIL_START]))[0]*alpha
        ))
        probability = supported.copy()
        tail = distance > TAIL_START
        probability[tail] = anchor*np.clip(
            (ZERO_DISTANCE-distance[tail])/(ZERO_DISTANCE-TAIL_START), 0, 1,
        )
        probability[distance >= ZERO_DISTANCE] = 0
        return probability

    def league_probability(self, kick_distance) -> np.ndarray:
        return self._league_probability_for_alpha(kick_distance, self.current_alpha)

    def kicker_probability(self, kick_distance, kicker_id: str | None = None) -> np.ndarray:
        distance = np.atleast_1d(np.asarray(kick_distance, dtype=float))
        probability = self.league_probability(distance)
        rating = self.kicker_ratings.get(str(kicker_id)) if kicker_id is not None else None
        if rating is not None:
            adjustment = (
                rating.general_alpha
                + rating.long_extra_alpha*long_alpha_weight(distance)
            )
            nonzero = probability > 0
            probability[nonzero] = sigmoid(logit(probability[nonzero])+adjustment[nonzero])
        return probability

    def predict(
        self, *, kick_distance: float, kicker_id: str | None = None,
        defense_own_yard_at_scrimmage: float | None = None,
    ) -> dict:
        if kick_distance < 15:
            raise ValueError("kick_distance must be at least 15 yards")
        if defense_own_yard_at_scrimmage is None:
            defense_own_yard_at_scrimmage = kick_distance-18
        unblocked_make = float(self.kicker_probability([kick_distance], kicker_id)[0])
        probabilities = apply_detailed_block_overlay(
            unblocked_make, defense_own_yard_at_scrimmage,
        )
        scenarios = {
            item.name: item
            for item in blocked_field_goal_scenarios(defense_own_yard_at_scrimmage)
        }
        outcomes = []
        for name, probability in probabilities.items():
            outcome = {
                "name": name, "probability": float(probability),
                "duration_seconds": field_goal_duration_seconds(
                    name, kick_distance=kick_distance,
                ),
            }
            if name in scenarios:
                outcome.update({
                    "possession": scenarios[name].possession,
                    "next_own_yard": scenarios[name].next_own_yard,
                })
            outcomes.append(outcome)
        rating = self.kicker_ratings.get(str(kicker_id)) if kicker_id is not None else None
        return {
            "kick_distance": float(kick_distance),
            "kicker_id": kicker_id,
            "known_kicker": rating is not None,
            "unblocked_make_probability": unblocked_make,
            "outcomes": outcomes,
        }

    def ratings_table(self) -> list[dict]:
        return [asdict(value) for value in self.kicker_ratings.values()]

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)

    @classmethod
    def load(cls, path: str | Path) -> "FieldGoalModel":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("Artifact is not a FieldGoalModel")
        return model
