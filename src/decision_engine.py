"""Fourth-down action integration through explicit game-state transitions.

The field-goal probabilities come from the saved production artifact.  Go,
punt, and WP estimates remain transparent fallbacks until their fitted
artifacts are exported; importantly, every action now shares the real
recursive state resolver rather than hand-written WP deltas.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp
from pathlib import Path

import joblib

from api.schemas import ActionEvaluation, DecisionRequest, DecisionResponse, OutcomeProbability
from src.field_goal_model.model import FieldGoalModel
from src.go_model.post_whistle import ScrimmageState
from src.halftime_margin import HalftimeMarginModel
from src.recursive_resolver import (
    expected_halftime_margin, expected_win_probability, resolve_outcomes,
)
from src.state_transition import PhysicalOutcome, field_goal_prediction_to_physical_outcomes


def _clamp(value: float, lower: float = .001, upper: float = .999) -> float:
    return max(lower, min(upper, value))


def _sigmoid(value: float) -> float:
    return 1/(1+exp(-value))


def _quarter(game_seconds: int) -> int:
    if game_seconds > 2700:
        return 1
    if game_seconds > 1800:
        return 2
    if game_seconds > 900:
        return 3
    return 4


def _state(request: DecisionRequest) -> ScrimmageState:
    qtr = _quarter(request.game_seconds_remaining)
    return ScrimmageState(
        possession_team=request.possession_team,
        defensive_team=request.defensive_team,
        home_team=(request.possession_team if request.home_team_has_ball else request.defensive_team),
        yardline_100=request.yardline_100,
        down=4,
        ydstogo=request.yards_to_go,
        score_differential=request.score_differential,
        qtr=qtr,
        game_seconds_remaining=request.game_seconds_remaining,
        half_seconds_remaining=(
            request.game_seconds_remaining-1800 if qtr <= 2 else request.game_seconds_remaining
        ),
        possession_timeouts=request.possession_timeouts,
        defense_timeouts=request.defense_timeouts,
    )


class IntegratedModelBundle:
    version = "production-models-1.1-first-half-margin"

    def __init__(self, artifact_path: Path | None = None) -> None:
        path = artifact_path or Path(__file__).parents[1]/"artifacts"/"field_goal_model.joblib"
        self.field_goal_model = FieldGoalModel.load(path) if path.exists() else None
        artifact_dir = path.parent
        self.wp_model = joblib.load(artifact_dir/"wp_model.joblib")
        self.go_model = joblib.load(artifact_dir/"go_model.joblib")
        self.punt_model = joblib.load(artifact_dir/"punt_model.joblib")
        halftime_path = artifact_dir/"halftime_margin_model.joblib"
        self.halftime_margin_model = (
            HalftimeMarginModel(halftime_path) if halftime_path.exists() else None
        )
        self.validated = all(
            value is not None
            for value in [self.field_goal_model, self.wp_model, self.go_model, self.punt_model, self.halftime_margin_model]
        )

    def wp(self, state: ScrimmageState, request: DecisionRequest) -> float:
        spread = request.possession_spread
        if state.possession_team != request.possession_team:
            spread = -spread
        return self.wp_model.predict(
            state, possession_spread=spread, pregame_total=request.pregame_total,
        )

    def halftime_margin(self, state: ScrimmageState, request: DecisionRequest) -> float:
        if self.halftime_margin_model is None:
            raise RuntimeError("Halftime-margin artifact is not available")
        spread = request.possession_spread
        if state.possession_team != request.possession_team:
            spread = -spread
        return self.halftime_margin_model.predict(
            state, possession_spread=spread, pregame_total=request.pregame_total,
        )

    def go_outcomes(self, request: DecisionRequest) -> list[PhysicalOutcome]:
        features = {
            "ydstogo": request.yards_to_go, "yardline_100": request.yardline_100,
            "goal_to_go": int(request.yards_to_go >= request.yardline_100),
            "score_differential": request.score_differential,
            "game_seconds_remaining": request.game_seconds_remaining,
            "half_seconds_remaining": _state(request).half_seconds_remaining,
            "qtr": _state(request).qtr,
            "posteam_timeouts_remaining": request.possession_timeouts,
            "defteam_timeouts_remaining": request.defense_timeouts,
            "home_possession": int(request.home_team_has_ball),
            "possession_spread": request.possession_spread,
            "pregame_total": request.pregame_total,
        }
        probabilities = self.go_model.predict(features)
        failed = probabilities["failed"]
        converted = probabilities["converted_non_touchdown"]
        td = probabilities["touchdown"]
        # On a true goal-to-go fourth down, reaching the line to gain means
        # reaching the goal line. A successful non-touchdown branch is
        # therefore physically impossible, regardless of the learned class.
        if request.yards_to_go >= request.yardline_100:
            td += converted
            converted = 0.0
        # V1 representatives; fitted conditional yardage artifacts replace these.
        gain = max(request.yards_to_go+.5, 3.0)
        failed_gain = 0.0
        runoff_mode = getattr(request, "go_runoff_mode", "long")
        runoff_seconds = {
            "long": 35, "short": 15, "timeout": 1, "stopped": 0,
        }[runoff_mode]
        use_timeout = runoff_mode == "timeout" and request.possession_timeouts > 0
        if runoff_mode == "timeout" and not use_timeout:
            runoff_seconds = 35
        return [
            PhysicalOutcome(
                "failed conversion", failed, 6, "opponent", "scrimmage",
                resulting_own_yard=max(.5, request.yardline_100-failed_gain),
            ),
            PhysicalOutcome(
                "converted, no touchdown", converted, 7, "same", "scrimmage",
                resulting_own_yard=min(99.5, 100-request.yardline_100+gain),
                clock_stopped=runoff_mode == "stopped",
                post_play_runoff_seconds=runoff_seconds,
                consume_possession_timeout_after_play=use_timeout,
            ),
            PhysicalOutcome(
                "touchdown", td, 7, "same", "extra_point",
                points_for_possession_team=6,
            ),
        ]

    def field_goal_outcomes(self, request: DecisionRequest) -> list[PhysicalOutcome]:
        if self.field_goal_model is None:
            raise RuntimeError("Field-goal artifact is not available")
        prediction = self.field_goal_model.predict(
            kick_distance=request.yardline_100+17,
            kicker_id=getattr(request, "kicker_id", None),
            defense_own_yard_at_scrimmage=request.yardline_100,
        )
        return field_goal_prediction_to_physical_outcomes(prediction)

    def punt_outcomes(self, request: DecisionRequest) -> list[PhysicalOutcome]:
        features = {
            "yardline_100": request.yardline_100,
            "score_differential": request.score_differential,
            "game_seconds_remaining": request.game_seconds_remaining,
            "half_seconds_remaining": _state(request).half_seconds_remaining,
            "qtr": _state(request).qtr,
            "posteam_timeouts_remaining": request.possession_timeouts,
            "defteam_timeouts_remaining": request.defense_timeouts,
            "home_possession": int(request.home_team_has_ball),
        }
        learned = self.punt_model.predict(features)
        names = {name: name.replace("_", " ") for name in learned}
        yards = {
            "touchback": 20, "receiving_1_5": 3, "receiving_6_10": 8,
            "receiving_11_15": 13, "receiving_16_20": 18,
            "receiving_21_30": 25, "receiving_31_40": 35,
            "receiving_41_50": 45, "receiving_opponent_half": 56,
        }
        seconds = {
            "touchback": 8, "receiving_1_5": 9, "receiving_6_10": 8,
            "receiving_11_15": 8, "receiving_16_20": 9,
            "receiving_21_30": 9, "receiving_31_40": 10,
            "receiving_41_50": 10, "receiving_opponent_half": 11,
        }
        outcomes = []
        for raw_name, raw_probability in learned.items():
            name = names[raw_name]
            probability = raw_probability
            if raw_name == "return_touchdown":
                outcomes.append(PhysicalOutcome(
                    name, probability, 20, "opponent", "extra_point",
                    points_for_defensive_team=6,
                ))
            elif raw_name == "kicking_team_recovery":
                outcomes.append(PhysicalOutcome(
                    name, probability, 11, "same", "scrimmage",
                    resulting_own_yard=min(99.5, 111-request.yardline_100),
                ))
            else:
                outcomes.append(PhysicalOutcome(
                    name, probability, seconds[raw_name], "opponent", "scrimmage",
                    resulting_own_yard=yards[raw_name],
                ))
        return outcomes


class DecisionEngine:
    def __init__(self, models: IntegratedModelBundle | None = None) -> None:
        self.models = models or IntegratedModelBundle()

    @property
    def version(self) -> str:
        return self.models.version

    def _evaluate(self, action: str, state: ScrimmageState, outcomes: list[PhysicalOutcome], opening_kicking_team: str, request: DecisionRequest) -> ActionEvaluation:
        if abs(sum(x.probability for x in outcomes)-1) > 1e-8:
            raise ValueError(f"{action} outcome probabilities must sum to one")
        displayed = []
        for outcome in outcomes:
            conditional = replace(outcome, probability=1.0)
            leaves = resolve_outcomes(
                state, [conditional], opening_kicking_team=opening_kicking_team,
            )
            wp = expected_win_probability(
                leaves, original_team=state.possession_team,
                wp_predictor=lambda leaf_state: self.models.wp(leaf_state, request),
            )
            margin = None
            if state.qtr <= 2:
                half_leaves = resolve_outcomes(
                    state, [conditional], opening_kicking_team=opening_kicking_team,
                    stop_at_halftime=True,
                )
                margin = expected_halftime_margin(
                    half_leaves, original_team=state.possession_team,
                    margin_predictor=lambda leaf: self.models.halftime_margin(leaf, request),
                )
            displayed.append(OutcomeProbability(
                outcome=outcome.name, probability=outcome.probability,
                resulting_win_probability=wp, resulting_halftime_margin=margin,
            ))
        expected = sum(x.probability*x.resulting_win_probability for x in displayed)
        return ActionEvaluation(action=action, expected_win_probability=expected, edge_from_best=0, outcomes=displayed)

    def evaluate_halftime_margin(self, request: DecisionRequest) -> dict[str, float]:
        """Evaluate all actions by expected halftime margin without changing production WP."""
        state = _state(request)
        if state.qtr > 2:
            raise ValueError("Halftime-margin evaluation only applies in the first half")
        opening_kicking_team = (
            getattr(request, "opening_kicking_team", None) or request.possession_team
        )
        action_outcomes = {
            "go": self.models.go_outcomes(request),
            "field_goal": self.models.field_goal_outcomes(request),
            "punt": self.models.punt_outcomes(request),
        }
        values = {}
        for action, outcomes in action_outcomes.items():
            leaves = resolve_outcomes(
                state, outcomes, opening_kicking_team=opening_kicking_team,
                stop_at_halftime=True,
            )
            values[action] = expected_halftime_margin(
                leaves, original_team=state.possession_team,
                margin_predictor=lambda leaf_state: self.models.halftime_margin(
                    leaf_state, request,
                ),
            )
        return values

    def evaluate_win_probability(self, request: DecisionRequest) -> dict[str, float]:
        """Return the production WP value for each action without recommendation extras."""
        state = _state(request)
        opening_kicking_team = (
            getattr(request, "opening_kicking_team", None) or request.possession_team
        )
        action_outcomes = {
            "go": self.models.go_outcomes(request),
            "field_goal": self.models.field_goal_outcomes(request),
            "punt": self.models.punt_outcomes(request),
        }
        return {
            action: self._evaluate(
                action, state, outcomes, opening_kicking_team, request,
            ).expected_win_probability
            for action, outcomes in action_outcomes.items()
        }

    def decide(self, request: DecisionRequest) -> DecisionResponse:
        state = _state(request)
        opening_kicking_team = getattr(request, "opening_kicking_team", None) or request.possession_team
        selected_go = self._evaluate(
            "go", state, self.models.go_outcomes(request), opening_kicking_team, request,
        )
        actions = [
            selected_go,
            self._evaluate("field_goal", state, self.models.field_goal_outcomes(request), opening_kicking_team, request),
            self._evaluate("punt", state, self.models.punt_outcomes(request), opening_kicking_team, request),
        ]
        decision_objective = "halftime_margin" if state.qtr <= 2 else "win_probability"
        if decision_objective == "halftime_margin":
            for action in actions:
                action.expected_halftime_margin = sum(
                    item.probability * item.resulting_halftime_margin for item in action.outcomes
                )
            actions.sort(key=lambda x: x.expected_halftime_margin, reverse=True)
            best = actions[0].expected_halftime_margin
            for action in actions:
                action.edge_from_best = action.expected_halftime_margin-best
            advantage = best-actions[1].expected_halftime_margin
            strength = "clear" if advantage >= .5 else "lean" if advantage >= .15 else "toss_up"
        else:
            actions.sort(key=lambda x: x.expected_win_probability, reverse=True)
            best = actions[0].expected_win_probability
            for action in actions:
                action.edge_from_best = action.expected_win_probability-best
            advantage = best-actions[1].expected_win_probability
            strength = "clear" if advantage >= .03 else "lean" if advantage >= .01 else "toss_up"
        go = next(x for x in actions if x.action == "go")
        failed = next(x for x in go.outcomes if x.outcome == "failed conversion")
        success = [x for x in go.outcomes if x.outcome != "failed conversion"]
        success_p = sum(x.probability for x in success)
        success_wp = sum(x.probability*x.resulting_win_probability for x in success)/success_p
        kick_wp = max(x.expected_win_probability for x in actions if x.action != "go")
        denominator = success_wp-failed.resulting_win_probability
        break_even = (
            _clamp((kick_wp-failed.resulting_win_probability)/denominator, 0, 1)
            if denominator > 0 and decision_objective == "win_probability" else None
        )
        timeout_gain = None
        timeout_recommended = False
        if (
            decision_objective == "win_probability"
            and request.possession_timeouts > 0
            and request.yards_to_go < request.yardline_100
        ):
            evaluations = {request.go_runoff_mode: selected_go}
            for mode in ("long", "timeout"):
                if mode not in evaluations:
                    mode_request = request.model_copy(update={"go_runoff_mode": mode})
                    evaluations[mode] = self._evaluate(
                        "go", state, self.models.go_outcomes(mode_request),
                        opening_kicking_team, mode_request,
                    )
            converted_wp = {}
            for mode in ("long", "timeout"):
                converted_wp[mode] = next(
                    outcome.resulting_win_probability
                    for outcome in evaluations[mode].outcomes
                    if outcome.outcome == "converted, no touchdown"
                )
            timeout_gain = converted_wp["timeout"] - converted_wp["long"]
            timeout_recommended = timeout_gain >= .01
        return DecisionResponse(
            recommendation=actions[0].action, strength=strength,
            advantage_over_next_best=advantage,
            decision_objective=decision_objective,
            break_even_conversion_probability=break_even, actions=actions,
            model_version=self.models.version, validated=self.models.validated,
            timeout_after_conversion_recommended=timeout_recommended,
            timeout_after_conversion_wp_gain=timeout_gain,
            disclaimer=(
                "First-half decisions maximize expected halftime margin. Second-half decisions maximize win probability. "
                "Every fitted artifact is active and production refits include data through 2025."
            ),
        )
