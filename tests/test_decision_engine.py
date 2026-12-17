import pytest

from api.schemas import DecisionRequest
from src.decision_engine import DecisionEngine


@pytest.fixture
def state() -> DecisionRequest:
    return DecisionRequest(
        possession_team="BUF",
        defensive_team="KC",
        yardline_100=38,
        yards_to_go=2,
        score_differential=-3,
        game_seconds_remaining=420,
        possession_timeouts=2,
        defense_timeouts=3,
        home_team_has_ball=False,
    )


def test_action_outcomes_and_recommendation_are_complete(state: DecisionRequest) -> None:
    result = DecisionEngine().decide(state)

    assert {action.action for action in result.actions} == {"go", "field_goal", "punt"}
    assert result.recommendation in {"go", "field_goal", "punt"}
    assert result.validated is True
    for action in result.actions:
        assert sum(item.probability for item in action.outcomes) == pytest.approx(1)
        expected = sum(
            item.probability * item.resulting_win_probability
            for item in action.outcomes
        )
        assert action.expected_win_probability == pytest.approx(expected)


def test_first_half_halftime_margin_evaluates_every_action(state: DecisionRequest) -> None:
    request = state.model_copy(update={"game_seconds_remaining": 1900})
    values = DecisionEngine().evaluate_halftime_margin(request)
    assert set(values) == {"go", "field_goal", "punt"}
    assert all(isinstance(value, float) for value in values.values())


def test_q2_decision_uses_halftime_margin_objective(state: DecisionRequest) -> None:
    request = state.model_copy(update={"game_seconds_remaining": 1900})
    result = DecisionEngine().decide(request)
    assert result.decision_objective == "halftime_margin"
    assert result.break_even_conversion_probability is None
    assert all(action.expected_halftime_margin is not None for action in result.actions)
    assert result.recommendation == max(
        result.actions, key=lambda action: action.expected_halftime_margin
    ).action


@pytest.mark.parametrize("clock", [3200, 2701, 2700, 1801])
def test_first_half_policy_and_branches(state, clock):
    request = state.model_copy(update={"game_seconds_remaining": clock, "yardline_100": 35,
        "score_differential": -2, "home_team_has_ball": True, "defense_timeouts": 1})
    engine = DecisionEngine()
    result = engine.decide(request)
    reference = engine.evaluate_halftime_margin(request)
    assert result.decision_objective == "halftime_margin"
    assert result.recommendation == max(reference, key=reference.get)
    assert result.timeout_after_conversion_wp_gain is None
    assert result.break_even_conversion_probability is None
    for action in result.actions:
        assert action.expected_halftime_margin == pytest.approx(reference[action.action])
    if clock == 3200:
        assert result.recommendation == "go"
        assert max(result.actions, key=lambda a: a.expected_win_probability).action == "field_goal"


@pytest.mark.parametrize("clock", [1800, 900])
def test_second_half_uses_wp(state, clock):
    result = DecisionEngine().decide(state.model_copy(update={"game_seconds_remaining": clock}))
    assert result.decision_objective == "win_probability"
    assert all(a.expected_halftime_margin is None for a in result.actions)
    assert result.recommendation == max(result.actions, key=lambda a: a.expected_win_probability).action


def test_shorter_distance_increases_prototype_go_value(state: DecisionRequest) -> None:
    engine = DecisionEngine()
    short = engine.decide(state)
    long_state = state.model_copy(update={"yards_to_go": 8})
    long = engine.decide(long_state)

    short_go = next(item for item in short.actions if item.action == "go")
    long_go = next(item for item in long.actions if item.action == "go")
    assert short_go.expected_win_probability > long_go.expected_win_probability


def test_go_runoff_modes_change_converted_clock_state(state: DecisionRequest) -> None:
    engine = DecisionEngine()
    results = {
        mode: engine.decide(state.model_copy(update={"go_runoff_mode": mode}))
        for mode in ("long", "short", "timeout", "stopped")
    }
    converted_wp = {
        mode: next(
            outcome.resulting_win_probability
            for action in result.actions if action.action == "go"
            for outcome in action.outcomes if outcome.outcome == "converted, no touchdown"
        )
        for mode, result in results.items()
    }
    assert len(set(converted_wp.values())) > 1


def test_clock_stopped_mode_has_no_post_play_runoff(state: DecisionRequest) -> None:
    outcome = next(
        item for item in DecisionEngine().models.go_outcomes(
            state.model_copy(update={"go_runoff_mode": "stopped"})
        )
        if item.name == "converted, no touchdown"
    )
    assert outcome.clock_stopped is True
    assert outcome.post_play_runoff_seconds == 0


def test_timeout_flag_requires_an_available_timeout(state: DecisionRequest) -> None:
    engine = DecisionEngine()
    without_timeout = engine.decide(state.model_copy(update={"possession_timeouts": 0}))
    assert without_timeout.timeout_after_conversion_recommended is False
    assert without_timeout.timeout_after_conversion_wp_gain is None


def test_timeout_flag_uses_one_percentage_point_threshold(state: DecisionRequest) -> None:
    result = DecisionEngine().decide(state)
    gain = result.timeout_after_conversion_wp_gain
    assert gain is not None
    assert result.timeout_after_conversion_recommended == (gain >= .01)


def test_goal_to_go_requires_goal_line_to_be_the_line_to_gain():
    engine = DecisionEngine()
    ordinary = DecisionRequest(
        possession_team="BUF", defensive_team="KC", yardline_100=8,
        yards_to_go=1, score_differential=0, game_seconds_remaining=900,
        possession_timeouts=3, defense_timeouts=3, home_team_has_ball=True,
    )
    goal_to_go = ordinary.model_copy(update={"yards_to_go": 8})
    ordinary_probabilities = engine.models.go_outcomes(ordinary)
    goal_to_go_probabilities = engine.models.go_outcomes(goal_to_go)
    ordinary_td = next(x.probability for x in ordinary_probabilities if x.name == "touchdown")
    goal_to_go_td = next(x.probability for x in goal_to_go_probabilities if x.name == "touchdown")
    assert ordinary_td < goal_to_go_td


def test_goal_to_go_moves_non_touchdown_conversion_mass_to_touchdown():
    engine = DecisionEngine()
    request = DecisionRequest(
        possession_team="BUF", defensive_team="KC", yardline_100=4,
        yards_to_go=4, score_differential=0, game_seconds_remaining=1900,
        possession_timeouts=3, defense_timeouts=3, home_team_has_ball=True,
    )
    outcomes = engine.models.go_outcomes(request)
    converted = next(
        outcome for outcome in outcomes if outcome.name == "converted, no touchdown"
    )
    touchdown = next(outcome for outcome in outcomes if outcome.name == "touchdown")
    assert converted.probability == 0
    assert touchdown.probability > 0
    assert sum(outcome.probability for outcome in outcomes) == pytest.approx(1)

    decision = engine.decide(request)
    assert decision.timeout_after_conversion_recommended is False
    assert decision.timeout_after_conversion_wp_gain is None
