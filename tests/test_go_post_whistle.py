from src.go_model.post_whistle import (
    ScrimmageState,
    build_long_runoff_states,
    build_quick_runoff_states,
    build_timeout_states,
    build_zero_runoff_states,
)


def state(**updates):
    values = dict(
        possession_team="BUF", defensive_team="KC", home_team="BUF",
        yardline_100=40, down=4, ydstogo=2, score_differential=3,
        qtr=1, game_seconds_remaining=2703, half_seconds_remaining=903,
        possession_timeouts=2, defense_timeouts=3,
    )
    values.update(updates)
    return ScrimmageState(**values)


def test_ordinary_conversion_builds_first_down_at_whistle_clock():
    result = build_zero_runoff_states(
        state(game_seconds_remaining=2800, half_seconds_remaining=1000),
        outcome="converted_non_touchdown", representative_yards=4,
        representative_play_seconds=5, second_half_receiving_team="KC",
    )
    next_state = result.states[0].state
    assert (next_state.yardline_100, next_state.down, next_state.ydstogo) == (36, 1, 10)
    assert next_state.game_seconds_remaining == 2795


def test_failure_switches_possession_and_perspective():
    result = build_zero_runoff_states(
        state(), outcome="failed", representative_yards=1,
        representative_play_seconds=2, second_half_receiving_team="KC",
    )
    next_state = result.states[0].state
    assert next_state.possession_team == "KC"
    assert next_state.yardline_100 == 61
    assert next_state.score_differential == -3
    assert next_state.possession_timeouts == 3


def test_first_and_third_quarter_roll_to_next_quarter():
    q1 = build_zero_runoff_states(
        state(), outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=4, second_half_receiving_team="KC",
    ).states[0].state
    q3 = build_zero_runoff_states(
        state(qtr=3, game_seconds_remaining=903, half_seconds_remaining=903),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=4, second_half_receiving_team="KC",
    ).states[0].state
    assert (q1.qtr, q1.game_seconds_remaining, q1.half_seconds_remaining) == (2, 2700, 900)
    assert (q3.qtr, q3.game_seconds_remaining, q3.half_seconds_remaining) == (4, 900, 900)


def test_halftime_uses_known_receiver_own_30_and_resets_timeouts():
    result = build_zero_runoff_states(
        state(qtr=2, game_seconds_remaining=1802, half_seconds_remaining=2),
        outcome="failed", representative_yards=0,
        representative_play_seconds=4, second_half_receiving_team="BUF",
    )
    next_state = result.states[0].state
    assert (next_state.qtr, next_state.game_seconds_remaining) == (3, 1800)
    assert (next_state.possession_team, next_state.yardline_100) == ("BUF", 70)
    assert (next_state.possession_timeouts, next_state.defense_timeouts) == (3, 3)


def test_regulation_end_is_terminal_or_overtime_mixture():
    terminal = build_zero_runoff_states(
        state(qtr=4, game_seconds_remaining=2, half_seconds_remaining=2),
        outcome="failed", representative_yards=0,
        representative_play_seconds=4, second_half_receiving_team="KC",
    )
    assert terminal.kind == "terminal"
    assert terminal.terminal_wp == 1

    overtime = build_zero_runoff_states(
        state(qtr=4, game_seconds_remaining=2, half_seconds_remaining=2,
              score_differential=0),
        outcome="failed", representative_yards=0,
        representative_play_seconds=4, second_half_receiving_team="KC",
    )
    assert overtime.kind == "overtime_mixture"
    assert [branch.probability for branch in overtime.states] == [0.5, 0.5]
    assert all(branch.state.yardline_100 == 70 for branch in overtime.states)


def test_quick_runoff_stops_at_two_minute_warning():
    # Five-second play: snap at 2:12, whistle at 2:07, then a nominal 15-second runoff.
    result = build_quick_runoff_states(
        state(qtr=4, game_seconds_remaining=132, half_seconds_remaining=132),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=5, second_half_receiving_team="KC",
    )
    next_state = result.states[0].state
    assert next_state.game_seconds_remaining == 120
    assert next_state.half_seconds_remaining == 120


def test_play_crossing_warning_has_no_post_whistle_runoff():
    # A play crossing the warning ends at 1:57; the official timeout occurs there.
    result = build_quick_runoff_states(
        state(qtr=4, game_seconds_remaining=122, half_seconds_remaining=122),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=5, second_half_receiving_team="KC",
    )
    assert result.states[0].state.game_seconds_remaining == 117


def test_quick_runoff_can_end_period_but_does_not_run_in_new_period():
    result = build_quick_runoff_states(
        state(qtr=1, game_seconds_remaining=2710, half_seconds_remaining=910),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=2, second_half_receiving_team="KC",
    )
    next_state = result.states[0].state
    assert (next_state.qtr, next_state.game_seconds_remaining) == (2, 2700)


def test_failed_attempt_never_receives_quick_runoff():
    zero = build_zero_runoff_states(
        state(game_seconds_remaining=2800, half_seconds_remaining=1000),
        outcome="failed", representative_yards=0,
        representative_play_seconds=4, second_half_receiving_team="KC",
    )
    quick = build_quick_runoff_states(
        state(game_seconds_remaining=2800, half_seconds_remaining=1000),
        outcome="failed", representative_yards=0,
        representative_play_seconds=4, second_half_receiving_team="KC",
    )
    assert quick == zero


def test_long_runoff_uses_35_seconds_and_respects_warning():
    ordinary = build_long_runoff_states(
        state(qtr=4, game_seconds_remaining=300, half_seconds_remaining=300),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=5, second_half_receiving_team="KC",
    )
    warning = build_long_runoff_states(
        state(qtr=4, game_seconds_remaining=145, half_seconds_remaining=145),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=5, second_half_receiving_team="KC",
    )
    assert ordinary.states[0].state.game_seconds_remaining == 260
    assert warning.states[0].state.game_seconds_remaining == 120


def test_timeout_uses_one_second_and_one_timeout():
    result = build_timeout_states(
        state(qtr=4, game_seconds_remaining=300, half_seconds_remaining=300,
              possession_timeouts=2),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=5, second_half_receiving_team="KC",
    )
    next_state = result.states[0].state
    assert next_state.game_seconds_remaining == 294
    assert next_state.possession_timeouts == 1


def test_timeout_is_preserved_when_warning_stops_clock():
    result = build_timeout_states(
        state(qtr=4, game_seconds_remaining=126, half_seconds_remaining=126,
              possession_timeouts=2),
        outcome="converted_non_touchdown", representative_yards=3,
        representative_play_seconds=5, second_half_receiving_team="KC",
    )
    next_state = result.states[0].state
    assert next_state.game_seconds_remaining == 120
    assert next_state.possession_timeouts == 2
