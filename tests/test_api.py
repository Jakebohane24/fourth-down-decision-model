from fastapi.testclient import TestClient

from api.main import create_app


client = TestClient(create_app())


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_decision_endpoint() -> None:
    response = client.post(
        "/decisions",
        json={
            "possession_team": "BUF",
            "defensive_team": "KC",
            "yardline_100": 38,
            "yards_to_go": 2,
            "score_differential": -3,
            "game_seconds_remaining": 420,
            "possession_timeouts": 2,
            "defense_timeouts": 3,
            "home_team_has_ball": False,
        },
    )
    assert response.status_code == 200
    assert len(response.json()["actions"]) == 3
    assert response.json()["validated"] is True


def test_scenario_search_and_random_game() -> None:
    response = client.get(
        "/scenarios?season_from=2024&season_to=2025&quarter=4&ydstogo_max=2&limit=3"
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] >= len(payload["scenarios"]) > 0
    assert all(item["qtr"] == 4 and item["ydstogo"] <= 2 for item in payload["scenarios"])

    random_response = client.get("/scenarios/random?season_from=2024&season_to=2025")
    assert random_response.status_code == 200
    scenario = random_response.json()
    assert scenario["actual_decision"] in {"go", "field_goal", "punt"}
    assert scenario["opening_kicking_team"] in {
        scenario["home_team"], scenario["away_team"]
    }


def test_random_game_filters_use_clock_time_within_quarter() -> None:
    response = client.get(
        "/scenarios/random?quarter=1&quarter=2&score_diff_min=-3&score_diff_max=3"
        "&clock_seconds_min=120&clock_seconds_max=300"
    )
    assert response.status_code == 200
    scenario = response.json()
    assert scenario["qtr"] in {1, 2}
    assert -3 <= scenario["score_differential"] <= 3
    shown_clock = scenario["game_seconds_remaining"] - (4-scenario["qtr"])*900
    assert 120 <= shown_clock <= 300


def test_explorer_filters_use_clock_time_within_quarter() -> None:
    response = client.get(
        "/scenarios?quarter=2&clock_seconds_min=120&clock_seconds_max=180&limit=20"
    )
    assert response.status_code == 200
    scenarios = response.json()["scenarios"]
    assert scenarios
    for scenario in scenarios:
        shown_clock = scenario["game_seconds_remaining"] - 1800
        assert 120 <= shown_clock <= 180
