"""Validated contracts shared by the decision API and its clients."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


Action = Literal["go", "field_goal", "punt"]


class HealthResponse(BaseModel):
    status: str
    service: str


class DecisionRequest(BaseModel):
    possession_team: str = Field(min_length=2, max_length=3, examples=["BUF"])
    defensive_team: str = Field(min_length=2, max_length=3, examples=["KC"])
    yardline_100: float = Field(gt=0, le=99, description="Yards from opponent end zone")
    yards_to_go: float = Field(gt=0, le=40)
    score_differential: int = Field(ge=-50, le=50)
    game_seconds_remaining: int = Field(ge=0, le=3600)
    possession_timeouts: int = Field(ge=0, le=3)
    defense_timeouts: int = Field(ge=0, le=3)
    home_team_has_ball: bool
    opening_kicking_team: str | None = Field(
        default=None, min_length=2, max_length=3,
        description="Team that kicked the opening kickoff; it receives after halftime",
    )
    kicker_id: str | None = Field(default=None, description="nflverse kicker player ID")
    possession_spread: float = Field(default=0, ge=-30, le=30)
    pregame_total: float = Field(default=44.5, ge=20, le=80)
    go_runoff_mode: Literal["long", "short", "timeout", "stopped"] = "long"

    @model_validator(mode="after")
    def teams_must_differ(self) -> "DecisionRequest":
        self.possession_team = self.possession_team.upper()
        self.defensive_team = self.defensive_team.upper()
        if self.possession_team == self.defensive_team:
            raise ValueError("possession_team and defensive_team must differ")
        if self.opening_kicking_team is not None:
            self.opening_kicking_team = self.opening_kicking_team.upper()
            if self.opening_kicking_team not in {self.possession_team, self.defensive_team}:
                raise ValueError("opening_kicking_team must be one of the two teams")
        return self


class OutcomeProbability(BaseModel):
    outcome: str
    probability: float = Field(ge=0, le=1)
    resulting_halftime_margin: float | None = None
    resulting_win_probability: float = Field(ge=0, le=1)


class ActionEvaluation(BaseModel):
    action: Action
    expected_win_probability: float = Field(ge=0, le=1)
    expected_halftime_margin: float | None = None
    edge_from_best: float = Field(le=0)
    outcomes: list[OutcomeProbability]


class DecisionResponse(BaseModel):
    recommendation: Action
    strength: Literal["clear", "lean", "toss_up"]
    advantage_over_next_best: float = Field(ge=0)
    decision_objective: Literal["win_probability", "halftime_margin"] = "win_probability"
    break_even_conversion_probability: float | None = Field(default=None, ge=0, le=1)
    actions: list[ActionEvaluation]
    model_version: str
    validated: bool
    disclaimer: str
    timeout_after_conversion_recommended: bool = False
    timeout_after_conversion_wp_gain: float | None = None


class HistoricalScenario(BaseModel):
    game_id: str
    play_id: int
    season: int
    week: int
    season_type: str
    home_team: str
    away_team: str
    possession_team: str
    defensive_team: str
    qtr: int
    yards_to_go: float = Field(alias="ydstogo")
    yardline_100: float
    game_seconds_remaining: int
    possession_timeouts: int
    defense_timeouts: int
    score_differential: int
    possession_score: int
    defense_score: int
    home_team_has_ball: bool
    possession_spread: float
    pregame_total: float
    opening_kicking_team: str
    kicker_player_id: str | None = None
    kicker_player_name: str | None = None
    desc: str
    actual_decision: Action
    model_recommendation: Action | None = None

    model_config = {"populate_by_name": True}


class ScenarioPage(BaseModel):
    total: int
    limit: int
    offset: int
    scenarios: list[HistoricalScenario]
    has_more: bool = False
    total_is_exact: bool = True


class ScenarioMetadata(BaseModel):
    available: bool
    seasons: list[int]
    teams: list[str]
