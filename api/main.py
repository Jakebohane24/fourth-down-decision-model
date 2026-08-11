"""FastAPI application for interactive fourth-down decisions."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    DecisionRequest, DecisionResponse, HealthResponse, HistoricalScenario,
    ScenarioMetadata, ScenarioPage,
)
from src.decision_engine import DecisionEngine
from src.historical_scenarios import HistoricalScenarioStore, ScenarioFilters
from src.prediction_index import DEFAULT_PREDICTION_DATABASE


def create_app() -> FastAPI:
    application = FastAPI(
        title="Fourth Down Decision Lab API",
        version="0.1.0",
        description="Action-level outcome integration and decision support.",
    )
    origins = [
        value.strip()
        for value in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
        if value.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    engine = DecisionEngine()
    scenarios = HistoricalScenarioStore()
    prediction_database = Path(
        os.getenv("NFL_PREDICTION_DB", str(DEFAULT_PREDICTION_DATABASE))
    ).expanduser().resolve()

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service="fourth-down-decision-api")

    @application.post("/decisions", response_model=DecisionResponse)
    def decision(request: DecisionRequest) -> DecisionResponse:
        return engine.decide(request)

    @application.get("/scenarios/metadata", response_model=ScenarioMetadata)
    def scenario_metadata() -> ScenarioMetadata:
        return ScenarioMetadata(
            available=scenarios.available,
            seasons=list(range(2016, 2026)),
            teams=scenarios.teams() if scenarios.available else [],
        )

    def filters(
        season_from: int = Query(2016, ge=2016, le=2025),
        season_to: int = Query(2025, ge=2016, le=2025),
        team: str | None = None, quarter: list[int] | None = Query(None),
        actual_decision: str | None = Query(None, pattern="^(go|field_goal|punt)$"),
        ydstogo_min: float | None = Query(None, ge=0),
        ydstogo_max: float | None = Query(None, ge=0),
        yardline_100_min: float | None = Query(None, ge=0, le=100),
        yardline_100_max: float | None = Query(None, ge=0, le=100),
        score_diff_min: int | None = Query(None, ge=-60, le=60),
        score_diff_max: int | None = Query(None, ge=-60, le=60),
        seconds_min: int | None = Query(None, ge=0, le=3600),
        seconds_max: int | None = Query(None, ge=0, le=3600),
        clock_seconds_min: int | None = Query(None, ge=0, le=900),
        clock_seconds_max: int | None = Query(None, ge=0, le=900),
    ) -> ScenarioFilters:
        return ScenarioFilters(
            season_from, season_to, team.upper() if team else None,
            tuple(quarter) if quarter else None,
            actual_decision, ydstogo_min, ydstogo_max,
            yardline_100_min, yardline_100_max, score_diff_min, score_diff_max,
            seconds_min, seconds_max,
            clock_seconds_min, clock_seconds_max,
        )

    @application.get("/scenarios", response_model=ScenarioPage)
    def scenario_search(
        season_from: int = 2016, season_to: int = 2025, team: str | None = None,
        quarter: list[int] | None = Query(None), actual_decision: str | None = None,
        ydstogo_min: float | None = None, ydstogo_max: float | None = None,
        yardline_100_min: float | None = None, yardline_100_max: float | None = None,
        score_diff_min: int | None = None, score_diff_max: int | None = None,
        seconds_min: int | None = None, seconds_max: int | None = None,
        clock_seconds_min: int | None = Query(None, ge=0, le=900),
        clock_seconds_max: int | None = Query(None, ge=0, le=900),
        model_recommendation: list[str] | None = Query(None),
        limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0),
    ) -> ScenarioPage:
        try:
            selected = filters(
                season_from, season_to, team, quarter, actual_decision,
                ydstogo_min, ydstogo_max, yardline_100_min, yardline_100_max,
                score_diff_min, score_diff_max, seconds_min, seconds_max,
                clock_seconds_min, clock_seconds_max,
            )
            if model_recommendation:
                allowed = tuple(sorted(set(model_recommendation)))
                total, rows = scenarios.search_with_predictions(
                    selected, prediction_database=prediction_database,
                    model_version=engine.version, recommendations=allowed,
                    limit=limit, offset=offset,
                )
                complete = True
                has_more = offset + limit < total
            else:
                total, rows = scenarios.search(selected, limit=limit, offset=offset)
                complete = True
                has_more = offset + limit < total
            return ScenarioPage(
                total=total, limit=limit, offset=offset, scenarios=rows,
                has_more=has_more, total_is_exact=complete,
            )
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @application.get("/scenarios/random", response_model=HistoricalScenario)
    def random_scenario(
        season_from: int = 2016, season_to: int = 2025,
        quarter: list[int] | None = Query(None),
        actual_decision: str | None = None,
        score_diff_min: int | None = Query(None, ge=-60, le=60),
        score_diff_max: int | None = Query(None, ge=-60, le=60),
        clock_seconds_min: int | None = Query(None, ge=0, le=900),
        clock_seconds_max: int | None = Query(None, ge=0, le=900),
    ) -> HistoricalScenario:
        try:
            row = scenarios.random(ScenarioFilters(
                season_from=season_from, season_to=season_to,
                quarters=tuple(quarter) if quarter else None,
                decision=actual_decision,
                score_diff_min=score_diff_min, score_diff_max=score_diff_max,
                clock_seconds_min=clock_seconds_min,
                clock_seconds_max=clock_seconds_max,
            ))
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        if row is None:
            raise HTTPException(status_code=404, detail="No matching scenarios")
        return HistoricalScenario.model_validate(row)

    return application


app = create_app()
