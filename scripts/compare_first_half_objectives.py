"""Compare WP and expected-halftime-margin fourth-down recommendations."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from api.schemas import DecisionRequest
from scripts.build_fourth_down_prediction_database import request_from_row
from src.decision_engine import DecisionEngine
from src.historical_scenarios import HistoricalScenarioStore, ScenarioFilters


_engine: DecisionEngine | None = None


def initialize_worker() -> None:
    global _engine
    _engine = DecisionEngine()


def evaluate(row: dict) -> dict:
    global _engine
    if _engine is None:
        initialize_worker()
    request: DecisionRequest = request_from_row(row)
    wp = _engine.evaluate_win_probability(request)
    margin = _engine.evaluate_halftime_margin(request)
    wp_action = max(wp, key=wp.get)
    margin_action = max(margin, key=margin.get)
    return {
        "qtr": row["qtr"],
        "half_seconds_remaining": (
            row["game_seconds_remaining"] - 1800
            if row["qtr"] <= 2 else row["game_seconds_remaining"]
        ),
        "actual": row["actual_decision"],
        "wp_action": wp_action,
        "margin_action": margin_action,
        "wp_regret_from_margin_action": max(wp.values()) - wp[margin_action],
        "margin_regret_from_wp_action": max(margin.values()) - margin[wp_action],
        "wp": wp,
        "margin": margin,
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"plays": 0}
    actions = ("go", "field_goal", "punt")
    switches = Counter(
        f"{row['wp_action']} -> {row['margin_action']}"
        for row in rows if row["wp_action"] != row["margin_action"]
    )
    wp_regret = np.array([row["wp_regret_from_margin_action"] for row in rows])
    margin_regret = np.array([row["margin_regret_from_wp_action"] for row in rows])
    actual_counts = Counter(row["actual"] for row in rows)
    wp_confusion = Counter(
        (row["actual"], row["wp_action"]) for row in rows
    )
    margin_confusion = Counter(
        (row["actual"], row["margin_action"]) for row in rows
    )

    def confusion_table(counts: Counter) -> dict:
        return {
            actual: {
                predicted: int(counts[(actual, predicted)])
                for predicted in actions
            }
            for actual in actions
        }

    return {
        "plays": len(rows),
        "recommendation_agreement_rate": float(np.mean([
            row["wp_action"] == row["margin_action"] for row in rows
        ])),
        "wp_recommendation_share": {
            action: float(np.mean([row["wp_action"] == action for row in rows]))
            for action in actions
        },
        "halftime_margin_recommendation_share": {
            action: float(np.mean([row["margin_action"] == action for row in rows]))
            for action in actions
        },
        "actual_call_agreement": {
            "wp": float(np.mean([row["wp_action"] == row["actual"] for row in rows])),
            "halftime_margin": float(np.mean([
                row["margin_action"] == row["actual"] for row in rows
            ])),
        },
        "actual_call_counts": {
            action: int(actual_counts[action]) for action in actions
        },
        "actual_vs_recommended_counts": {
            "wp": confusion_table(wp_confusion),
            "halftime_margin": confusion_table(margin_confusion),
        },
        "switches": dict(switches.most_common()),
        "objective_tradeoff_when_using_other_recommendation": {
            "mean_wp_loss": float(wp_regret.mean()),
            "median_wp_loss": float(np.median(wp_regret)),
            "mean_halftime_margin_loss_points": float(margin_regret.mean()),
            "median_halftime_margin_loss_points": float(np.median(margin_regret)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2024)
    parser.add_argument("--end-season", type=int, default=2025)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument(
        "--output", type=Path,
        default=Path("reports/first_half_objective_comparison.json"),
    )
    args = parser.parse_args()
    store = HistoricalScenarioStore(args.database)
    filters = ScenarioFilters(
        season_from=args.start_season, season_to=args.end_season,
        quarters=(1, 2),
    )
    total, _ = store.search(filters, limit=1)
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker,
    ) as pool:
        for offset in range(0, total, args.batch_size):
            _, batch = store.search(filters, limit=args.batch_size, offset=offset)
            rows.extend(pool.map(evaluate, batch, chunksize=4))
            print(f"Evaluated {len(rows):,}/{total:,}", flush=True)
    subsets = {
        "all_first_half": rows,
        "q1": [row for row in rows if row["qtr"] == 1],
        "q2": [row for row in rows if row["qtr"] == 2],
        "q2_before_final_two_minutes": [
            row for row in rows
            if row["qtr"] == 2 and row["half_seconds_remaining"] > 120
        ],
        "final_two_minutes_q2": [
            row for row in rows
            if row["qtr"] == 2 and row["half_seconds_remaining"] <= 120
        ],
        "final_30_seconds_q2": [
            row for row in rows
            if row["qtr"] == 2 and row["half_seconds_remaining"] <= 30
        ],
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "seasons": [args.start_season, args.end_season],
        "note": (
            "Descriptive objective comparison, not causal decision accuracy; "
            "unobserved counterfactual outcomes are unavailable."
        ),
        "subsets": {name: summarize(values) for name, values in subsets.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
