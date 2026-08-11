"""Random-search the untuned punt and conditional go-yardage CatBoost models."""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier

from scripts.train_go_conditional_yardage import (
    CONVERSION_CLASSES, FAILURE_CLASSES, label_conversion, label_failure,
)
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.production_models import ProductionPuntModel
from src.punt_model.data import PUNT_FEATURES, PUNT_OUTCOME_CLASSES, load_punt_frame_from_sqlite


FOLDS = [(2019, 2020), (2020, 2021), (2021, 2022)]
SPACE = {
    "depth": [3, 4, 5, 6, 7],
    "learning_rate": [.02, .05, .1],
    "l2_leaf_reg": [1, 3, 5, 10, 20, 50],
    "random_strength": [0, .5, 1, 2, 5],
    "bagging_temperature": [0, .5, 1, 2, 5],
    "border_count": [32, 64, 128, 254],
}


def sampled_configs(count: int, seed: int):
    rng = random.Random(seed)
    seen = set()
    configs = []
    keys = list(SPACE)
    while len(configs) < count:
        values = tuple(rng.choice(SPACE[key]) for key in keys)
        if values not in seen:
            seen.add(values)
            configs.append(dict(zip(keys, values)))
    return configs


def encoded(frame, classes):
    positions = {name: i for i, name in enumerate(classes)}
    return frame["outcome_class"].map(positions).to_numpy()


def fit(config, train, validation, features, classes, iterations=700):
    model = CatBoostClassifier(
        loss_function="MultiClass", eval_metric="MultiClass",
        iterations=iterations, random_seed=24, verbose=False,
        allow_writing_files=False, thread_count=-1, **config,
    )
    kwargs = {}
    if validation is not None:
        kwargs = {
            "eval_set": (validation[features], encoded(validation, classes)),
            "early_stopping_rounds": 60, "use_best_model": True,
        }
    model.fit(
        train[features], encoded(train, classes),
        sample_weight=train["game_weight"], **kwargs,
    )
    return model


def metrics(model, frame, features, classes):
    probabilities = model.predict_proba(frame[features])
    target = encoded(frame, classes)
    weights = frame["game_weight"].to_numpy()
    observed = np.clip(probabilities[np.arange(len(frame)), target], 1e-12, 1)
    one_hot = np.eye(len(classes))[target]
    return {
        "rows": len(frame),
        "log_loss": float(np.average(-np.log(observed), weights=weights)),
        "brier": float(np.average(np.sum((probabilities-one_hot)**2, axis=1), weights=weights)),
        "rare_class_brier": {
            name: float(np.average((probabilities[:, i]-one_hot[:, i])**2, weights=weights))
            for i, name in enumerate(classes)
        },
    }


def tune(name, frame, features, classes, count):
    candidates = []
    for number, config in enumerate(sampled_configs(count, 24+len(name)), start=1):
        fold_results, iterations = [], []
        for train_through, validation_season in FOLDS:
            train = frame.loc[frame["season"].le(train_through)]
            validation = frame.loc[frame["season"].eq(validation_season)]
            model = fit(config, train, validation, features, classes)
            result = metrics(model, validation, features, classes)
            result["validation_season"] = validation_season
            fold_results.append(result)
            iterations.append(model.get_best_iteration()+1)
        candidates.append({
            "config": config,
            "mean_log_loss": float(np.mean([x["log_loss"] for x in fold_results])),
            "worst_log_loss": float(np.max([x["log_loss"] for x in fold_results])),
            "mean_brier": float(np.mean([x["brier"] for x in fold_results])),
            "folds": fold_results,
            "best_iterations": iterations,
        })
        if number % 10 == 0:
            print(f"{name}: {number}/{count}", flush=True)
    winner = min(candidates, key=lambda x: (x["mean_log_loss"], x["worst_log_loss"]))
    train = frame.loc[frame["season"].le(2022)]
    confirmation = frame.loc[frame["season"].eq(2023)]
    confirm_model = fit(winner["config"], train, confirmation, features, classes)
    confirmation_metrics = metrics(confirm_model, confirmation, features, classes)
    refit_iterations = int(np.median(winner["best_iterations"]))
    final_model = fit(
        winner["config"], frame, None, features, classes, iterations=refit_iterations,
    )
    return winner, confirmation_metrics, final_model, candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--random-configs", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("reports/remaining_model_tuning.json"))
    args = parser.parse_args()

    go = load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    punt = load_punt_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    tasks = {
        "punt": (punt, PUNT_FEATURES, PUNT_OUTCOME_CLASSES),
        "go_failure_yardage": (label_failure(go), GO_MARKET_FEATURES, FAILURE_CLASSES),
        "go_conversion_yardage": (label_conversion(go), GO_MARKET_FEATURES, CONVERSION_CLASSES),
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(), "selection_folds": FOLDS,
        "selection_metric": "mean game-weighted multiclass log loss",
        "random_configs_per_target": args.random_configs, "search_space": SPACE,
        "targets": {},
    }
    fitted = {}
    for name, (frame, features, classes) in tasks.items():
        winner, confirmation, model, candidates = tune(
            name, frame, features, classes, args.random_configs,
        )
        fitted[name] = model
        report["targets"][name] = {
            "rows": len(frame), "classes": classes, "winner": winner,
            "confirmation_2023": confirmation, "all_candidates": candidates,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))

    joblib.dump(ProductionPuntModel(fitted["punt"]), "artifacts/punt_model.joblib")
    joblib.dump({
        "failure_model": fitted["go_failure_yardage"],
        "failure_classes": FAILURE_CLASSES,
        "conversion_model": fitted["go_conversion_yardage"],
        "conversion_classes": CONVERSION_CLASSES,
    }, "artifacts/go_yardage_models.joblib")
    print(json.dumps({name: value["winner"] for name, value in report["targets"].items()}, indent=2))


if __name__ == "__main__":
    main()
