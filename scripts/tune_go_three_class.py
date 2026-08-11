"""Chronologically tune the three leading three-class go-model families."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from scripts.train_go_three_class import THREE_CLASSES, THREE_CLASS_CONVERTED
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageLogistic


TUNING_FOLDS = [(2019, 2020), (2020, 2021), (2021, 2022)]
RANDOM_SEED = 24


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--random-configs", type=int, default=100)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_three_class_tuning.json")
    )
    return parser.parse_args()


def make_target(frame):
    original = frame["outcome_class"].copy()
    frame = frame.copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    frame.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    return frame


def metric_subset(frame, probabilities):
    metrics = outcome_metrics(
        frame, probabilities, THREE_CLASSES, THREE_CLASS_CONVERTED
    )
    return {
        "multiclass_log_loss": metrics["multiclass_log_loss"],
        "multiclass_brier": metrics["multiclass_brier"],
        "conversion_log_loss": metrics["conversion_log_loss"],
        "conversion_brier": metrics["conversion_brier"],
        "touchdown_brier": metrics["class_brier"]["touchdown"],
        "rows": metrics["rows"],
    }


def fold_frames(frame, train_through, validation_season):
    train = frame.loc[frame["season"].le(train_through)].copy()
    validation = frame.loc[frame["season"].eq(validation_season)].copy()
    return train, validation


def hybrid_predictions(global_model, specialist, frame):
    probabilities = global_model.predict_proba(frame)
    short = frame["ydstogo"].le(2).to_numpy()
    probabilities[short] = specialist.predict_proba(frame.loc[short])
    return probabilities


def summarize(config, fold_results, best_iterations=None):
    losses = [result["multiclass_log_loss"] for result in fold_results]
    summary = {
        "config": config,
        "mean_log_loss": float(np.mean(losses)),
        "worst_season_log_loss": float(np.max(losses)),
        "mean_brier": float(
            np.mean([result["multiclass_brier"] for result in fold_results])
        ),
        "mean_conversion_log_loss": float(
            np.mean([result["conversion_log_loss"] for result in fold_results])
        ),
        "mean_touchdown_brier": float(
            np.mean([result["touchdown_brier"] for result in fold_results])
        ),
        "folds": fold_results,
    }
    if best_iterations is not None:
        summary["best_iterations"] = best_iterations
        summary["refit_iterations"] = int(np.median(best_iterations))
    return summary


def tune_logistic(frame):
    values = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    candidates = []
    for penalty, global_c, specialist_c in itertools.product(
        ["l2", "l1"], values, values
    ):
        fold_results = []
        for train_through, validation_season in TUNING_FOLDS:
            train, validation = fold_frames(frame, train_through, validation_season)
            global_model = OneStageLogistic(
                GO_MARKET_FEATURES, THREE_CLASSES, C=global_c, penalty=penalty
            ).fit(train)
            specialist = OneStageLogistic(
                GO_MARKET_FEATURES, THREE_CLASSES, C=specialist_c, penalty=penalty
            ).fit(train.loc[train["ydstogo"].le(2)])
            metrics = metric_subset(
                validation,
                hybrid_predictions(global_model, specialist, validation),
            )
            metrics["validation_season"] = validation_season
            fold_results.append(metrics)
        candidates.append(
            summarize(
                {
                    "penalty": penalty,
                    "global_C": global_c,
                    "specialist_C": specialist_c,
                },
                fold_results,
            )
        )
    return candidates


def random_configs(space, count):
    combinations = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    return random.Random(RANDOM_SEED).sample(combinations, min(count, len(combinations)))


def encoded_target(frame):
    positions = {name: index for index, name in enumerate(THREE_CLASSES)}
    return frame["outcome_class"].map(positions).to_numpy()


def boosted_model(family, config, iterations, *, early_stopping=False):
    if family == "xgboost":
        return XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            num_class=len(THREE_CLASSES),
            n_estimators=iterations,
            early_stopping_rounds=100 if early_stopping else None,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            **config,
        )
    return CatBoostClassifier(
        loss_function="MultiClass",
        iterations=iterations,
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
        **config,
    )


def tune_boosted(frame, family, configs):
    candidates = []
    for candidate_number, config in enumerate(configs, start=1):
        fold_results = []
        best_iterations = []
        for train_through, validation_season in TUNING_FOLDS:
            train, validation = fold_frames(frame, train_through, validation_season)
            model = boosted_model(family, config, 2_000, early_stopping=True)
            fit_kwargs = {
                "sample_weight": train["game_weight"],
                "eval_set": [(validation[GO_MARKET_FEATURES], encoded_target(validation))],
                "early_stopping_rounds": 100,
                "verbose": False,
            }
            if family == "xgboost":
                fit_kwargs.pop("early_stopping_rounds")
                fit_kwargs["sample_weight_eval_set"] = [validation["game_weight"]]
            model.fit(train[GO_MARKET_FEATURES], encoded_target(train), **fit_kwargs)
            probabilities = model.predict_proba(validation[GO_MARKET_FEATURES])
            metrics = metric_subset(validation, probabilities)
            metrics["validation_season"] = validation_season
            fold_results.append(metrics)
            best_iteration = getattr(model, "best_iteration_", None)
            if best_iteration is None:
                best_iteration = getattr(model, "best_iteration", None)
            best_iterations.append(int(best_iteration) + 1)
        candidates.append(summarize(config, fold_results, best_iterations))
        if candidate_number % 10 == 0:
            print(f"{family}: completed {candidate_number}/{len(configs)}", flush=True)
    return candidates


def final_logistic(frame, winner):
    train, validation = fold_frames(frame, 2022, 2023)
    config = winner["config"]
    global_model = OneStageLogistic(
        GO_MARKET_FEATURES,
        THREE_CLASSES,
        C=config["global_C"],
        penalty=config["penalty"],
    ).fit(train)
    specialist = OneStageLogistic(
        GO_MARKET_FEATURES,
        THREE_CLASSES,
        C=config["specialist_C"],
        penalty=config["penalty"],
    ).fit(train.loc[train["ydstogo"].le(2)])
    return metric_subset(
        validation, hybrid_predictions(global_model, specialist, validation)
    )


def final_boosted(frame, family, winner):
    train, validation = fold_frames(frame, 2022, 2023)
    model = boosted_model(
        family, winner["config"], winner["refit_iterations"], early_stopping=False
    )
    model.fit(
        train[GO_MARKET_FEATURES],
        encoded_target(train),
        sample_weight=train["game_weight"],
        verbose=False,
    )
    return metric_subset(validation, model.predict_proba(validation[GO_MARKET_FEATURES]))


def main():
    args = parse_args()
    frame = make_target(
        load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2023)
    )
    xgboost_space = {
        "max_depth": [2, 3, 4, 5],
        "min_child_weight": [5, 10, 20, 40],
        "learning_rate": [0.02, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "reg_lambda": [1, 5, 15, 40],
        "reg_alpha": [0, 0.1, 1, 5],
    }
    catboost_space = {
        "depth": [3, 4, 5, 6, 7],
        "learning_rate": [0.02, 0.05, 0.1],
        "l2_leaf_reg": [1, 3, 5, 10, 20, 50],
        "random_strength": [0, 0.5, 1, 2, 5],
        "bagging_temperature": [0, 0.5, 1, 2, 5],
        "border_count": [32, 64, 128, 254],
    }

    logistic_results = tune_logistic(frame)
    xgboost_results = tune_boosted(
        frame, "xgboost", random_configs(xgboost_space, args.random_configs)
    )
    catboost_results = tune_boosted(
        frame, "catboost", random_configs(catboost_space, args.random_configs)
    )
    families = {
        "hybrid_logistic": logistic_results,
        "xgboost": xgboost_results,
        "catboost": catboost_results,
    }
    winners = {
        name: min(results, key=lambda result: result["mean_log_loss"])
        for name, results in families.items()
    }
    confirmation = {
        "hybrid_logistic": final_logistic(frame, winners["hybrid_logistic"]),
        "xgboost": final_boosted(frame, "xgboost", winners["xgboost"]),
        "catboost": final_boosted(frame, "catboost", winners["catboost"]),
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_three_class_hyperparameter_tuning",
        "selection_folds": TUNING_FOLDS,
        "selection_metric": "mean multiclass log loss",
        "random_seed": RANDOM_SEED,
        "search_counts": {name: len(results) for name, results in families.items()},
        "search_spaces": {
            "logistic": {
                "penalty": ["l2", "l1"],
                "global_C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
                "specialist_C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
            },
            "xgboost": xgboost_space,
            "catboost": catboost_space,
        },
        "winners": winners,
        "confirmation_2023": confirmation,
        "all_candidates": families,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"winners": winners, "confirmation_2023": confirmation}, indent=2))


if __name__ == "__main__":
    main()
