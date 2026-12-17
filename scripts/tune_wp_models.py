"""Tune quarter logistic, global XGBoost, and global CatBoost WP models."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite
from src.wp.training import fit_model, make_logistic_baseline, predict_probabilities


TUNING_FOLDS = [(2019, 2020), (2020, 2021), (2021, 2022)]
RANDOM_SEED = 24
QUARTERS = {
    "q1": lambda frame: frame["qtr"].eq(1),
    "q2": lambda frame: frame["qtr"].eq(2),
    "q3": lambda frame: frame["qtr"].eq(3),
    "q4_and_overtime": lambda frame: frame["qtr"].ge(4),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--random-configs", type=int, default=100)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wp_model_tuning.json")
    )
    return parser.parse_args()


def fold_frames(frame, train_through, validation_season):
    return (
        frame.loc[frame["season"].le(train_through)].copy(),
        frame.loc[frame["season"].eq(validation_season)].copy(),
    )


def metrics(frame, probabilities):
    target = frame["possession_team_won"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    probabilities = np.clip(probabilities, 1e-9, 1 - 1e-9)
    return {
        "rows": len(frame),
        "log_loss": float(log_loss(target, probabilities, sample_weight=weights)),
        "brier_score": float(
            np.average((probabilities - target) ** 2, weights=weights)
        ),
        "roc_auc": float(roc_auc_score(target, probabilities, sample_weight=weights)),
    }


def summarize(config, fold_results, best_iterations=None):
    losses = [result["log_loss"] for result in fold_results]
    result = {
        "config": config,
        "mean_log_loss": float(np.mean(losses)),
        "worst_season_log_loss": float(np.max(losses)),
        "mean_brier": float(np.mean([row["brier_score"] for row in fold_results])),
        "folds": fold_results,
    }
    if best_iterations is not None:
        result["best_iterations"] = best_iterations
        result["refit_iterations"] = int(np.median(best_iterations))
    return result


def tune_quarter_logistic(frame):
    values = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    selected = {}
    searches = {}
    for quarter_name, quarter_filter in QUARTERS.items():
        candidates = []
        for penalty, c_value in itertools.product(["l2", "l1"], values):
            fold_results = []
            for train_through, validation_season in TUNING_FOLDS:
                train, validation = fold_frames(frame, train_through, validation_season)
                train = train.loc[quarter_filter(train)]
                validation = validation.loc[quarter_filter(validation)]
                model = make_logistic_baseline(
                    WP_FEATURES, C=c_value, penalty=penalty
                )
                fit_model(model, train, WP_FEATURES)
                row = metrics(
                    validation,
                    predict_probabilities(model, validation, WP_FEATURES),
                )
                row["validation_season"] = validation_season
                fold_results.append(row)
            candidates.append(
                summarize({"penalty": penalty, "C": c_value}, fold_results)
            )
        searches[quarter_name] = candidates
        selected[quarter_name] = min(
            candidates, key=lambda candidate: candidate["mean_log_loss"]
        )
    return selected, searches


def quarter_predictions(frame, train_through, validation_season, selected):
    train, validation = fold_frames(frame, train_through, validation_season)
    probabilities = np.full(len(validation), np.nan)
    for quarter_name, quarter_filter in QUARTERS.items():
        train_mask = quarter_filter(train)
        validation_mask = quarter_filter(validation).to_numpy()
        config = selected[quarter_name]["config"]
        model = make_logistic_baseline(WP_FEATURES, **config)
        fit_model(model, train.loc[train_mask], WP_FEATURES)
        probabilities[validation_mask] = predict_probabilities(
            model, validation.loc[validation_mask], WP_FEATURES
        )
    if np.isnan(probabilities).any():
        raise ValueError("At least one WP row was not routed to a quarter model")
    return validation, probabilities


def evaluate_selected_logistic(frame, selected, folds):
    results = []
    for train_through, validation_season in folds:
        validation, probabilities = quarter_predictions(
            frame, train_through, validation_season, selected
        )
        row = metrics(validation, probabilities)
        row["validation_season"] = validation_season
        results.append(row)
    return results


def random_configs(space, count):
    combinations = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    return random.Random(RANDOM_SEED).sample(combinations, min(count, len(combinations)))


def boosted_model(family, config, iterations, early_stopping=False):
    if family == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=iterations,
            early_stopping_rounds=100 if early_stopping else None,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            **config,
        )
    return CatBoostClassifier(
        loss_function="Logloss",
        iterations=iterations,
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
        **config,
    )


def write_checkpoint(path, family, results):
    archive = path.parent / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    checkpoint = (archive / path.name).with_name(f"{path.stem}.{family}.checkpoint.json")
    checkpoint.write_text(json.dumps({"family": family, "results": results}, indent=2))


def tune_boosted(frame, family, configs, output_path):
    results = []
    for number, config in enumerate(configs, start=1):
        fold_results = []
        best_iterations = []
        for train_through, validation_season in TUNING_FOLDS:
            train, validation = fold_frames(frame, train_through, validation_season)
            model = boosted_model(family, config, 2_000, early_stopping=True)
            if family == "xgboost":
                model.fit(
                    train[WP_FEATURES],
                    train["possession_team_won"],
                    sample_weight=train["game_weight"],
                    eval_set=[(validation[WP_FEATURES], validation["possession_team_won"])],
                    sample_weight_eval_set=[validation["game_weight"]],
                    verbose=False,
                )
                best_iteration = model.best_iteration + 1
            else:
                validation_pool = Pool(
                    validation[WP_FEATURES],
                    validation["possession_team_won"],
                    weight=validation["game_weight"],
                )
                model.fit(
                    train[WP_FEATURES],
                    train["possession_team_won"],
                    sample_weight=train["game_weight"],
                    eval_set=validation_pool,
                    early_stopping_rounds=100,
                    use_best_model=True,
                    verbose=False,
                )
                best_iteration = model.best_iteration_ + 1
            probabilities = model.predict_proba(validation[WP_FEATURES])[:, 1]
            row = metrics(validation, probabilities)
            row["validation_season"] = validation_season
            fold_results.append(row)
            best_iterations.append(int(best_iteration))
        results.append(summarize(config, fold_results, best_iterations))
        if number % 10 == 0:
            write_checkpoint(output_path, family, results)
            print(f"{family}: completed {number}/{len(configs)}", flush=True)
    return results


def final_boosted(frame, family, winner):
    train, validation = fold_frames(frame, 2022, 2023)
    model = boosted_model(
        family, winner["config"], winner["refit_iterations"], early_stopping=False
    )
    model.fit(
        train[WP_FEATURES],
        train["possession_team_won"],
        sample_weight=train["game_weight"],
        verbose=False,
    )
    return metrics(validation, model.predict_proba(validation[WP_FEATURES])[:, 1])


def main():
    args = parse_args()
    frame = load_wp_frame_from_sqlite(
        args.database, start_season=2016, end_season=2023
    )
    xgboost_space = {
        "max_depth": [2, 3, 4, 5],
        "min_child_weight": [20, 50, 100, 200],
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

    logistic_selected, logistic_searches = tune_quarter_logistic(frame)
    logistic_fold_results = evaluate_selected_logistic(
        frame, logistic_selected, TUNING_FOLDS
    )
    xgboost_results = tune_boosted(
        frame,
        "xgboost",
        random_configs(xgboost_space, args.random_configs),
        args.output,
    )
    catboost_results = tune_boosted(
        frame,
        "catboost",
        random_configs(catboost_space, args.random_configs),
        args.output,
    )
    xgboost_winner = min(xgboost_results, key=lambda row: row["mean_log_loss"])
    catboost_winner = min(catboost_results, key=lambda row: row["mean_log_loss"])
    logistic_confirmation = evaluate_selected_logistic(
        frame, logistic_selected, [(2022, 2023)]
    )[0]
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_wp_hyperparameter_tuning",
        "features": WP_FEATURES,
        "selection_folds": TUNING_FOLDS,
        "selection_metric": "mean game-weighted log loss",
        "random_seed": RANDOM_SEED,
        "search_counts": {
            "quarter_logistic_per_quarter": 14,
            "xgboost": len(xgboost_results),
            "catboost": len(catboost_results),
        },
        "search_spaces": {
            "quarter_logistic": {
                "penalty": ["l2", "l1"],
                "C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
            },
            "xgboost": xgboost_space,
            "catboost": catboost_space,
        },
        "winners": {
            "quarter_logistic": {
                "quarter_configs": logistic_selected,
                "fold_summary": summarize(
                    {name: row["config"] for name, row in logistic_selected.items()},
                    logistic_fold_results,
                ),
            },
            "xgboost": xgboost_winner,
            "catboost": catboost_winner,
        },
        "confirmation_2023": {
            "quarter_logistic": logistic_confirmation,
            "xgboost": final_boosted(frame, "xgboost", xgboost_winner),
            "catboost": final_boosted(frame, "catboost", catboost_winner),
        },
        "all_candidates": {
            "quarter_logistic": logistic_searches,
            "xgboost": xgboost_results,
            "catboost": catboost_results,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {"winners": report["winners"], "confirmation_2023": report["confirmation_2023"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
