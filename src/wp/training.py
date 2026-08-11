"""Baseline and boosted win-probability estimators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.wp.data import WP_FEATURES


CATEGORICAL_FEATURES = ["qtr", "down", "goal_to_go", "home_possession"]


@dataclass(frozen=True)
class SeasonSplit:
    train_through: int
    validation_season: int
    test_seasons: tuple[int, ...]


def make_logistic_baseline(
    features: list[str] | None = None,
    *,
    C: float = 1.0,
    penalty: str = "l2",
) -> Pipeline:
    features = features or WP_FEATURES
    categorical = [feature for feature in features if feature in CATEGORICAL_FEATURES]
    numeric = [feature for feature in features if feature not in CATEGORICAL_FEATURES]
    preprocessing = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessing),
            (
                "model",
                LogisticRegression(
                    C=C,
                    penalty=penalty,
                    solver="saga" if penalty == "l1" else "lbfgs",
                    max_iter=2_000,
                    random_state=24,
                ),
            ),
        ]
    )


def make_xgboost_baseline(*, random_state: int = 24) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=5.0,
        reg_alpha=0.1,
        random_state=random_state,
        n_jobs=-1,
    )


def split_frame(frame: pd.DataFrame, split: SeasonSplit) -> dict[str, pd.DataFrame]:
    train = frame.loc[frame["season"].le(split.train_through)].copy()
    validation = frame.loc[frame["season"].eq(split.validation_season)].copy()
    tests = frame.loc[frame["season"].isin(split.test_seasons)].copy()
    if train.empty or validation.empty or tests.empty:
        raise ValueError("Chronological split produced an empty partition")
    if set(train["game_id"]) & set(validation["game_id"]):
        raise ValueError("A game appears in both train and validation")
    if set(train["game_id"]) & set(tests["game_id"]):
        raise ValueError("A game appears in both train and test")
    return {"train": train, "validation": validation, "test": tests}


def fit_model(model, train: pd.DataFrame, features: list[str] | None = None):
    features = features or WP_FEATURES
    fit_parameters = (
        {"model__sample_weight": train["game_weight"]}
        if isinstance(model, Pipeline)
        else {"sample_weight": train["game_weight"]}
    )
    model.fit(
        train[features],
        train["possession_team_won"],
        **fit_parameters,
    )
    return model


def predict_probabilities(
    model, frame: pd.DataFrame, features: list[str] | None = None
) -> np.ndarray:
    return model.predict_proba(frame[features or WP_FEATURES])[:, 1]
