"""One-stage and two-stage logistic fourth-down outcome estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.go_model.data import CONVERTED_CLASSES, GO_FEATURES, OUTCOME_CLASSES
from src.wp.training import SeasonSplit, split_frame


CATEGORICAL_FEATURES = [
    "qtr", "goal_to_go", "home_possession", "ydstogo_band",
]


def make_logistic(features=GO_FEATURES, *, C=1.0, penalty="l2"):
    categorical = [name for name in features if name in CATEGORICAL_FEATURES]
    numeric = [name for name in features if name not in CATEGORICAL_FEATURES]
    preprocess = ColumnTransformer(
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
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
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


def fit_weighted(model, frame, target, features):
    fit_kwargs = (
        {"model__sample_weight": frame["game_weight"]}
        if isinstance(model, Pipeline)
        else {"sample_weight": frame["game_weight"]}
    )
    model.fit(frame[features], frame[target], **fit_kwargs)
    return model


def aligned_probabilities(model, frame, classes, features):
    probabilities = model.predict_proba(frame[features])
    aligned = np.zeros((len(frame), len(classes)))
    positions = {name: index for index, name in enumerate(classes)}
    model_classes = (
        model.named_steps["model"].classes_
        if isinstance(model, Pipeline)
        else model.classes_
    )
    for source_index, name in enumerate(model_classes):
        aligned[:, positions[name]] = probabilities[:, source_index]
    return aligned


class OneStageLogistic:
    def __init__(
        self,
        features=GO_FEATURES,
        outcome_classes=OUTCOME_CLASSES,
        *,
        C=1.0,
        penalty="l2",
    ):
        self.features = features
        self.outcome_classes = outcome_classes
        self.C = C
        self.penalty = penalty

    def fit(self, frame):
        self.model = fit_weighted(
            make_logistic(self.features, C=self.C, penalty=self.penalty),
            frame,
            "outcome_class",
            self.features,
        )
        return self

    def predict_proba(self, frame):
        return aligned_probabilities(
            self.model, frame, self.outcome_classes, self.features
        )


class TwoStageLogistic:
    def __init__(self, features=GO_FEATURES):
        self.features = features

    def fit(self, frame):
        self.conversion_model = fit_weighted(
            make_logistic(self.features), frame, "converted", self.features
        )
        converted = frame["converted"].eq(1)
        self.converted_model = fit_weighted(
            make_logistic(self.features),
            frame.loc[converted],
            "outcome_class",
            self.features,
        )
        self.failed_model = fit_weighted(
            make_logistic(self.features),
            frame.loc[~converted],
            "outcome_class",
            self.features,
        )
        return self

    def predict_proba(self, frame):
        conversion_probability = self.conversion_model.predict_proba(
            frame[self.features]
        )[:, 1]
        converted_classes = [
            name for name in OUTCOME_CLASSES if name in CONVERTED_CLASSES
        ]
        failed_classes = [
            name for name in OUTCOME_CLASSES if name not in CONVERTED_CLASSES
        ]
        converted_probabilities = aligned_probabilities(
            self.converted_model, frame, converted_classes, self.features
        )
        failed_probabilities = aligned_probabilities(
            self.failed_model, frame, failed_classes, self.features
        )
        combined = np.zeros((len(frame), len(OUTCOME_CLASSES)))
        positions = {name: index for index, name in enumerate(OUTCOME_CLASSES)}
        for index, name in enumerate(converted_classes):
            combined[:, positions[name]] = (
                conversion_probability * converted_probabilities[:, index]
            )
        for index, name in enumerate(failed_classes):
            combined[:, positions[name]] = (
                (1 - conversion_probability) * failed_probabilities[:, index]
            )
        return combined


class EncodedBoostedClassifier:
    """Allow boosted estimators to train on stable integer-encoded labels."""

    def __init__(self, family):
        self.family = family

    def fit(self, features, target, sample_weight=None):
        self.classes_ = np.array(sorted(pd.Series(target).unique()))
        positions = {name: index for index, name in enumerate(self.classes_)}
        encoded = pd.Series(target).map(positions).to_numpy()
        class_count = len(self.classes_)
        if self.family == "xgboost":
            from xgboost import XGBClassifier

            objective = "binary:logistic" if class_count == 2 else "multi:softprob"
            self.model = XGBClassifier(
                objective=objective,
                eval_metric="logloss" if class_count == 2 else "mlogloss",
                num_class=class_count if class_count > 2 else None,
                n_estimators=500,
                learning_rate=0.03,
                max_depth=3,
                min_child_weight=10,
                subsample=0.8,
                colsample_bytree=0.9,
                reg_lambda=5.0,
                reg_alpha=0.1,
                random_state=24,
                n_jobs=-1,
            )
        elif self.family == "catboost":
            from catboost import CatBoostClassifier

            self.model = CatBoostClassifier(
                loss_function="Logloss" if class_count == 2 else "MultiClass",
                iterations=500,
                learning_rate=0.03,
                depth=5,
                l2_leaf_reg=5.0,
                random_seed=24,
                verbose=False,
                allow_writing_files=False,
                thread_count=-1,
            )
        else:
            raise ValueError(f"Unknown boosted family: {self.family}")
        self.model.fit(features, encoded, sample_weight=sample_weight)
        return self

    def predict_proba(self, features):
        return self.model.predict_proba(features)


class OneStageBoosted:
    def __init__(self, family, features=GO_FEATURES, outcome_classes=OUTCOME_CLASSES):
        self.family = family
        self.features = features
        self.outcome_classes = outcome_classes

    def fit(self, frame):
        self.model = fit_weighted(
            EncodedBoostedClassifier(self.family),
            frame,
            "outcome_class",
            self.features,
        )
        return self

    def predict_proba(self, frame):
        return aligned_probabilities(
            self.model, frame, self.outcome_classes, self.features
        )


class TwoStageBoosted:
    def __init__(self, family, features=GO_FEATURES, outcome_classes=OUTCOME_CLASSES):
        self.family = family
        self.features = features
        self.outcome_classes = outcome_classes

    def fit(self, frame):
        converted = frame["converted"].eq(1)
        self.conversion_model = fit_weighted(
            EncodedBoostedClassifier(self.family),
            frame,
            "converted",
            self.features,
        )
        self.converted_model = fit_weighted(
            EncodedBoostedClassifier(self.family),
            frame.loc[converted],
            "outcome_class",
            self.features,
        )
        self.failed_model = fit_weighted(
            EncodedBoostedClassifier(self.family),
            frame.loc[~converted],
            "outcome_class",
            self.features,
        )
        return self

    def predict_proba(self, frame):
        conversion_probability = self.conversion_model.predict_proba(
            frame[self.features]
        )[:, 1]
        converted_classes = [name for name in self.outcome_classes if name in CONVERTED_CLASSES]
        failed_classes = [name for name in self.outcome_classes if name not in CONVERTED_CLASSES]
        converted_probabilities = aligned_probabilities(
            self.converted_model, frame, converted_classes, self.features
        )
        failed_probabilities = aligned_probabilities(
            self.failed_model, frame, failed_classes, self.features
        )
        combined = np.zeros((len(frame), len(self.outcome_classes)))
        positions = {name: index for index, name in enumerate(self.outcome_classes)}
        for index, name in enumerate(converted_classes):
            combined[:, positions[name]] = conversion_probability * converted_probabilities[:, index]
        for index, name in enumerate(failed_classes):
            combined[:, positions[name]] = (1 - conversion_probability) * failed_probabilities[:, index]
        return combined


__all__ = [
    "OneStageLogistic",
    "OneStageBoosted",
    "SeasonSplit",
    "TwoStageLogistic",
    "TwoStageBoosted",
    "split_frame",
]
