"""Probability evaluation for multiclass fourth-down outcomes."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss

from src.go_model.data import CONVERTED_CLASSES, OUTCOME_CLASSES


def outcome_metrics(
    frame,
    probabilities,
    outcome_classes=OUTCOME_CLASSES,
    converted_classes=CONVERTED_CLASSES,
):
    target = frame["outcome_class"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    one_hot = np.column_stack([target == name for name in outcome_classes]).astype(float)
    class_brier = {
        name: float(np.average((probabilities[:, index] - one_hot[:, index]) ** 2, weights=weights))
        for index, name in enumerate(outcome_classes)
    }
    converted_indices = [
        index for index, name in enumerate(outcome_classes) if name in converted_classes
    ]
    conversion_probability = probabilities[:, converted_indices].sum(axis=1)
    converted = frame["converted"].to_numpy()
    target_positions = np.array(
        [{name: index for index, name in enumerate(outcome_classes)}[name] for name in target]
    )
    observed_probabilities = np.clip(
        probabilities[np.arange(len(frame)), target_positions], 1e-12, 1.0
    )
    return {
        "rows": len(frame),
        "multiclass_log_loss": float(
            np.average(-np.log(observed_probabilities), weights=weights)
        ),
        "multiclass_brier": float(
            np.average(np.sum((probabilities - one_hot) ** 2, axis=1), weights=weights)
        ),
        "conversion_log_loss": float(
            log_loss(converted, conversion_probability, sample_weight=weights)
        ),
        "conversion_brier": float(
            np.average((conversion_probability - converted) ** 2, weights=weights)
        ),
        "class_brier": class_brier,
        "class_rows": {name: int((target == name).sum()) for name in outcome_classes},
    }
