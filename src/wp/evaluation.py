"""Probability-focused evaluation for win-probability models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def calibration_table(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int = 10,
    sample_weight: np.ndarray | None = None,
) -> list[dict[str, float | int]]:
    values = pd.DataFrame(
        {
            "target": y_true,
            "probability": probabilities,
            "weight": 1.0 if sample_weight is None else sample_weight,
        }
    )
    values["bin"] = pd.cut(
        values["probability"],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True,
        labels=False,
    )
    rows: list[dict[str, float | int]] = []
    for bin_id, group in values.groupby("bin", observed=True):
        weight = group["weight"].to_numpy()
        rows.append(
            {
                "bin": int(bin_id),
                "rows": int(len(group)),
                "mean_prediction": float(
                    np.average(group["probability"], weights=weight)
                ),
                "observed_win_rate": float(
                    np.average(group["target"], weights=weight)
                ),
            }
        )
    return rows


def probability_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> dict:
    probabilities = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
    y_true = np.asarray(y_true)
    return {
        "rows": int(len(y_true)),
        "log_loss": float(log_loss(y_true, probabilities, sample_weight=sample_weight)),
        "brier_score": float(
            brier_score_loss(y_true, probabilities, sample_weight=sample_weight)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities, sample_weight=sample_weight)
        ),
        "calibration": calibration_table(
            y_true,
            probabilities,
            sample_weight=sample_weight,
        ),
    }

