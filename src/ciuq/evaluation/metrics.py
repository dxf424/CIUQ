"""Evaluation metrics shared across scripts and notebooks."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def BSS(y_true, y_pred):
    """Compute the Brier Skill Score (BSS)."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    model_brier_score = tf.keras.losses.mean_squared_error(y_true, y_pred)
    climo_brier_score = tf.keras.losses.mean_squared_error(
        y_true,
        tf.ones_like(y_true) * tf.reduce_sum(y_true) / tf.cast(tf.size(y_true), tf.float32),
    )
    model_brier_skill_score = 1 - model_brier_score / climo_brier_score
    return model_brier_skill_score


def bootstrap_confidence_interval(
    y_true,
    y_pred,
    BSS_function=BSS,
    n: int = 100,
    ci: int = 95,
):
    """Bootstrap confidence interval for a metric function (default BSS)."""
    np.random.seed(42)
    bootstrap_scores = []
    for _ in range(n):
        indices = np.random.choice(range(len(y_true)), len(y_true), replace=True)
        score = BSS_function(y_true[indices], y_pred[indices])
        bootstrap_scores.append(score)

    lower_percentile = (100 - ci) / 2
    upper_percentile = 100 - lower_percentile
    confidence_lower = np.percentile(bootstrap_scores, lower_percentile)
    confidence_upper = np.percentile(bootstrap_scores, upper_percentile)

    return confidence_lower, confidence_upper
