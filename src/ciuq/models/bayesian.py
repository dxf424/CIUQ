"""Bayesian layer helpers shared across model scripts."""

from __future__ import annotations

import tensorflow as tf
import tensorflow_probability as tfp


def get_kernel_posterior_fn(
    kernel_posterior_scale_mean: float = -9.0,
    kernel_posterior_scale_stddev: float = 0.1,
    kernel_posterior_scale_constraint: float = 0.2,
):
    """Return a kernel posterior distribution factory for Flipout layers."""

    def _untransformed_scale_constraint(tensor):
        return tf.clip_by_value(
            tensor, -1000, tf.math.log(kernel_posterior_scale_constraint)
        )

    return tfp.layers.default_mean_field_normal_fn(
        untransformed_scale_initializer=tf.random_normal_initializer(
            mean=kernel_posterior_scale_mean,
            stddev=kernel_posterior_scale_stddev,
        ),
        untransformed_scale_constraint=_untransformed_scale_constraint,
    )


def get_kernel_divergence_fn(train_size: int, weight: float | tf.Tensor = 1.0):
    """Return a KL divergence function normalized by the training size."""

    def kernel_divergence_fn(q, p, _):
        kernel_divergence = tfp.distributions.kl_divergence(q, p) / tf.cast(
            train_size, tf.float32
        )
        return weight * kernel_divergence

    return kernel_divergence_fn
