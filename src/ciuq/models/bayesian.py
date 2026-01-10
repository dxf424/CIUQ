"""Bayesian model helpers shared across pipelines."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Callable

import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Activation,
    Add,
    AveragePooling2D,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    LeakyReLU,
)


def get_kernel_posterior_fn(
    kernel_posterior_scale_mean: float = -9.0,
    kernel_posterior_scale_stddev: float = 0.1,
    kernel_posterior_scale_constraint: float = 0.2,
) -> Callable[..., tfp.distributions.Distribution]:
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


def get_kernel_divergence_fn(
    train_size: int, weight: float | tf.Tensor = 1.0
) -> Callable[[tf.Tensor, tf.Tensor, tf.Tensor], tf.Tensor]:
    """Return a KL divergence function normalized by the training size."""

    def kernel_divergence_fn(q, p, _):
        kernel_divergence = tfp.distributions.kl_divergence(q, p) / tf.cast(
            train_size, tf.float32
        )
        return weight * kernel_divergence

    return kernel_divergence_fn


def build_elbo_loss(model: Model, train_size: int, num: int):
    """Return an ELBO loss function using the model's KL losses."""

    def elbo(y_true, y_pred, kl_weight=1.0, kl_start_epoch=0, annealing_factor=50):
        del kl_start_epoch, annealing_factor
        neg_log_likelihood = tf.losses.binary_crossentropy(y_true, y_pred)
        kl_divergence = sum(model.losses)
        return neg_log_likelihood + kl_weight * kl_divergence / (train_size * num)

    return elbo


def _add_kl_divergence(
    layer: tf.keras.layers.Layer,
    batch_size: int,
    include_bias: bool = False,
) -> None:
    weight = layer.add_weight(
        name=f"{layer.name}/kl_loss_weight",
        shape=(),
        initializer=tf.initializers.constant(1.0),
        trainable=False,
    )
    layer.kernel_divergence_fn = get_kernel_divergence_fn(batch_size, weight)
    if include_bias:
        layer.bias_divergence_fn = get_kernel_divergence_fn(batch_size, weight)


def _relu_bn_drop(inputs, leaky_alpha: float, dropout_rate: float):
    relu = LeakyReLU(alpha=leaky_alpha)(inputs)
    bn = BatchNormalization(-1)(relu)
    return Dropout(dropout_rate)(bn)


def build_bayesian_resnet(
    *,
    batch_size: int,
    min_filters: int,
    leaky_alpha: float,
    dropout_rate: float = 0.0,
    input_shape: tuple[int, int, int] = (32, 32, 7),
    num_blocks_list: Iterable[int] = (2, 2, 2),
    dense_units: int = 1024,
    output_units: int = 1,
    activation: str = "sigmoid",
    kernel_posterior_scale_mean: float = -9.0,
    kernel_posterior_scale_stddev: float = 0.1,
    kernel_posterior_scale_constraint: float = 0.2,
) -> Model:
    """Build a Bayesian ResNet with Flipout layers."""

    kernel_posterior_fn = get_kernel_posterior_fn(
        kernel_posterior_scale_mean,
        kernel_posterior_scale_stddev,
        kernel_posterior_scale_constraint,
    )

    def conv(filters, kernel_size, strides, inputs, padding="same"):
        conv_layer = tfp.layers.Convolution2DFlipout(
            filters,
            kernel_size,
            strides=strides,
            padding=padding,
            kernel_posterior_fn=kernel_posterior_fn,
            kernel_divergence_fn=None,
            data_format="channels_last",
        )
        _add_kl_divergence(conv_layer, batch_size)
        return conv_layer(inputs)

    def residual_block(x, downsample, filters, kernel_size=3):
        y = conv(filters, kernel_size, 1 if not downsample else 2, x)
        y = _relu_bn_drop(y, leaky_alpha, dropout_rate)
        y = conv(filters, kernel_size, 1, y)
        if downsample:
            x = conv(filters, 1, 2, x, padding="same")
        out = Add()([y, x])
        return _relu_bn_drop(out, leaky_alpha, dropout_rate)

    inputs = Input(shape=input_shape)
    num_filters = min_filters
    x = conv(num_filters, 7, 1, inputs)
    t = _relu_bn_drop(x, leaky_alpha, dropout_rate)

    for block_count in num_blocks_list:
        for block_index in range(block_count):
            t = residual_block(
                t,
                downsample=(block_index == 0 and num_filters != min_filters),
                filters=num_filters,
            )
        num_filters *= 2

    t = AveragePooling2D(padding="same", data_format="channels_last")(t)
    t = Flatten()(t)

    dense1 = tfp.layers.DenseFlipout(
        dense_units,
        kernel_posterior_fn=kernel_posterior_fn,
        kernel_divergence_fn=None,
    )
    _add_kl_divergence(dense1, batch_size)
    t = dense1(t)

    dense2 = tfp.layers.DenseFlipout(
        output_units,
        kernel_posterior_fn=kernel_posterior_fn,
        activation=activation,
        kernel_divergence_fn=None,
    )
    _add_kl_divergence(dense2, batch_size)
    outputs = dense2(t)

    return Model(inputs, outputs)


def build_det_resnet(
    *,
    min_filters: int,
    leaky_alpha: float,
    dropout_rate: float,
    input_shape: tuple[int, int, int] = (32, 32, 7),
    num_blocks_list: Iterable[int] = (2, 2, 2),
    dense_units: int = 1024,
    output_units: int = 1,
) -> Model:
    """Build the deterministic ResNet used to seed MOPED priors."""

    def det_residual_block(x, downsample, filters, kernel_size=3):
        y = Conv2D(
            kernel_size=kernel_size,
            strides=1 if not downsample else 2,
            filters=filters,
            padding="same",
            data_format="channels_last",
        )(x)
        y = _relu_bn_drop(y, leaky_alpha, dropout_rate)
        y = Conv2D(
            kernel_size=kernel_size,
            strides=1,
            filters=filters,
            padding="same",
            data_format="channels_last",
        )(y)
        if downsample:
            x = Conv2D(
                kernel_size=1,
                strides=2,
                filters=filters,
                padding="same",
            )(x)
        out = Add()([y, x])
        return _relu_bn_drop(out, leaky_alpha, dropout_rate)

    inputs = Input(shape=input_shape)
    num_filters = min_filters
    x = Conv2D(
        kernel_size=7,
        strides=1,
        filters=num_filters,
        padding="same",
        data_format="channels_last",
    )(inputs)
    t = _relu_bn_drop(x, leaky_alpha, dropout_rate)

    for block_count in num_blocks_list:
        for block_index in range(block_count):
            t = det_residual_block(
                t,
                downsample=(block_index == 0 and num_filters != min_filters),
                filters=num_filters,
            )
        num_filters *= 2

    t = AveragePooling2D(padding="same", data_format="channels_last")(t)
    t = Flatten()(t)
    t = Dense(dense_units)(t)
    t = Dense(output_units)(t)
    outputs = Activation("sigmoid")(t)

    return Model(inputs, outputs)


def build_moped_bayesian_resnet(
    *,
    det_resnet: Model,
    batch_size: int,
    min_filters: int,
    leaky_alpha: float,
    dropout_rate: float = 0.0,
    delta: float = 0.1,
    input_shape: tuple[int, int, int] = (32, 32, 7),
    num_blocks_list: Iterable[int] = (2, 2, 2),
    dense_units: int = 1024,
    output_units: int = 1,
) -> Model:
    """Build a MOPED-initialized Bayesian ResNet."""

    det_resnet_weights_index = [
        idx
        for idx, layer in enumerate(det_resnet.layers)
        if layer.name.startswith("conv2d") or layer.name.startswith("dense")
    ]
    weight_index = 0

    def get_weights_prior():
        nonlocal weight_index
        kernel_prior = det_resnet.layers[det_resnet_weights_index[weight_index]].weights[
            0
        ].numpy()
        bias_prior = det_resnet.layers[det_resnet_weights_index[weight_index]].weights[
            1
        ].numpy()
        weight_index += 1
        return kernel_prior, bias_prior

    def get_bias_prior(bias_prior):
        def get_bias_prior_fn(dtype, shape, name, trainable, add_variable_fn):
            del dtype, shape, name, trainable, add_variable_fn
            return tfp.distributions.Independent(
                tfp.distributions.Normal(
                    loc=bias_prior,
                    scale=delta * tf.abs(bias_prior),
                ),
                reinterpreted_batch_ndims=1,
            )

        return get_bias_prior_fn

    def get_kernel_prior(kernel_prior):
        def get_kernel_prior_fn(dtype, shape, name, trainable, add_variable_fn):
            del dtype, shape, name, trainable, add_variable_fn
            return tfp.distributions.Independent(
                tfp.distributions.Normal(
                    loc=kernel_prior,
                    scale=delta * tf.abs(kernel_prior),
                ),
                reinterpreted_batch_ndims=4,
            )

        return get_kernel_prior_fn

    def get_kernel_prior_ndims_2(kernel_prior):
        def get_kernel_prior_fn(dtype, shape, name, trainable, add_variable_fn):
            del dtype, shape, name, trainable, add_variable_fn
            return tfp.distributions.Independent(
                tfp.distributions.Normal(
                    loc=kernel_prior,
                    scale=delta * tf.abs(kernel_prior),
                ),
                reinterpreted_batch_ndims=2,
            )

        return get_kernel_prior_fn

    def conv(filters, kernel_size, strides, inputs, kernel_prior, bias_prior, padding="same"):
        conv_layer = tfp.layers.Convolution2DFlipout(
            filters,
            kernel_size,
            strides=strides,
            padding=padding,
            kernel_posterior_fn=tfp.layers.util.default_mean_field_normal_fn(
                is_singular=False
            ),
            kernel_posterior_tensor_fn=(lambda d: d.sample()),
            kernel_prior_fn=get_kernel_prior(kernel_prior),
            kernel_divergence_fn=None,
            bias_posterior_fn=tfp.layers.util.default_mean_field_normal_fn(
                is_singular=False
            ),
            bias_posterior_tensor_fn=(lambda d: d.sample()),
            bias_prior_fn=get_bias_prior(bias_prior),
            bias_divergence_fn=None,
            data_format="channels_last",
        )
        _add_kl_divergence(conv_layer, batch_size, include_bias=True)
        return conv_layer(inputs)

    def residual_block(x, downsample, filters, kernel_size=3):
        kernel_prior, bias_prior = get_weights_prior()
        y = conv(filters, kernel_size, 1 if not downsample else 2, x, kernel_prior, bias_prior)
        y = _relu_bn_drop(y, leaky_alpha, dropout_rate)
        kernel_prior, bias_prior = get_weights_prior()
        y = conv(filters, kernel_size, 1, y, kernel_prior, bias_prior)
        if downsample:
            kernel_prior, bias_prior = get_weights_prior()
            x = conv(filters, 1, 2, x, kernel_prior, bias_prior, padding="same")
        out = Add()([y, x])
        return _relu_bn_drop(out, leaky_alpha, dropout_rate)

    inputs = Input(shape=input_shape)
    num_filters = min_filters
    kernel_prior, bias_prior = get_weights_prior()
    x = conv(num_filters, 7, 1, inputs, kernel_prior, bias_prior)

    t = _relu_bn_drop(x, leaky_alpha, dropout_rate)

    for block_count in num_blocks_list:
        for block_index in range(block_count):
            t = residual_block(
                t,
                downsample=(block_index == 0 and num_filters != min_filters),
                filters=num_filters,
            )
        num_filters *= 2

    t = AveragePooling2D(padding="same", data_format="channels_last")(t)
    t = Flatten()(t)

    kernel_prior, bias_prior = get_weights_prior()
    dense1 = tfp.layers.DenseFlipout(
        dense_units,
        kernel_posterior_fn=tfp.layers.util.default_mean_field_normal_fn(
            is_singular=False
        ),
        kernel_posterior_tensor_fn=(lambda d: d.sample()),
        kernel_prior_fn=get_kernel_prior_ndims_2(kernel_prior),
        kernel_divergence_fn=None,
        bias_posterior_fn=tfp.layers.util.default_mean_field_normal_fn(
            is_singular=False
        ),
        bias_posterior_tensor_fn=(lambda d: d.sample()),
        bias_prior_fn=get_bias_prior(bias_prior),
        bias_divergence_fn=None,
    )
    _add_kl_divergence(dense1, batch_size, include_bias=True)
    t = dense1(t)

    kernel_prior, bias_prior = get_weights_prior()
    dense2 = tfp.layers.DenseFlipout(
        output_units,
        kernel_posterior_fn=tfp.layers.util.default_mean_field_normal_fn(
            is_singular=False
        ),
        kernel_posterior_tensor_fn=(lambda d: d.sample()),
        kernel_prior_fn=get_kernel_prior_ndims_2(kernel_prior),
        kernel_divergence_fn=None,
        bias_posterior_fn=tfp.layers.util.default_mean_field_normal_fn(
            is_singular=False
        ),
        bias_posterior_tensor_fn=(lambda d: d.sample()),
        bias_prior_fn=get_bias_prior(bias_prior),
        bias_divergence_fn=None,
        activation="sigmoid",
    )
    _add_kl_divergence(dense2, batch_size, include_bias=True)
    outputs = dense2(t)

    return Model(inputs, outputs)
