import sys
import os
import yaml
import tensorflow as tf
import pandas as pd
import numpy as np
import netCDF4 as nc
from os.path import exists, join
from goes16ci.data import load_data_serial
from goes16ci.models import train_conv_net_cpu, train_conv_net_gpu, MinMaxScaler2D, StandardScaler2D, seed_everything
from goes16ci.monitor import Monitor, start_timing, end_timing, get_gpu_names, get_gpu_topo, get_cuda_version, get_cudnn_version, get_nccl_version
import argparse
import logging
from datetime import datetime
import platform
from multiprocessing import Pipe, Process
import traceback
import pickle
from sklearn.utils import class_weight
from os import listdir
from os.path import isfile, join
import time
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau
from time import perf_counter
import matplotlib.pyplot as plt
from keras import backend as K
import scipy.io as scio
from scipy import stats
from echo.src.base_objective import BaseObjective
from echo.src.pruners import KerasPruningCallback
sys.path.append('/glade/work/fanda/optimization/echo_opt')
sys.path.append('/glade/work/fanda/util/goes16ci/goes16ci')
#from models_test import train_conv_net_cpu, train_conv_net_gpu, MinMaxScaler2D
import optuna
gpus = tf.config.get_visible_devices("GPU")
for device in gpus:
    print(device)
    tf.config.experimental.set_memory_growth(device, True)


def parse_args():
    parser = argparse.ArgumentParser(description="Run model with a specified lead time.")

    parser.add_argument(
        "--lead_time",
        type=int,
        default=10,
        help="Lead time for prediction (default: 10)"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    lead_time = args.lead_time

    print("Lead time =", lead_time)
    
    seed_everything(4835)
    import argparse
    import numpy as np
    import tensorflow as tf
    from tensorflow import Tensor
    from tensorflow import keras
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Conv2D, ReLU, LeakyReLU, BatchNormalization, MaxPooling2D,\
                                        Add, AveragePooling2D, Flatten, Dense, Dropout, Activation, GaussianDropout, concatenate
    import tensorflow_probability as tfp
    from sklearn.metrics import confusion_matrix, mean_squared_error, brier_score_loss, roc_auc_score, accuracy_score

    def det_relu_bn_drop(inputs,leaky_alpha,dropout_alpha):
        relu = LeakyReLU(alpha=leaky_alpha)(inputs)
        bn = BatchNormalization(-1)(relu)
        drop = Dropout(dropout_alpha)(bn)
        return drop

    def det_residual_block(x, leaky_alpha, dropout_alpha, downsample, filters, kernel_size=3, broader=False):
        y = Conv2D(kernel_size=kernel_size,
                   strides= (1 if not downsample else 2),
                   filters=filters,
                   padding="same", data_format="channels_last")(x)
        y = det_relu_bn_drop(y, leaky_alpha, dropout_alpha)
        y = Conv2D(kernel_size=kernel_size,
                   strides=1,
                   filters=filters,
                   padding="same", data_format="channels_last")(y)
        if downsample:
            x = Conv2D(kernel_size=1,
               strides=2,
               filters=filters,
               padding="same")(x)
        out = Add()([y, x])
        out = det_relu_bn_drop(out, leaky_alpha,dropout_alpha)
        return out

    def create_det_res_net(min_filters, leaky_alpha, dropout_alpha):
        inputs = Input(shape=(32, 32, 7))
        num_filters = min_filters
        x = Conv2D(kernel_size=7,
               strides=1,
               filters=num_filters,
               padding="same", data_format="channels_last")(inputs)
        t = det_relu_bn_drop(x, leaky_alpha, dropout_alpha)
        num_blocks_list = [2, 2, 2]
        for i in range(len(num_blocks_list)):
            num_blocks = num_blocks_list[i]
            for j in range(num_blocks):
                t = det_residual_block(t, leaky_alpha, dropout_alpha, downsample=(j==0 and i!=0), filters=num_filters)
            num_filters *= 2

        t = AveragePooling2D(padding="same", data_format="channels_last")(t)
        t = Flatten()(t)
        t = Dense(1024)(t)
        t = Dense(1)(t)
        outputs = Activation("sigmoid")(t)

        model = Model(inputs, outputs)

        return model
    #lead_time = 30
    # Load determinisitic best run
    config_file = open('/glade/work/fanda/optimization/echo_opt/Bayesian_MOPED_'+str(lead_time)+'min_old/best.yml',"r")
    config = yaml.load(config_file, Loader=yaml.Loader)
    det_config_file = open('/glade/work/fanda/optimization/echo_opt/'+str(lead_time)+'min_old/best.yml',"r")
    det_config = yaml.load(det_config_file, Loader=yaml.Loader)
    leaky_alpha = det_config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = det_config['conv_net_parameters']['dropout_alpha']
    det_resnet = create_det_res_net(det_config['conv_net_parameters']['min_filters'], leaky_alpha,dropout_alpha)
    det_resnet.load_weights('/glade/work/fanda/model_save/model_det_'+str(lead_time)+'min_old.h5')

    # Define posterior
    kernel_posterior_scale_mean=-9.0,
    kernel_posterior_scale_stddev=0.1,
    kernel_posterior_scale_constraint=0.2

    leaky_alpha = config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = 0
    delta = 0.1

    def get_weights_prior(det_resnet, det_resnet_weights_index, weight_index):
        kernel_prior = det_resnet.layers[det_resnet_weights_index[weight_index]].weights[0].numpy()
        bias_prior = det_resnet.layers[det_resnet_weights_index[weight_index]].weights[1].numpy()
        weight_index = weight_index + 1
        return kernel_prior, bias_prior, weight_index

    def get_bias_prior(bias_prior):
        def get_bias_prior_fn(dtype, shape,name, trainable, add_variable_fn):
            prior = tfp.distributions.Independent(tfp.distributions.Normal(
                                              loc = bias_prior,
                                              scale = delta*tf.abs(bias_prior)),
                                              reinterpreted_batch_ndims = 1)
            return prior
        return get_bias_prior_fn

    def get_kernel_prior(kernel_prior):
        def get_kernel_prior_fn(dtype, shape,name, trainable, add_variable_fn):
            prior = tfp.distributions.Independent(tfp.distributions.Normal(
                                              loc = kernel_prior,
                                              scale = delta * tf.abs(kernel_prior)),
                                              reinterpreted_batch_ndims = 4)
            return prior
        return get_kernel_prior_fn

    def get_kernel_prior_ndims_2(kernel_prior):
        def get_kernel_prior_fn(dtype, shape,name, trainable, add_variable_fn):
            prior = tfp.distributions.Independent(tfp.distributions.Normal(
                                              loc = kernel_prior,
                                              scale = delta * tf.abs(kernel_prior)),
                                              reinterpreted_batch_ndims = 2)
            return prior
        return get_kernel_prior_fn

    def get_kernel_posterior_fn(kernel_posterior_scale_mean=-9.0,
                                    kernel_posterior_scale_stddev=0.1,
                                    kernel_posterior_scale_constraint=0.2):
        def _untransformed_scale_constraint(t):
            return tf.clip_by_value(t, -1000, tf.math.log(kernel_posterior_scale_constraint))

        kernel_posterior_fn = tfp.layers.default_mean_field_normal_fn(
            untransformed_scale_initializer=tf.random_normal_initializer(
                mean=kernel_posterior_scale_mean,
                stddev=kernel_posterior_scale_stddev),
            untransformed_scale_constraint=_untransformed_scale_constraint)
        return kernel_posterior_fn

    def get_kernel_divergence_fn(train_size, w=1.0):
        def kernel_divergence_fn(q, p, _):  # need the third ignorable argument
            kernel_divergence = tfp.distributions.kl_divergence(q, p, allow_nan_stats=True) / tf.cast(train_size, tf.float32)
            return w * kernel_divergence

        return kernel_divergence_fn

    # Convert weights into probability distribution
    def conv(n_filter, n_kernel, strides, inputs, kernel_prior, bias_prior, padding = "same"): 
        conv1 = tfp.layers.Convolution2DFlipout(
                            n_filter, 
                            n_kernel,
                            strides=strides,
                            padding=padding,
                            kernel_posterior_fn = tfp.layers.util.default_mean_field_normal_fn(is_singular=False),
                            kernel_posterior_tensor_fn=(lambda d: d.sample()),
                            kernel_prior_fn = get_kernel_prior(kernel_prior),

                            kernel_divergence_fn = None,#(lambda q, p, _: tfp.distributions.kl_divergence(q, p, allow_nan_stats=True)),
                            bias_posterior_fn = tfp.layers.util.default_mean_field_normal_fn(is_singular=False),
                            bias_posterior_tensor_fn=(lambda d: d.sample()),
                            bias_prior_fn = get_bias_prior(bias_prior),
                            bias_divergence_fn = None,#(lambda q, p, _: tfp.distributions.kl_divergence(q, p, allow_nan_stats=True)),
                            data_format="channels_last"
                            )
        w = conv1.add_weight(name=conv1.name + '/kl_loss_weight', initializer=tf.initializers.constant(1.0), trainable=False)#False)
        conv1.kernel_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w) 
        conv1.bias_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)  
        return conv1(inputs)

    def relu_bn_drop(inputs):
        relu = LeakyReLU(alpha=leaky_alpha)(inputs)#relu = ReLU()(bn)
        bn = BatchNormalization(-1)(relu)
        drop = Dropout(dropout_alpha)(bn)
        return drop

    def residual_block(x, det_resnet, det_resnet_weights_index, weight_index, downsample, filters, kernel_size=3, broader=False):
        kernel_prior, bias_prior, weight_index = get_weights_prior(det_resnet, det_resnet_weights_index, weight_index)
        y = conv(filters, kernel_size, 1 if not downsample else 2, x, kernel_prior, bias_prior)
        y = relu_bn_drop(y)
        kernel_prior, bias_prior, weight_index = get_weights_prior(det_resnet, det_resnet_weights_index, weight_index)
        y = conv(filters, kernel_size, 1, y, kernel_prior, bias_prior)
        if downsample:
            kernel_prior, bias_prior, weight_index = get_weights_prior(det_resnet, det_resnet_weights_index, weight_index)
            x = conv(filters, 1, 2, x, kernel_prior, bias_prior, padding="same")
        out = Add()([y, x])
        out = relu_bn_drop(out)
        return out, weight_index

    def create_res_net(min_filters, det_resnet):
        # Find conv layers in deterministic ResNet
        det_resnet_weights_index = []
        for i in range(len(det_resnet.layers)):
            if det_resnet.layers[i].name.startswith('conv2d') or det_resnet.layers[i].name.startswith('dense'):
                det_resnet_weights_index.append(i)
        weight_index = 0

        # Initialize Bayesian ResNet
        inputs = Input(shape=(32, 32, 7))
        num_filters = min_filters #64

        kernel_prior, bias_prior, weight_index = get_weights_prior(det_resnet, det_resnet_weights_index, weight_index)
        x = conv(num_filters, 7, 1, inputs, kernel_prior, bias_prior)

        t = relu_bn_drop(x)
        num_blocks_list = [2, 2, 2]
        for i in range(len(num_blocks_list)):
            num_blocks = num_blocks_list[i]
            for j in range(num_blocks):
                t, weight_index = residual_block(t, det_resnet, det_resnet_weights_index, weight_index, downsample=(j==0 and i!=0), filters=num_filters)
            num_filters *= 2

        t = AveragePooling2D(padding="same", data_format="channels_last")(t)
        t = Flatten()(t)
        kernel_prior, bias_prior, weight_index = get_weights_prior(det_resnet, det_resnet_weights_index, weight_index)
        dense1 = tfp.layers.DenseFlipout(
            1024,
            kernel_posterior_fn = tfp.layers.util.default_mean_field_normal_fn(is_singular=False),
            kernel_posterior_tensor_fn=(lambda d: d.sample()),
            kernel_prior_fn = get_kernel_prior_ndims_2(kernel_prior),
            kernel_divergence_fn = None,#(lambda q, p, _: tfp.distributions.kl_divergence(q, p, allow_nan_stats=True)),
            bias_posterior_fn = tfp.layers.util.default_mean_field_normal_fn(is_singular=False),
            bias_posterior_tensor_fn=(lambda d: d.sample()),
            bias_prior_fn = get_bias_prior(bias_prior),
            bias_divergence_fn = None)#kernel_divergence_fn=None
        w = dense1.add_weight(name = dense1.name+'/kl_loss_weight', shape=(), initializer=tf.initializers.constant(1.0), trainable=False)#False)
        dense1.kernel_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)
        dense1.bias_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)

        t = dense1(t)
        kernel_prior, bias_prior, weight_index = get_weights_prior(det_resnet, det_resnet_weights_index, weight_index)
        dense2 = tfp.layers.DenseFlipout(
            1,
            activation='sigmoid',
            kernel_posterior_fn = tfp.layers.util.default_mean_field_normal_fn(is_singular=False),
            kernel_posterior_tensor_fn=(lambda d: d.sample()),
            kernel_prior_fn = get_kernel_prior_ndims_2(kernel_prior),
            kernel_divergence_fn = None,#(lambda q, p, _: tfp.distributions.kl_divergence(q, p, allow_nan_stats=True)),
            bias_posterior_fn = tfp.layers.util.default_mean_field_normal_fn(is_singular=False),
            bias_posterior_tensor_fn=(lambda d: d.sample()),
            bias_prior_fn = get_bias_prior(bias_prior),
            bias_divergence_fn = None)#kernel_divergence_fn=None
        w = dense2.add_weight(name = dense2.name+'/kl_loss_weight', shape=(), initializer=tf.initializers.constant(1.0), trainable=False)
        dense2.kernel_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)
        dense2.bias_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)
        outputs = dense2(t)
        model = Model(inputs, outputs)
        return model

    # Define log-likelihood
    def neg_log_likelihood_bayesian(y_true, y_pred):
        labels_distribution = tfp.distributions.Categorical(logits=y_pred)
        log_likelihood = labels_distribution.log_prob(tf.argmax(input=y_true, axis=1))
        loss = -tf.reduce_mean(input_tensor=log_likelihood)
        return loss

    def neg_log_likelihood(y_true, y_pred):
        y_pred_softmax = keras.layers.Activation('softmax')(y_pred)  # logits to softmax
        loss = keras.losses.categorical_crossentropy(y_true, y_pred_softmax)
        return loss

    # ELBO loss function
    def get_elbo(num):
        def elbo(y_true, y_pred, kl_weight=1.0, kl_start_epoch=0, annealing_factor=50):
            neg_log_likelihood = tf.losses.binary_crossentropy(y_true, y_pred)
            kl_divergence = sum(model.losses) #tf.math.abs(sum(model.losses))  # Accumulate all regularization losses
            elbo_loss = neg_log_likelihood + kl_weight * kl_divergence / (len(train_label) * num)#*(4-5), step down around 21 epoch#config['conv_net_parameters']['batch_size']
            return elbo_loss
        return elbo

    def BSS(y_true, y_pred):
        model_brier_score = tf.keras.losses.mean_squared_error(y_true, y_pred)
        climo_brier_score = tf.keras.losses.mean_squared_error(y_true, tf.ones_like(y_true) * tf.reduce_sum(y_true) / tf.cast(tf.size(y_true), tf.float32))
        model_brier_skill_score = 1 - model_brier_score / climo_brier_score   
        return model_brier_skill_score

    def get_rho(sigma, delta):
        """
        sigma is represented by softplus function  'sigma = log(1 + exp(rho))' to make sure it 
        remains always positive and non-transformed 'rho' gets updated during backprop.
        """
        rho = tf.math.log(tf.math.expm1(delta * tf.math.abs(sigma)) + 1e-20)
        return rho

    train_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/train_lead'+str(lead_time)+'.mat')
    train_data_scaled = train_data['train_data_scaled']
    train_label = train_data['train_label'].squeeze()
    val_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/val_lead'+str(lead_time)+'.mat')
    val_data_scaled = val_data['val_data_scaled']
    val_label = val_data['val_label'].squeeze()
    print(np.shape(train_data_scaled))
    print(np.shape(val_data_scaled))
    num = config['conv_net_parameters']['num']
    model = create_res_net(config['conv_net_parameters']['min_filters'], det_resnet)

    # MOPED
    for i in range(len(det_resnet.layers)):
        if det_resnet.layers[i].name.startswith('conv2d') or det_resnet.layers[i].name.startswith('dense'):
            # Set surrogate posterior (mu_weight, rho_weight, mu_bias, rho_bias, KL_weight=1.0)
            model.layers[i].weights[0].assign(det_resnet.layers[i].weights[0].numpy())
            model.layers[i].weights[1].assign(get_rho(det_resnet.layers[i].weights[0].numpy(), delta))
            model.layers[i].weights[2].assign(det_resnet.layers[i].weights[1].numpy())
            model.layers[i].weights[3].assign(get_rho(det_resnet.layers[i].weights[1].numpy(), delta))
        if det_resnet.layers[i].name.startswith('batch'):
            for j in range(len(det_resnet.layers[i].weights)):
                model.layers[i].weights[j].assign(det_resnet.layers[i].weights[j].numpy())

    optimizer = keras.optimizers.Adam(learning_rate=config['conv_net_parameters']['learning_rate'])
    model.compile(
        optimizer=optimizer,
        loss=get_elbo(num),
        metrics=[get_elbo(num),'binary_crossentropy','AUC',BSS]
    )
    fn = "/glade/work/fanda/model_save/model_Bay_MOPED_"+str(lead_time)+"min_best_trial.h5"
    monitor = 'val_elbo'
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        fn, save_weights_only=True, save_best_only=True, mode="max",
        monitor='val_auc'
    )
    reducelr = tf.keras.callbacks.ReduceLROnPlateau(
        patience=3, mode="min", monitor=monitor, # factor=0.2
        verbose=1#, min_delta=0.0
    )
    earlystop = tf.keras.callbacks.EarlyStopping(
        patience=10, mode="min", restore_best_weights=True,
        monitor=monitor
    )
    callbacks = [checkpoint, reducelr, earlystop]

    history = model.fit(
        train_data_scaled, train_label,
        epochs=config['conv_net_parameters']['epochs'],
        batch_size=config['conv_net_parameters']['batch_size'],
        validation_data=(val_data_scaled, val_label),
        callbacks=callbacks
    )
    scio.savemat('/glade/work/fanda/output_save/history_Bay_MOPED_'+str(lead_time)+'min_best_trial.mat',\
                 {'val_elbo':history.history['val_elbo'], 'val_KL_loss':np.array(history.history['val_loss'])/(num*len(train_label)),\
                 'val_binary_crossentropy':history.history['val_binary_crossentropy'],\
                 'val_auc':history.history['val_auc'], 'train_auc':history.history['auc'],\
                 'val_BSS':history.history['val_BSS'], 'train_BSS':history.history['BSS']})
    print(np.max(history.history['val_auc']))