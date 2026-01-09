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

import numpy as np
import tensorflow as tf
from tensorflow import Tensor
from tensorflow import keras
import tensorflow_probability as tfp
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, ReLU, LeakyReLU, BatchNormalization, MaxPooling2D,\
                                    Add, AveragePooling2D, Flatten, Dense, Dropout, Activation, concatenate
# Metric functions
from sklearn.metrics import confusion_matrix, mean_squared_error, brier_score_loss, roc_auc_score, accuracy_score

import argparse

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

    # Your code using lead_time

    config_file = open('/glade/work/fanda/optimization/echo_opt/Bayesian_'+str(lead_time)+'min_old/best.yml',"r")
    config = yaml.load(config_file, Loader=yaml.Loader)
    seed_everything(4835)
    det_config_file = open('/glade/work/fanda/optimization/echo_opt/'+str(lead_time)+'min_old/best.yml',"r")
    det_config = yaml.load(det_config_file, Loader=yaml.Loader)
    import numpy as np
    import tensorflow as tf
    from tensorflow import Tensor
    from tensorflow import keras
    import tensorflow_probability as tfp
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Conv2D, ReLU, LeakyReLU, BatchNormalization, MaxPooling2D,\
                                        Add, AveragePooling2D, Flatten, Dense, Dropout, Activation, concatenate
    # Metric functions
    from sklearn.metrics import confusion_matrix, mean_squared_error, brier_score_loss, roc_auc_score, accuracy_score


    # Define posterior
    kernel_posterior_scale_mean=config['conv_net_parameters']['kernel_posterior_scale_mean']#-9.0,
    kernel_posterior_scale_stddev=0.1,
    kernel_posterior_scale_constraint=0.2

    leaky_alpha = config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = 0

    def get_kernel_posterior_fn(kernel_posterior_scale_mean=-9.0,
                                    kernel_posterior_scale_stddev=0.1,
                                    kernel_posterior_scale_constraint=0.2):
        """
        Get the kernel posterior distribution
        # Arguments
            kernel_posterior_scale_mean (float): kernel posterior's scale mean.
            kernel_posterior_scale_stddev (float): the initial kernel posterior's scale stddev.
                ```
                q(W|x) ~ N(mu, var),
                log_var ~ N(kernel_posterior_scale_mean, kernel_posterior_scale_stddev)
                ````
            kernel_posterior_scale_constraint (float): the log value to constrain the log variance throughout training.
                i.e. log_var <= log(kernel_posterior_scale_constraint).
        # Returns
            kernel_posterior_fn: kernel posterior distribution
        """

        def _untransformed_scale_constraint(t):
            return tf.clip_by_value(t, -1000, tf.math.log(kernel_posterior_scale_constraint))

        kernel_posterior_fn = tfp.layers.default_mean_field_normal_fn(
            untransformed_scale_initializer=tf.random_normal_initializer(
                mean=kernel_posterior_scale_mean,
                stddev=kernel_posterior_scale_stddev),
            untransformed_scale_constraint=_untransformed_scale_constraint)
        return kernel_posterior_fn

    def get_kernel_divergence_fn(train_size, w=1.0):
        """
        Get the kernel Kullback-Leibler divergence function
        # Arguments
            train_size (int): size of the training dataset for normalization
            w (float): weight to the function
        # Returns
            kernel_divergence_fn: kernel Kullback-Leibler divergence function
        """

        def kernel_divergence_fn(q, p, _):  # need the third ignorable argument
            kernel_divergence = tfp.distributions.kl_divergence(q, p) / tf.cast(train_size, tf.float32)
            return w * kernel_divergence

        return kernel_divergence_fn

    # Convert weights into probability distribution
    def conv(n_filter, n_kernel, strides, inputs, padding = "same"):
        conv1 = tfp.layers.Convolution2DFlipout(n_filter, n_kernel, strides=strides, padding=padding, kernel_posterior_fn=get_kernel_posterior_fn(), kernel_divergence_fn=None, data_format="channels_last") #kernel_divergence_fn=None, 
        w = conv1.add_weight(name=conv1.name + '/kl_loss_weight', initializer=tf.initializers.constant(1.0), trainable=False)#False)
        conv1.kernel_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)  
        return conv1(inputs)

    def relu_bn_drop(inputs):
        relu = LeakyReLU(alpha=leaky_alpha)(inputs)#relu = ReLU()(bn)
        bn = BatchNormalization(-1)(relu)
        drop = Dropout(dropout_alpha)(bn)
        return drop

    def residual_block(x, downsample, filters, kernel_size=3, broader=False):
        y = conv(filters, kernel_size, 1 if not downsample else 2, x)
        y = relu_bn_drop(y)
        y = conv(filters, kernel_size, 1, y)
        if downsample:
            x = conv(filters, 1, 2, x, padding="same")
        out = Add()([y, x])
        out = relu_bn_drop(out)
        return out

    def create_res_net():
        inputs = Input(shape=(32, 32, 7))
        num_filters = det_config['conv_net_parameters']['min_filters']
        x = conv(num_filters, 7, 1, inputs)
        t = relu_bn_drop(x)
        num_blocks_list = [2, 2, 2]
        for i in range(len(num_blocks_list)):
            num_blocks = num_blocks_list[i]
            for j in range(num_blocks):
                t = residual_block(t, downsample=(j==0 and i!=0), filters=num_filters)
            num_filters *= 2

        t = AveragePooling2D(padding="same", data_format="channels_last")(t)
        t = Flatten()(t)
        dense1 = tfp.layers.DenseFlipout(
            1024,
            kernel_posterior_fn=get_kernel_posterior_fn(),
            kernel_divergence_fn=None)
        w = dense1.add_weight(name = dense1.name+'/kl_loss_weight', shape=(), initializer=tf.initializers.constant(1.0), trainable=False)#False)
        dense1.kernel_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)
        t = dense1(t)
        dense2 = tfp.layers.DenseFlipout(
            1,
            kernel_posterior_fn=get_kernel_posterior_fn(),
            activation='sigmoid',
            kernel_divergence_fn=None)
        w = dense2.add_weight(name = dense2.name+'/kl_loss_weight', shape=(), initializer=tf.initializers.constant(1.0), trainable=False)#False)
        dense2.kernel_divergence_fn = get_kernel_divergence_fn(config['conv_net_parameters']['batch_size'], w)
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
            kl_divergence = sum(model.losses) 
            elbo_loss = neg_log_likelihood + kl_weight * kl_divergence / (len(train_label) * num)#*(4-5), step down around 21 epoch#config['conv_net_parameters']['batch_size']
            return elbo_loss
        return elbo

    def BSS(y_true, y_pred):
        model_brier_score = tf.keras.losses.mean_squared_error(y_true, y_pred)

        climo_brier_score = tf.keras.losses.mean_squared_error(y_true, tf.ones_like(y_true) * tf.reduce_sum(y_true) / tf.cast(tf.size(y_true), tf.float32))

        model_brier_skill_score = 1 - model_brier_score / climo_brier_score

        return model_brier_skill_score

    train_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/train_lead'+str(lead_time)+'.mat')
    train_data_scaled = train_data['train_data_scaled']
    train_label = train_data['train_label'].squeeze()
    val_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/val_lead'+str(lead_time)+'.mat')
    val_data_scaled = val_data['val_data_scaled']
    val_label = val_data['val_label'].squeeze()
    print(np.shape(train_data_scaled))
    print(np.shape(val_data_scaled))
    num=config['conv_net_parameters']['num']
    model = create_res_net()
    optimizer = keras.optimizers.Adam(learning_rate=config['conv_net_parameters']['learning_rate'])
    model.compile(
        optimizer=optimizer,
        loss=get_elbo(num),
        metrics=[get_elbo(num),'binary_crossentropy','AUC',BSS]
    )

    fn = "/glade/work/fanda/model_save/model_Bay_"+str(lead_time)+"min_best_trial.h5"
    monitor = 'val_elbo'
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        fn, save_weights_only=True, save_best_only=True, mode="max",
        monitor='val_auc'
    )
    reducelr = tf.keras.callbacks.ReduceLROnPlateau(
        patience=3, mode="min", monitor=monitor,
        verbose=1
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

    scio.savemat('/glade/work/fanda/output_save/history_Bay_'+str(lead_time)+'min_best_trial.mat',\
                 {'val_elbo':history.history['val_elbo'], 'val_KL_loss':np.array(history.history['val_loss'])/(num*len(train_label)),\
                 'val_binary_crossentropy':history.history['val_binary_crossentropy'],\
                 'val_auc':history.history['val_auc'], 'train_auc':history.history['auc'],\
                 'val_BSS':history.history['val_BSS'], 'train_BSS':history.history['BSS']})
    print(np.max(history.history['val_auc']))