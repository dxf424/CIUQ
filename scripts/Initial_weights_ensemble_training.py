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
def relu_bn_drop(inputs,leaky_alpha,dropout_alpha):
    relu = LeakyReLU(alpha=leaky_alpha)(inputs)#relu = ReLU()(bn)
    bn = BatchNormalization(-1)(relu)
    drop = Dropout(dropout_alpha)(bn)
    return drop

def residual_block(x, leaky_alpha, dropout_alpha, downsample, filters, kernel_size=3, broader=False):
#def residual_block(x: Tensor, downsample: bool, filters: int, kernel_size: int = 3) -> Tensor:
    y = Conv2D(kernel_size=kernel_size,
               strides= (1 if not downsample else 2),
               filters=filters,
               padding="same", data_format="channels_last")(x)
    y = relu_bn_drop(y, leaky_alpha, dropout_alpha)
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
    out = relu_bn_drop(out, leaky_alpha,dropout_alpha)
    return out

def create_res_net(num_filters, leaky_alpha, dropout_alpha):
    inputs = Input(shape=(32, 32, 7))
    x = Conv2D(kernel_size=7,
           strides=1,
           filters=num_filters,
           padding="same", data_format="channels_last")(inputs)
    t = relu_bn_drop(x, leaky_alpha, dropout_alpha)
    num_blocks_list = [2, 2, 2]
    for i in range(len(num_blocks_list)):
        num_blocks = num_blocks_list[i]
        for j in range(num_blocks):
            t = residual_block(t, leaky_alpha, dropout_alpha, downsample=(j==0 and i!=0), filters=num_filters)
        num_filters *= 2

    t = AveragePooling2D(padding="same", data_format="channels_last")(t)
    t = Flatten()(t)
    t = Dense(1024)(t)
    t = Dense(1)(t)
    outputs = Activation("sigmoid")(t)

    model = Model(inputs, outputs)

    return model

def BSS(y_true, y_pred):
    model_brier_score = tf.keras.losses.mean_squared_error(y_true, y_pred)
    climo_brier_score = tf.keras.losses.mean_squared_error(y_true, tf.ones_like(y_true) * tf.reduce_sum(y_true) / tf.cast(tf.size(y_true), tf.float32))
    model_brier_skill_score = 1 - model_brier_score / climo_brier_score
    return model_brier_skill_score
    
def parse_args():
    parser = argparse.ArgumentParser(description="Run model with a specified lead time and seed range.")

    parser.add_argument(
        "--lead_time",
        type=int,
        default=10,
        help="Lead time for prediction (default: 10)"
    )

    parser.add_argument(
        "--seed_start",
        type=int,
        default=1,
        help="Start seed (inclusive)"
    )

    parser.add_argument(
        "--seed_end",
        type=int,
        default=11,
        help="End seed (exclusive)"
    )

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    lead_time = args.lead_time
    #old for 30-min seeds
    config_file = open('/glade/work/fanda/optimization/echo_opt/'+str(lead_time)+'min_old/best.yml',"r")
    config = yaml.load(config_file, Loader=yaml.Loader)

    print("Lead time =", lead_time)
    train_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/train_lead'+str(lead_time)+'.mat')
    train_data_scaled = train_data['train_data_scaled']
    train_label = train_data['train_label'].squeeze()
    val_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/val_lead'+str(lead_time)+'.mat')
    val_data_scaled = val_data['val_data_scaled']
    val_label = val_data['val_label'].squeeze()
    print(np.shape(train_data_scaled))
    print(np.shape(val_data_scaled))
    for seed in range(args.seed_start, args.seed_end):
        print("Running with seed:", seed)
        seed=4835
        seed_everything(seed)
        fn = '/glade/work/fanda/model_save/model_det_'+str(lead_time)+'min_seed'+str(seed)+'_best_rerun.h5'
        optimizer = keras.optimizers.Adam(learning_rate=config['conv_net_parameters']['learning_rate'])
        leaky_alpha = config['conv_net_parameters']['leaky_alpha']
        dropout_alpha = config['conv_net_parameters']['dropout_alpha']
        num_filters = config['conv_net_parameters']['min_filters']
        model = create_res_net(num_filters, leaky_alpha,dropout_alpha)
        model.compile(
            optimizer=optimizer,
            loss=config['conv_net_parameters']['loss'],
            metrics=['binary_crossentropy','AUC',BSS]
        )
        monitor = 'val_loss'
        '''
        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            fn, save_weights_only=True, save_best_only=True, mode="min",
            monitor='val_loss'
        )
        '''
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
        print('val_auc:')
        print(np.max(history.history["val_auc"]))
        scio.savemat(
            f"/glade/work/fanda/output_save/history_det_resnet_{lead_time}min_best_trial.mat",
            {
                "val_binary_crossentropy": history.history["val_binary_crossentropy"],
                "val_auc": history.history["val_auc"],
                "train_auc": history.history["auc"],
                "val_BSS": history.history["val_BSS"],
                "train_BSS": history.history["BSS"],
            },
        )