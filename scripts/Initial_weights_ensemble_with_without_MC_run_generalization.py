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
import pickle
from echo.src.base_objective import BaseObjective
from echo.src.pruners import KerasPruningCallback
sys.path.append('/glade/work/fanda/optimization/echo_opt')
sys.path.append('/glade/work/fanda/util/goes16ci/goes16ci')
sys.path.append('/glade/work/fanda/util/ams-ml-python-course')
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
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    lead_time = args.lead_time
    config_file = open('/glade/work/fanda/optimization/echo_opt/'+str(lead_time)+'min/best.yml',"r")
    config = yaml.load(config_file, Loader=yaml.Loader)
    test_index = 3
    res = 4
    with open('/glade/work/fanda/scaler_lead_time/'+str(lead_time)+'min/std_scaler.bin', 'rb') as f:
        test_scaler = pickle.load(f)
    test_data = scio.loadmat('/glade/work/fanda/output_save/generalization_data_'+str(test_index)+'_'+str(res)+'res.mat')
    test_data_original=test_data["input"]
    test_data_scaled = test_scaler.transform(test_data_original.reshape((test_data_original.shape[0]*test_data_original.shape[1],32,32,7))).reshape((test_data_original.shape[0], test_data_original.shape[1], 32, 32, 7))
    test_label=test_data["labels"]

    leaky_alpha   = config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = config['conv_net_parameters']['dropout_alpha']
    num_filters   = config['conv_net_parameters']['min_filters']
    optimizer = keras.optimizers.Adam(learning_rate=config['conv_net_parameters']['learning_rate'])

    model = create_res_net(num_filters, leaky_alpha, dropout_alpha)
    model.compile(
        optimizer=optimizer,
        loss=config['conv_net_parameters']['loss'],
        metrics=['binary_crossentropy', 'AUC', BSS]
    )

    n_members  = 100
    n_samples  = len(test_label)

    Initial_weights_ensemble_prediction    = np.zeros((test_label.shape[0],test_label.shape[1],100))
    Initial_weights_ensemble_MC_prediction = np.zeros((test_label.shape[0],test_label.shape[1],100))
    T, N, H, W, C = test_data_scaled.shape

    # Flatten along (T, N) for batched prediction
    test_flat = test_data_scaled.reshape(T * N, H, W, C)

    for seed in range(1, n_members + 1):
        print(seed)
        fn = f'/glade/work/fanda/model_save/model_det_{lead_time}min_seed{seed}.h5'
        model.load_weights(fn)

        # deterministic ensemble (dropout OFF)
        det_pred = model.predict(test_flat, verbose=0)[:, 0]  # shape (T*N,)
        det_pred = det_pred.reshape(T, N)
        Initial_weights_ensemble_prediction[:, :, seed-1] = det_pred

        # MC dropout (dropout ON via training=True)
        mc_pred = model(test_flat, training=True)[:, 0].numpy()  # shape (T*N,)
        mc_pred = mc_pred.reshape(T, N)
        Initial_weights_ensemble_MC_prediction[:, :, seed-1] = mc_pred

    print(Initial_weights_ensemble_prediction.shape)

    # save
    scio.savemat(
        f'/glade/work/fanda/output_save/prediction_resnet_initial_weights_ensemble_{lead_time}min_generalization_'+str(test_index)+'_'+str(res)+'res.mat',
        {'Deep_ensemble_prediction': Initial_weights_ensemble_prediction}
    )
    scio.savemat(
        f'/glade/work/fanda/output_save/prediction_resnet_initial_weights_ensemble_MC_{lead_time}min_generalization_'+str(test_index)+'_'+str(res)+'res.mat',
        {'Ensemble_MC_prediction': Initial_weights_ensemble_MC_prediction}
    )

    
    
