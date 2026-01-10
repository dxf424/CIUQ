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
from ciuq.evaluation.metrics import BSS
from ciuq.models.bayesian import build_bayesian_resnet, build_elbo_loss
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

def main():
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


    kernel_posterior_scale_mean = config['conv_net_parameters'][
        'kernel_posterior_scale_mean'
    ]
    kernel_posterior_scale_stddev = 0.1
    kernel_posterior_scale_constraint = 0.2

    leaky_alpha = config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = 0


    train_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/train_lead'+str(lead_time)+'.mat')
    train_data_scaled = train_data['train_data_scaled']
    train_label = train_data['train_label'].squeeze()
    val_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/val_lead'+str(lead_time)+'.mat')
    val_data_scaled = val_data['val_data_scaled']
    val_label = val_data['val_label'].squeeze()
    print(np.shape(train_data_scaled))
    print(np.shape(val_data_scaled))
    num=config['conv_net_parameters']['num']
    model = build_bayesian_resnet(
        batch_size=config['conv_net_parameters']['batch_size'],
        min_filters=det_config['conv_net_parameters']['min_filters'],
        leaky_alpha=leaky_alpha,
        dropout_rate=dropout_alpha,
        kernel_posterior_scale_mean=kernel_posterior_scale_mean,
        kernel_posterior_scale_stddev=kernel_posterior_scale_stddev,
        kernel_posterior_scale_constraint=kernel_posterior_scale_constraint,
    )
    optimizer = keras.optimizers.Adam(learning_rate=config['conv_net_parameters']['learning_rate'])
    elbo_loss = build_elbo_loss(model, len(train_label), num)
    model.compile(
        optimizer=optimizer,
        loss=elbo_loss,
        metrics=[elbo_loss,'binary_crossentropy','AUC',BSS]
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

if __name__ == "__main__":
    main()
