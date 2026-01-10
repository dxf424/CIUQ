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

#seed_everything(4835)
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
    config_file = open('/glade/work/fanda/optimization/echo_opt/Bayesian_'+str(lead_time)+'min/best.yml',"r")
    config = yaml.load(config_file, Loader=yaml.Loader)
    kernel_posterior_scale_mean = config['conv_net_parameters'][
        'kernel_posterior_scale_mean'
    ]
    kernel_posterior_scale_stddev = 0.1
    kernel_posterior_scale_constraint = 0.2

    leaky_alpha = config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = 0

    test_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/test_lead'+str(lead_time)+'.mat')
    test_data_scaled=test_data["test_data_scaled"]
    test_label=test_data["test_label"].squeeze()
    print(np.shape(test_data_scaled))
    print(np.shape(test_label))
    num=config['conv_net_parameters']['num']
    model = build_bayesian_resnet(
        batch_size=config['conv_net_parameters']['batch_size'],
        min_filters=config['conv_net_parameters']['min_filters'],
        leaky_alpha=leaky_alpha,
        dropout_rate=dropout_alpha,
        kernel_posterior_scale_mean=kernel_posterior_scale_mean,
        kernel_posterior_scale_stddev=kernel_posterior_scale_stddev,
        kernel_posterior_scale_constraint=kernel_posterior_scale_constraint,
    )
    optimizer = keras.optimizers.Adam(learning_rate=config['conv_net_parameters']['learning_rate'])
    train_size = config['conv_net_parameters'].get("train_size", len(test_label))
    elbo_loss = build_elbo_loss(model, train_size, num)
    model.compile(
        optimizer=optimizer,
        loss=elbo_loss,
        metrics=[elbo_loss,'binary_crossentropy','AUC',BSS]
    )

    fn = "/glade/work/fanda/model_save/model_Bay_"+str(lead_time)+"min_best.h5"
    model.load_weights(fn)

    Bayesian_resnet_preds_ELBO_all = np.zeros((len(test_label),100))
    test_ds = tf.data.Dataset.from_tensor_slices(test_data_scaled).batch(64)
    
    for seed in np.arange(100):
        Bayesian_resnet_preds_ELBO_all[:,seed] = model.predict(test_ds)[:,0]
    Bayesian_resnet_preds_ELBO_mean = np.mean(Bayesian_resnet_preds_ELBO_all, axis=1)
    
    # Now ResNet_MC_ensemble contains the predictions for all test_data_scaled
    scio.savemat('/glade/work/fanda/output_save/prediction_Bay_resnet_'+str(lead_time)+'min_best.mat',{'Bayesian_resnet_preds_ELBO_all':Bayesian_resnet_preds_ELBO_all, 'Bayesian_resnet_preds_ELBO_mean':Bayesian_resnet_preds_ELBO_mean})

if __name__ == "__main__":
    main()
