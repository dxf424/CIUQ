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
from ciuq.models.bayesian import build_det_resnet, build_moped_bayesian_resnet
sys.path.append('/glade/work/fanda/optimization/echo_opt')
sys.path.append('/glade/work/fanda/util/goes16ci/goes16ci')
#from models_test import train_conv_net_cpu, train_conv_net_gpu, MinMaxScaler2D
import optuna
gpus = tf.config.get_visible_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
seed_everything(4835)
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

    # Load det best model
    det_config_file = open('/glade/work/fanda/optimization/echo_opt/'+str(lead_time)+'min/best.yml',"r")
    det_config = yaml.load(det_config_file, Loader=yaml.Loader)
    leaky_alpha = det_config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = det_config['conv_net_parameters']['dropout_alpha']
    det_resnet = build_det_resnet(
        min_filters=det_config['conv_net_parameters']['min_filters'],
        leaky_alpha=leaky_alpha,
        dropout_rate=dropout_alpha,
    )
    det_resnet.load_weights('/glade/work/fanda/model_save/model_det_'+str(lead_time)+'min.h5')

    # Define posterior
    config_file = open('/glade/work/fanda/optimization/echo_opt/Bayesian_MOPED_'+str(lead_time)+'min/best.yml',"r")
    config = yaml.load(config_file, Loader=yaml.Loader)

    leaky_alpha = config['conv_net_parameters']['leaky_alpha']
    dropout_alpha = 0
    delta = 0.1

    def get_rho(sigma, delta):
        """
        sigma is represented by softplus function  'sigma = log(1 + exp(rho))' to make sure it 
        remains always positive and non-transformed 'rho' gets updated during backprop.
        """
        rho = tf.math.log(tf.math.expm1(delta * tf.math.abs(sigma)) + 1e-20)
        return rho

    test_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/test_lead'+str(lead_time)+'.mat')
    test_data_scaled=test_data["test_data_scaled"]
    test_label=test_data["test_label"].squeeze()
    print(np.shape(test_data_scaled))
    print(np.shape(test_label))
    num=config['conv_net_parameters']['num']
    model = build_moped_bayesian_resnet(
        det_resnet=det_resnet,
        batch_size=config['conv_net_parameters']['batch_size'],
        min_filters=config['conv_net_parameters']['min_filters'],
        leaky_alpha=leaky_alpha,
        dropout_rate=dropout_alpha,
        delta=delta,
    )
    fn = "/glade/work/fanda/model_save/model_Bay_MOPED_"+str(lead_time)+"min_best.h5"
    model.load_weights(fn)

    Bayesian_resnet_preds_ELBO_all = np.zeros((len(test_label),100))
    test_ds = tf.data.Dataset.from_tensor_slices(test_data_scaled).batch(64)
    
    for seed in np.arange(100):
        #tf.keras.backend.clear_session()
        Bayesian_resnet_preds_ELBO_all[:,seed] = model.predict(test_ds)[:,0]
    Bayesian_resnet_preds_ELBO_mean = np.mean(Bayesian_resnet_preds_ELBO_all, axis=1)
    
    # Now ResNet_MC_ensemble contains the predictions for all test_data_scaled
    scio.savemat('/glade/work/fanda/output_save/prediction_Bay_MOPED_resnet_'+str(lead_time)+'min_best.mat',{'Bayesian_resnet_preds_ELBO_all':Bayesian_resnet_preds_ELBO_all, 'Bayesian_resnet_preds_ELBO_mean':Bayesian_resnet_preds_ELBO_mean})

if __name__ == "__main__":
    main()
