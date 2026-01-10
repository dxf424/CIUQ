def main():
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
    from ciuq.evaluation.metrics import BSS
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
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Conv2D, ReLU, LeakyReLU, BatchNormalization, MaxPooling2D,\
                                        Add, AveragePooling2D, Flatten, Dense, Dropout, Activation, GaussianDropout, concatenate
    #seed_everything(4835)
    trial_nums = [212, 140, 175, 197, 115, 180]
    for lead_time in np.arange(10, 70, 10):
        trial_num = trial_nums[int((lead_time-10)/10)]
        config_file = open('/glade/work/fanda/optimization/echo_opt/'+str(lead_time)+'min/best.yml',"r")
        config = yaml.load(config_file, Loader=yaml.Loader)
        test_data = scio.loadmat('/glade/work/fanda/processed_CI_data/train_data/test_lead'+str(lead_time)+'.mat')
        test_data_scaled = test_data['test_data_scaled']
        test_label = test_data['test_label'].squeeze()
        def relu_bn_drop(inputs,leaky_alpha,dropout_alpha):
            relu = LeakyReLU(alpha=leaky_alpha)(inputs)#relu = ReLU()(bn)
            bn = BatchNormalization(-1)(relu)
            drop = Dropout(dropout_alpha)(bn)#Dropout(dropout_alpha)(bn)
            return drop

        def residual_block(x, leaky_alpha, dropout_alpha, downsample, filters, kernel_size=3, broader=False):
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
            num_filters = num_filters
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

        leaky_alpha = config['conv_net_parameters']['leaky_alpha']
        dropout_alpha = config['conv_net_parameters']['dropout_alpha']
        min_filers = config['conv_net_parameters']['min_filters']
        #optimizer = keras.optimizers.Adam(learning_rate=config['conv_net_parameters']['learning_rate'])
        model = create_res_net(min_filers,leaky_alpha,dropout_alpha)
        model.load_weights('/glade/work/fanda/model_save/model_det_'+str(lead_time)+'min.h5')
        print('lead time:', lead_time)

        chunk_size = 64
        def resnet_predict(data_batch):
            # Replace this with your actual resnet model
            # Assuming it's a Keras model
            predictions = model(data_batch, training=True)
            return predictions.numpy()

        def one_MC_prediction(test_data_scaled):
            # Iterate in chunks
            i=0
            for j in range(0, len(test_data_scaled), chunk_size):
                data_chunk = test_data_scaled[j:j + chunk_size]

                # Get predictions for the current chunk
                predictions_chunk = resnet_predict(data_chunk)

                # Update the ensemble predictions
                if j + chunk_size <= len(test_data_scaled):
                    ResNet_MC[j:j + chunk_size] = predictions_chunk[:, 0]
                else:
                    # Adjust for the size of the last chunk
                    last_chunk_size = len(test_data_scaled) - j
                    ResNet_MC[j:j + last_chunk_size] = predictions_chunk[:last_chunk_size, 0]
            return ResNet_MC

        # Initialize MC Ensemble variables
        MC_Ensemble_prediction = np.zeros((len(test_label),100))
        ResNet_MC = np.zeros(len(test_label))

        # generate predictions with dropout on
        for seed in np.arange(100):
            print(seed)
            MC_Ensemble_prediction[:,seed] = one_MC_prediction(test_data_scaled)
        res_prediction_MC_mean = np.mean(MC_Ensemble_prediction,axis=1)

        # Now ResNet_MC_ensemble contains the predictions for all test_data_scaled
        scio.savemat('/glade/work/fanda/output_save/prediction_resnet_MC_'+str(lead_time)+'min_best.mat',{'MC_Ensemble_prediction':MC_Ensemble_prediction, 'res_prediction_MC_mean':res_prediction_MC_mean})


if __name__ == "__main__":
    main()
