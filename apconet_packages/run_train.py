import os
import gc
import time
import logging

import numpy as np
import dill  # Remove Pickle Errors with dill a better pickler.

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.backends.cudnn as cudnn
import torch.backends.cuda as backend_cuda
from torch.utils.data import DataLoader

from apconet_packages.load_data import Datasets, load_datasets, split_datasets
from apconet_packages.load_model import load_model
from apconet_packages.model_functions_inference import Inception1DNet_NL_compact_dilated, weights_init_linear
from apconet_packages.trainer import train_with_lr_scheduler

import neptune
from neptune_pytorch import NeptuneLogger


dill.settings['recurse'] = True
# Overwrite the mp torch library (wrapper for multiprocessing) with dill.
dill.Pickler.dumps, dill.Pickler.loads = dill.dumps, dill.loads
mp.reductions.ForkingPickler = dill.Pickler
mp.reductions.dump = dill.dump

# The flag below controls whether to allow TF32 on matmul. This flag defaults to False
# in PyTorch 1.12 and later.
backend_cuda.matmul.allow_tf32 = True
# The flag below controls whether to allow TF32 on cuDNN. This flag defaults to True.
cudnn.allow_tf32 = True

torch.set_float32_matmul_precision('medium')


def main_train(config):
    """
    Main function for training the model. Loads the data by calling load_datasets. Then splits the data into train,
    validation and test sets and creates generators for the train and validation datasets. Finally, creates network
    structure and calls run_train to start the training process.
    :param config:ArgumentParser   The configurations of the training process (see apconet.py for all configs)
    :return:
           results_dir:str         The directory where the model and other results are saved
    """

    # %% ============================================= Define environment ==============================================

    # Set up the directory where the results will be saved
    if config.sync_to_neptune:
        npt_run = neptune.init_run(project=config.neptune_project, api_token=config.neptune_api_token)
        run_id = npt_run["sys/id"].fetch()
        results_dir = os.path.join(config.base_dir, 'results', f'networks_{config.stage}', str(run_id))
    else:
        npt_run = None
        current_datetime = time.strftime("%y-%m-%d-%H%M")
        results_dir = os.path.join(config.base_dir, 'results', f'networks_{config.stage}', current_datetime)

    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # Set up logging of all prints in console to console.log file
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s  %(levelname)-8s  %(name)-32s \t| %(message)s',
                        datefmt='%H:%M:%S',
                        filename=os.path.join(results_dir, 'console.log'),
                        filemode='w+')
    # Define a Handler which writes INFO messages or higher to the console (sys.stderr)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    # Set a format which is simpler for console use and tell the handler to use this format
    console.setFormatter(logging.Formatter('\033[0;37m%(asctime)s  %(levelname)-8s  %(name)-32s '
                                           '\t\033[0;2m| %(message)s\033[0m',
                                           datefmt='%H:%M:%S'))
    # Add the handler to the root logger
    logging.getLogger().addHandler(console)
    logger = logging.getLogger('main_train')

    # %% ========================================== Define the model structure =========================================

    # Load the model
    if config.stage == 'pretrain':
        # Initialize a model
        model = Inception1DNet_NL_compact_dilated(nlayer=15, nfilter=32)
        # If GPU available, load model on GPU, else load on CPU
        if torch.cuda.is_available():
            model = model.cuda()
    elif config.stage == 'finetune':
        # Load a pretrained model
        model_dir = os.path.join(config.base_dir, 'results', 'networks_pretrain', config.trained_model)
        model = load_model(model_dir, 'pretrain')
        # Initialize the last regressor layers with xavier initialization
        for layer in model.regressor:
            weights_init_linear(layer)
    else:
        raise AttributeError('Incorrect mode entered.')
    # Save the model initialization to the results directory
    torch.save(model, os.path.join(results_dir, f'model_init.pth'))

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
    else:
        num_gpus = 0

    # If using multiple GPUs, use DistributedDataParallel
    if config.use_multiprocessing and num_gpus > 1:
        workers = num_gpus
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = "29500"
        dist.init_process_group(backend='gloo', world_size=num_gpus, rank=0)
        model = nn.parallel.DistributedDataParallel(model)
    else:
        workers = 0

    # %% ================== Load the data and split into train, validation, test (without KFold!) ======================

    start_time_data_build = time.time()
    logger.info(f"Start loading data from dataset version: {config.dataset_dir}")
    all_x, all_y, all_a, all_c = load_datasets(config.dataset_dir, config.stage)
    logger.info(f"Data loading done. Length of Data: {len(all_x)} samples")

    indices_train, indices_val, indices_test = split_datasets(data_c=all_c, dataset_dir=config.dataset_dir,
                                                              results_dir=results_dir,
                                                              sampling_rate_val=config.split_size_val,
                                                              sampling_rate_test=config.split_size_test)

    # %% ======================================= Build datasets and generators =========================================
    # batch_size: How many samples per batch to load (default: 1).
    # shuffle: Set to True to have the data reshuffled at every epoch (default: False).
    # num_workers: How many subprocesses to use for data loading. 0 means that the data will be loaded in the main
    # process. (default: 0)
    params_train = {
        # run on multiple gpus
        'batch_size': config.batch_size,
        'shuffle': config.train_shuffle,
        'num_workers': workers,
        'pin_memory': True}
    params_val = {
        # run on multiple gpus
        'batch_size': config.batch_size,
        'shuffle': config.val_shuffle,
        'num_workers': workers,
        'pin_memory': True}

    logger.info(f"Available GPUs: {torch.cuda.device_count()}, Number of workers set to: {workers}")

    logger.info("\tStart building train dataset generator")
    train_set = Datasets(all_x=all_x, all_y=all_y, all_a=all_a, all_c=all_c, flag=indices_train)
    train_data_generator = DataLoader(train_set, **params_train)

    logger.info("\tStart building validation dataset generator")
    valid_set = Datasets(all_x=all_x, all_y=all_y, all_a=all_a, all_c=all_c, flag=indices_val)
    valid_data_generator = DataLoader(valid_set, **params_val)

    logger.info(f"Data loading and generator building finished, "
                f"elapsed time: {time.strftime('%M:%S', time.localtime(time.time() - start_time_data_build))}")

    # %% =========================================== Start training ====================================================

    # Logging to Neptune
    if config.sync_to_neptune:
        npt_logger = NeptuneLogger(run=npt_run, model=model, log_model_diagram=False, log_gradients=False,
                                   log_parameters=False, log_freq=30)
    else:
        npt_logger = None

    # K-fold cross validation can be implemented here
    current_k_fold_step = 0
    start_time_kf = time.time()

    logger.info(f"Start training with learning rate scheduler: {config.lr_scheduler_type}")
    best_model, _, valid_loss_min, _ = train_with_lr_scheduler(
        model=model,
        train_data_generator=train_data_generator,
        valid_data_generator=valid_data_generator,
        results_dir=results_dir,
        batch_size=config.batch_size,
        epochs=config.epoch,
        lr=config.lr,
        lr_scheduler_type=config.lr_scheduler_type,
        lr_scheduler_val_criterion=config.lr_scheduler_val_criterion,
        lr_scheduler_caw_settings=config.lr_scheduler_caw_settings,
        patience=config.early_stopping_patience,
        criteria=config.criteria,
        optimizer_type=config.optimizer_type,
        weight_decay_rate=config.weight_decay,
        sgd_momentum=config.sgd_momentum,
        ranger_momentum=config.ranger_momentum,
        ranger_n_threshold=config.ranger_threshold,
        valid_interval=config.validation_interval,
        npt_logger=npt_logger,
        npt_run=npt_run)

    logger.info('-------------------Train step done-------------------\n')
    logger.info(f"End KFold number {current_k_fold_step}, "
                f"elapsed time: {time.strftime('%H:%M:%S', time.localtime(time.time() - start_time_kf))}")
    logger.info(f"Best validation loss: {valid_loss_min}.\n")
    logger.info('===================================================================================\n')
    # K-fold cross validation can be implemented here

    logger.info('Training is finished.')
    logger.info(f"Model mean loss = {np.mean(np.array(valid_loss_min))}")
    torch.save(best_model, os.path.join(results_dir, f'model_{config.stage.lower()}.pth'))
    logger.info(f"Execution finished and saved at: {results_dir}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    if config.sync_to_neptune:
        npt_run.stop()
    return results_dir
