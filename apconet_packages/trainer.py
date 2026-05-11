# import system functions
import os  # for file handling
import gc  # keeps track of objects in memory
import time  # for passed time during epochs
import glob  # for file handling
from copy import deepcopy  # creates copy that functions separate
import math  # for mathematical functions
import logging  # for logging in console and to file

# import data handling functions
import numpy as np
import pandas as pd
import csv

# import modeling functions
import torch  # pytorch
import torch.nn as nn  # neural network module
import torch.optim as optim  # optimization algorithms

# import utility functions
from apconet_packages import ranger_optimizer as ranger  # ranger optimization method (RAdam + Lookahead)
from apconet_packages.model_loss_functions import (mape_loss, smape_loss, mse_loss, rmse_loss)  # loss functions


use_amp = True


class EarlyStopping:
    """
    Early stops the training if validation loss doesn't improve after a given patience. Also saves the best model.
    """

    def __init__(self, npt_logger, results_dir, patience=7, verbose=False):
        """
        Initialization of the EarlyStopping object
        :param npt_logger:NeptuneLogger
        :param results_dir:str
        :param patience:int                 How long to wait after last time validation loss improved.
        :param verbose:bool                 If True, prints a message for each validation loss improvement.
        """

        self.logger = logging.getLogger('EarlyStopping')  # For logging and printing

        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.best_model = None
        self.best_model_filepath = None
        self.valid_loss_min = np.Inf
        self.npt_logger = npt_logger
        self.results_dir = results_dir

    def __call__(self, valid_loss, model):
        """
        Checks if validation loss has decreased, and if it has, saves the model. If not, increases a counter.
        If the counter reaches the patience, early stops the training process.
        """
        if valid_loss < self.valid_loss_min:
            self.save_checkpoint(valid_loss, model)
            self.counter = 0
        else:
            self.counter += 1
            self.logger.info(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

    def force_init_counter(self):
        self.counter = 0
        self.early_stop = False

    def save_checkpoint(self, valid_loss, model):
        """
        Saves model when validation loss decreases
        :param valid_loss:float         Current validation loss
        :param model:torch.nn.Module    Model to save
        """
        if self.verbose:
            self.logger.info(
                f"Validation loss decreased ({self.valid_loss_min:.6f} --> {valid_loss:.6f}).  Saving model ...")

        # Remove previous best model
        for del_models in glob.glob(os.path.join(self.results_dir, 'model_min_val_loss-*')):
            os.remove(del_models)

        # Save new best model with the lowest validation loss
        filepath = os.path.join(self.results_dir, f'model_min_val_loss-{np.around(valid_loss, 4)}.pth')
        torch.save(model, filepath)  # torch.save(model.state_dict(), filepath)
        if self.npt_logger is not None:
            self.npt_logger.save_checkpoint()

        # Update self
        self.best_model = model
        self.best_model_filepath = filepath
        self.valid_loss_min = valid_loss


def validate(model_, valid_data_generator, criteria='mape', on_gpu=True, test_mode=False):
    """ Functions to validate the model"""
    logger = logging.getLogger('validate')

    # check criteria
    if criteria == 'mae':
        criterion = nn.SmoothL1Loss().cuda()
    elif criteria == 'mape':
        criterion = mape_loss
    elif criteria == 'smape':
        criterion = smape_loss
    elif criteria == 'mse':
        criterion = mse_loss
    elif criteria == 'rmse':
        criterion = rmse_loss

    else:
        raise ValueError('Validation criteria error: not supported criteria, current version only support mape or mae')

    valid_pred = []
    valid_true = []
    c_valid = []

    # Use the full validation dataset each time we validate, or use a pseudo validation by
    # randomly selecting an x-amount of batches from the validation dataset.
    full_dataset = True
    if full_dataset:
        if on_gpu:
            for _batch_x, _batch_y, _batch_c in valid_data_generator:
                # Move the tensors to GPU
                _batch_x = [x.cuda() for x in _batch_x]
                _batch_y = _batch_y.cuda()

                if test_mode:
                    logger.info('Shape of test batch')
                    logger.info(_batch_x[0].size())
                    logger.info(_batch_x[1].size())

                with torch.cuda.amp.autocast(enabled=use_amp):
                    model_.eval().cuda()
                    val_output = model_(_batch_x)
                    val_output = val_output.cpu().data.numpy().astype(float)

                # reason for deepcopy:
                # To prevent "RuntimeError: received 0 items of ancdata" from dataloader
                # It caused by dangling reference on shared object of pytorch dataloader
                valid_pred.extend(deepcopy(val_output))
                valid_true.extend(deepcopy(_batch_y))
                c_valid.extend(deepcopy(_batch_c))

        else:
            for _batch_x, _batch_y, _batch_c in valid_data_generator:

                if test_mode:
                    logger.info('Shape of test batch')
                    logger.info(_batch_x.size())
                model_.eval().cpu()
                val_output = model_(_batch_x)
                val_output = val_output.cpu().data.numpy().astype(float)

                valid_pred.extend(val_output)
                valid_true.extend(_batch_y)
                c_valid.extend(_batch_c)

        valid_pred_var = torch.from_numpy(np.array(valid_pred)).float()  # original + device="cuda"

        # valid_pred_var = torch.tensor(valid_pred, device='cuda').float() #extremely slow
        valid_true_tensor = torch.tensor(valid_true).float()
        valid_true_var = torch.unsqueeze(valid_true_tensor, 1)

        val_loss, _, _ = criterion(valid_pred_var, valid_true_var)

    else:
        random_val_batch_index = np.random.randint(len(valid_data_generator))
        _batch_x, _batch_y, _batch_c = valid_data_generator[random_val_batch_index]

        _batch_x = [x.cuda() for x in _batch_x]
        _batch_y = _batch_y.cuda()

        with torch.cuda.amp.autocast(enabled=use_amp):
            model_.eval().cuda()
            val_output = model_(_batch_x)
            val_output = val_output.cpu().data.numpy().astype(float)

        valid_pred_var = torch.from_numpy(np.array(valid_pred)).float()  # original + device="cuda"

        # valid_pred_var = torch.tensor(valid_pred, device='cuda').float() #extremely slow
        valid_true_tensor = torch.tensor(valid_true).float()
        valid_true_var = torch.unsqueeze(valid_true_tensor, 1)

        val_loss, _, _ = criterion(val_output, _batch_y)

    return val_loss.cpu(), valid_pred_var.cpu(), valid_true_var.cpu(), c_valid


def cosine_annealing_warmup_lr(optimizer, t_0, num_warmup_steps=200, min_lambda=0, last_epoch=-1):
    """
    Create a schedule with a learning rate that decreases following the values of the cosine function between the
    initial lr set in the optimizer to eta_min, with several hard restarts, after a warmup period during which it 
    increases linearly between 0 and the initial lr set in the optimizer.
    :param optimizer:torch.optim.Optimizer      The optimizer for which to schedule the learning rate.
    :param t_0:int                              Number of iterations (after warmup) for the first restart.
    :param num_warmup_steps:int                 The number of steps for the warmup phase.
    :param min_lambda:int                       Minimum lambda to multiply with the initial_lr. Default: 0.
    :param last_epoch:int                       The index of last epoch. Default: -1. When -1, sets lr as
                                                initial_lr*lambda*1 where lambda is the cosine annealing function.
    :return:
           torch.optim.lr_scheduler.LambdaLR    A PyTorch learning rate scheduler with the appropriate schedule.
    """

    def cosine_annealing_warmup_lambda(current_step):
        """
        Lambda multiplier for the cosine annealing scheduler with warmup, where lambda is between 1 and min_lambda.
        :param current_step:
        :return:
        """
        # Warmup with linear increase of lambda (only happens at the start of training)
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine annealing function (with hard restarts)
        else:
            t_cur = (current_step - num_warmup_steps) % t_0  # Number of steps since last restart
            max_lambda = 1.0
            if t_cur == 0:  # When (current_step - num_warmup_steps) == T_0, set lambda to min_lambda
                return max_lambda
            return min_lambda + 0.5 * (max_lambda - min_lambda) * (1.0 + math.cos(t_cur/t_0 * math.pi))

    return torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=cosine_annealing_warmup_lambda,
                                             last_epoch=last_epoch)


def train_with_lr_scheduler(model, train_data_generator, valid_data_generator, results_dir, batch_size, epochs, lr,
                            lr_scheduler_type, lr_scheduler_val_criterion,
                            lr_scheduler_caw_settings, patience, criteria, optimizer_type, weight_decay_rate,
                            sgd_momentum, ranger_momentum, ranger_n_threshold, valid_interval, npt_logger, npt_run):
    """
    Function for training the model with a learning rate scheduler
    :param model:torch.nn.Module                Initialized model
    :param train_data_generator:DataLoader      Generator for the training dataset returning batches of data
    :param valid_data_generator:DataLoader      Generator for the validation dataset returning batches of data
    :param results_dir:str                      Directory to store results for current training run: model, logs, etc.
    :param batch_size:int                       Batch size
    :param epochs:int                           Amount of epochs to train
    :param lr:float                             Learning rate
    :param lr_scheduler_type:str                Learning rate scheduler type (StepLR, CosineAnnealing, etc.)
    :param lr_scheduler_val_criterion:int       Number of times for validation loss to not decrease before calling the 
                                                LR scheduler, set to 0 to turn off
    :param lr_scheduler_caw_settings:list       Settings of the CosineAnnealingWarmup learning rate scheduler. Structure
                                                as follows [resets_per_epoch, initial_warmup_steps_val, lr_min]
    :param patience:int                         Early stopping patience
    :param criteria:str                         Loss function
    :param optimizer_type:str                   Optimizer type
    :param weight_decay_rate:float              Weight decay rate (L2 penalty)
    :param sgd_momentum:float                   Momentum if the stochastic gradient descent (SGD) optimizer is selected
    :param ranger_momentum:float                Momentum if the ranger optimizer is selected
    :param ranger_n_threshold:int              Threshold if the ranger optimizer is selected
    :param valid_interval:int                   Interval after how many batches the validation is performed

    :param npt_logger:NeptuneLogger             Object used for logging info about the run to Neptune
    :param npt_run:NeptuneRun                   Object used for logging info about the run to Neptune
    :return:
           best_model:torch.nn.Module           Trained model with the lowest validation loss
           best_model_filepath:str              Filepath of the model with the lowest validation loss
           valid_loss_min:float                 Lowest validation loss
           train_loss_best:float                Training loss of the model with the lowest validation loss
    """
    logger = logging.getLogger('train_with_lr_scheduler')
    npt_logging = False
    if npt_run is not None:
        npt_logging = True

    # Select which training loss function (criteria) to use
    if criteria == 'mae':
        criterion = nn.SmoothL1Loss().cuda()
    elif criteria == 'mape':
        criterion = mape_loss
    elif criteria == 'smape':
        criterion = smape_loss
    elif criteria == 'mse':
        criterion = mse_loss
    elif criteria == 'rmse':
        criterion = rmse_loss
    else:
        raise ValueError('Pre-train criteria error: not supported criteria, current version only support mape or mae')

    # Select the optimizer type to use
    if optimizer_type == 'adagrad':
        optimizer = optim.Adagrad(model.parameters(), lr=lr, weight_decay=weight_decay_rate)
    elif optimizer_type == 'adadelta':
        optimizer = optim.Adadelta(model.parameters(), lr=lr, weight_decay=weight_decay_rate)
    elif optimizer_type == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay_rate, momentum=sgd_momentum)
    elif optimizer_type == 'ranger':
        optimizer = ranger.Ranger(model.parameters(), lr=lr, N_sma_threshold=ranger_n_threshold,
                                  betas=(ranger_momentum, 0.999), weight_decay=weight_decay_rate)
    else:
        if optimizer_type != 'adam':
            logger.warning(f'{optimizer_type} optimizer is not supported in pretrain: Use default Adam optimizer')
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay_rate)

    # Select the learning rate scheduler type to use
    if lr_scheduler_type == 'CosineAnnealing':
        resets_per_epoch = lr_scheduler_caw_settings[0]
        t0 = int(len(train_data_generator) / resets_per_epoch)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer, T_0=t0, eta_min=0.0001)
    elif lr_scheduler_type == 'CosineAnnealingWarmup':
        resets_per_epoch = lr_scheduler_caw_settings[0]
        t0 = int(len(train_data_generator) / resets_per_epoch)
        warmup_steps = int(lr_scheduler_caw_settings[1] * valid_interval)
        eta_min = lr_scheduler_caw_settings[2]
        min_lambda = eta_min / lr
        scheduler = cosine_annealing_warmup_lr(optimizer=optimizer, t_0=t0, num_warmup_steps=warmup_steps,
                                               min_lambda=min_lambda)
    else:
        if lr_scheduler_type != 'StepLR':
            logger.warning(f'{lr_scheduler_type} scheduler is not supported in pretrain: Use default StepLR scheduler')
        scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=1, gamma=0.5)

    # Initialize the early stopping object and counter (also records the best model and best validation loss)
    early_stopping = EarlyStopping(patience=patience, verbose=True, npt_logger=npt_logger, results_dir=results_dir)
    early_stopping.force_init_counter()

    lr_valid_counter = 0
    best_model = None
    best_model_filepath = None
    valid_loss_min = np.Inf
    train_loss_best = np.Inf
    training_log_df = pd.DataFrame(columns=['epoch', 'step', 'lr', 'train_loss'])

    logger.info('Start model training')
    logger.info('--------------------')

    # Loop over the epochs
    for epoch in range(1, epochs+1):
        start_time_epoch = time.time()
        start_time_valid_step = time.time()

        # Code for lstm model
        if model.__class__.__name__ == ('CNN_LSTM_inception' or 'CNN_NL_LSTM_inception'):
            model.lstm_part.hidden = model.lstm_part.init_hidden(batch_size=batch_size)

        # Data logging to neptune
        if npt_logging:
            npt_run["epoch"].append(epoch)

        # Loop over the batches
        for step, (batch_x, batch_y, batch_c) in enumerate(train_data_generator):
            # Move the tensors to GPU
            model.zero_grad()
            batch_x = [x.cuda() for x in batch_x]
            batch_y = batch_y.cuda()

            # Train the model, calculate the loss
            model.train()
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(batch_x)
                loss, _, _ = criterion(output, batch_y)

            # Data logging to neptune and manually to .csv files
            lr_current = optimizer.param_groups[0]['lr']
            train_loss_local = loss.item()
            # Write to training log every 10 batches
            if step % 10 == 0 and step != 0:
                with open(os.path.join(results_dir, "training_log.csv"), "a", newline='') as f:
                    writer = csv.writer(f)
                    for _, entry in training_log_df.iterrows():
                        writer.writerow(entry)
                    training_log_df = pd.DataFrame(columns=['epoch', 'step', 'lr', 'train_loss'])
            training_log_df.loc[step, ['epoch', 'step', 'lr', 'train_loss']] = [
                epoch, step, lr_current, train_loss_local]
            if npt_logging:
                npt_run["Train Loss"].append(train_loss_local)
                npt_run["Batch number"].append(step)
                npt_run["Learning Rate"].append(lr_current)

            # Backpropagation and optimization
            loss.backward()
            optimizer.step()

            # Validate the model on the validation dataset every valid_interval batches
            if step % valid_interval == 0:

                valid_loss, val_output, val_true, _ = validate(model_=model,
                                                               valid_data_generator=valid_data_generator,
                                                               criteria=criteria)

                # Logging data to neptune and manually to .csv files
                valid_loss_local = valid_loss.item()
                logger.info(f"[Epoch: {epoch}, step: {step}] / lr = {lr_current}")
                logger.info(f"\tTrain loss: {train_loss_local}, \t Validation loss: {valid_loss_local}")
                # Write to validation log each valid_interval
                with open(os.path.join(results_dir, "training_log_validation.csv"), "a", newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([epoch, step, lr_current, train_loss_local, valid_loss_local])
                if npt_logging:
                    npt_run["Validation loss"].append(valid_loss_local)
                
                elapsed_time_step = time.time() - start_time_valid_step
                logger.info("  Elapsed Time for {} step: {}s".format(valid_interval, elapsed_time_step))
                start_time_valid_step = time.time()

                # LR scheduler based on lr_scheduler_val_criterion amount of validation loss increases
                if (lr_scheduler_type == "StepLR") and (lr_scheduler_val_criterion > 0):
                    if valid_loss_local >= valid_loss_min:  # If validation loss does not decrease
                        lr_valid_counter += 1
                    if lr_valid_counter == lr_scheduler_val_criterion:
                        scheduler.step()
                        lr_valid_counter = 0

                # Checking for early stopping and saving the best model if validation loss is lower than current best
                early_stopping(valid_loss=valid_loss_local, model=model)
                if valid_loss_local < valid_loss_min:
                    train_loss_best = train_loss_local
                valid_loss_min = early_stopping.valid_loss_min
                if early_stopping.early_stop:  # Break out of the step loop
                    logger.warning(f"Early Stopping @ epoch : {epoch} / step : {step}")
                    break

            # Adjusting the learning rate using the LR scheduler after each step
            if ((lr_scheduler_type in ['CosineAnnealing', 'CosineAnnealingWarmup']) or
                    (lr_scheduler_type == "StepLR" and lr_scheduler_val_criterion == 0)):
                scheduler.step()

        best_model = early_stopping.best_model
        best_model_filepath = early_stopping.best_model_filepath
        elapsed_time_epoch = time.time() - start_time_epoch
        logger.info('End training epoch number {} from {} / at {}s'.format(epoch, epochs, elapsed_time_epoch))
        logger.info('Current best validation loss = {}'.format(valid_loss_min))
        logger.info('--------------------')
        logger.info(' ')
        if early_stopping.early_stop:
            break  # If early stopping was triggered, break out of the epoch loop

    del batch_x, batch_y, output, val_output

    return best_model, best_model_filepath, valid_loss_min, train_loss_best
