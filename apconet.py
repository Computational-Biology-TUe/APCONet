import os
from dotenv import load_dotenv
import argparse
import torch

from apconet_packages import run_test, run_train

if __name__ == '__main__':

    # Take environment variables from .env file
    filepath_env = 'vars.env'
    load_dotenv(filepath_env)
    data_version = '240302'  # 231028
    torch.manual_seed(123)

    # Parse arguments, these are the settings for the training or testing of the model with their description

    # General arguments:
    arg_parser = argparse.ArgumentParser(description='Settings for training or testing the APCONet model.')

    arg_parser.add_argument('-m', '--mode', dest='mode', type=str, default='test',
                            help='train, or test (inference) mode')

    arg_parser.add_argument('--stage', type=str, default='finetune',
                            help='Pretrain or finetune stage')

    arg_parser.add_argument('--base_dir', type=str, default='.',
                            help='Base directory of the project.')

    arg_parser.add_argument('--dataset_dir', type=str,
                            default=f"{os.environ['DATA_FOLDER_PATH']}{arg_parser.parse_args([]).stage}_{data_version}/",  # /PAC_patients
                            help='Directory where dataset .npy binaries exists')

    arg_parser.add_argument('--trained_model', type=str, default='AF-15',  # 'OGO1-4',
                            help='Model version to finetune or test (only used in mode train or test)')

    arg_parser.add_argument('--split_size_val', type=float, default=0.2,
                            help='Validation dataset split size percentage (split by case_id in chart table)')

    arg_parser.add_argument('--split_size_test', type=float, default=0.1,
                            help='Test dataset split size percentage (split by case_id in chart table)')

    # Arguments used only during (pre)training:

    arg_parser.add_argument('--batch_size', type=int, default=256,
                            # lower batch size if "RuntimeError: CUDA Out of memory"
                            help='Batch size for training')

    arg_parser.add_argument('--epoch', type=int, default=500,
                            help='Amount of epochs after which training is stopped')

    arg_parser.add_argument('--lr', type=float, default=0.01,
                            help='Learning rate for training')

    arg_parser.add_argument('--lr_scheduler_type', type=str, default="StepLR",
                            help='Learning rate schedule during training. '
                                 'Implemented options: StepLR, CosineAnnealing, CosineAnnealingWarmup')

    arg_parser.add_argument('--lr_scheduler_step_size', type=str, default=1,
                            help='Number of times to call the scheduler.step() before decreasing the learning rate')

    arg_parser.add_argument('--lr_scheduler_val_criterion', type=int, default=50,
                            help='How long to wait after last time validation loss improved before calling the LR '
                                 'scheduler, set to 0 to turn off')

    arg_parser.add_argument('--lr_scheduler_caw_settings', type=list, default=[10, 1, 0.00001],
                            help='Settings of the CosineAnnealingWarmup learning rate scheduler. Structured as follows:'
                                 '[resets_per_epoch, initial_warmup_steps_val, lr_min]')

    arg_parser.add_argument('--early_stopping_patience', type=int, default=200,
                            help='How long to wait after last time validation loss improved before early stopping '
                                 'the training process')

    arg_parser.add_argument('--criteria', type=str, default='rmse',  # ! default was mape
                            help='Loss function')

    arg_parser.add_argument('--optimizer_type', type=str, default='ranger',
                            help='=Optimizer type for training')

    arg_parser.add_argument('--weight_decay', type=float, default=0.5,
                            help='weight decay (L2 penalty) for training')

    arg_parser.add_argument('--sgd_momentum', type=float, default=0.9,
                            help='Momentum for training if the stochastic gradient descent (SGD) optimizer is selected')

    arg_parser.add_argument('--ranger_momentum', type=float, default=0.95,
                            help='Momentum for training if the ranger optimizer is selected')

    arg_parser.add_argument('--ranger_threshold', type=int, default=5,
                            help='Threshold for training if the ranger optimizer is selected')

    arg_parser.add_argument('--dropout', type=float, default=0.5,
                            help='Dropout rate used within the model')

    arg_parser.add_argument('--validation_interval', type=int, default=200,  # default was 10
                            help='Interval after how many batches the validation is performed during training')

    # Arguments used only during testing:

    # Added arguments:

    arg_parser.add_argument('--use_multiprocessing', type=bool, default=True,
                            help='read and use number of gpus')

    arg_parser.add_argument('--train_shuffle', type=bool, default=True,
                            help='use shuffle for training')

    arg_parser.add_argument('--val_shuffle', type=bool, default=False,
                            help='use shuffle for validation')

    arg_parser.add_argument('--sync_to_neptune', type=bool, default=True,
                            help='turn on//off neptune')

    arg_parser.add_argument('--neptune_project', type=str,
                            default=f"{os.environ['NPT_PROJECT']}{arg_parser.parse_args([]).stage}",
                            help='Neptune project path for logging your runs')

    arg_parser.add_argument('--neptune_api_token', type=str, default=os.environ['NPT_API_TOKEN'],
                            help='Neptune api token')

    args = arg_parser.parse_args([])

    if str(args.mode).lower() == 'train':
        output_dir = run_train.main_train(args)
        print('Training done, results and trained model saved at: {}'.format(output_dir))

    elif str(args.mode).lower() in ('test', 'inference'):
        output_file = run_test.main_test(args)
        print('Testing done, results saved at: {}'.format(output_file))
