import os
import glob
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from apconet_packages.load_model import load_model  # Contains the definition of the deep learning model.
from apconet_packages.load_data import load_datasets, Datasets  # Contains the definition of the dataset class.
from other_packages.model_performance import model_performance  # Calculates model performance metrics.
from other_packages.custom_plots import scatter_plot, bland_altman_plot, four_quadrant_plot  # Creates and saves plots.


use_amp = True


def main_test(config):
    """
    Main function for testing the model. Loads the data, runs the test and saves the results to a .txt file.
    :param config:argparse.Namespace            Contains all configuration parameters
    """

    # %% ================================================== Setup ======================================================
    results_dir = os.path.join(config.base_dir, 'results', f'test_{config.stage}', config.trained_model)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    results_file = os.path.join(results_dir, 'SV_predictions.npy')

    # %% ============================================== Load the model =================================================
    model_dir = os.path.join(config.base_dir, 'results', f'networks_{config.stage}', config.trained_model)

    # Load final model
    print(f"Load model {config.trained_model}")
    model = load_model(model_dir, config.stage)

    # Set model to evaluation mode (turns out dropout and batch normalization)
    model = model.eval()

    # %% ====================== Load the data, split off test data, build dataset and generator ========================
    # Load dataset and test indices
    print("Start loading data")
    all_x, all_y, all_a, all_c = load_datasets(config.dataset_dir, config.stage)
    indices_test_file = glob.glob(os.path.join(model_dir, 'indices_test_*.npy'))[0]
    indices_test = np.load(indices_test_file)

    # Create the test dataset generator
    params_test = {'batch_size': config.batch_size, 'shuffle': False, 'num_workers': 0, 'pin_memory': True}
    if len(all_y.shape) > 1:
        # If the dataset contains multiple labels, we're working with the FloTrac-PAC data, use all the samples for
        # testing and only use the PAC label for the performance metrics.
        test_set = Datasets(all_x=all_x, all_y=all_y[:, 1], all_a=all_a, all_c=all_c)
        indices_test = ~np.isnan(all_c)
        results_dir = os.path.join(results_dir, 'flotrac_pac')
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        results_file = os.path.join(results_dir, 'SV_predictions.npy')
    else:
        test_set = Datasets(all_x=all_x, all_y=all_y, all_a=all_a, all_c=all_c, flag=indices_test)
    test_data_generator = DataLoader(test_set, **params_test)
    print(f"Data loading from {config.stage} done. Length of Data: {len(all_x)} samples")

    # %% =========================================== Start testing =====================================================
    test_len = np.count_nonzero(indices_test)
    true_pred = np.empty(shape=(test_len, 2))
    test_c = all_c[indices_test]

    with tqdm(total=int(test_len)) as pbar:  # define progress bar
        pbar.set_description('Making predictions for test data...')
        for step, (batch_x, batch_y, batch_c) in enumerate(test_data_generator):

            # if step > 75:
            #     break

            # Move x data to GPU
            batch_x = [x.cuda() for x in batch_x]

            # Make predictions and add to true_pred array
            with torch.cuda.amp.autocast(enabled=use_amp):
                prediction_batch = model(batch_x)
                prediction_batch = prediction_batch.cpu().data.numpy().astype(float)
            true_pred[step * config.batch_size: (step + 1) * config.batch_size, :] = \
                np.concatenate([batch_y.detach().numpy(), prediction_batch], axis=1)

            pbar.update(len(batch_y))

    # true_pred = true_pred[:step * config.batch_size, :]
    # test_c = test_c[:step * config.batch_size]

    # Write predictions to .npy file
    np.save(results_file, true_pred)

    # %% ==================================== Calculate test performance and plots =====================================
    # Calculate and print model performance metrics
    model_performance(results_dir)

    # Create and save scatter, bland-altman and four-quadrant plots
    scatter_plot(results_dir, test_c, density=True)
    # scatter_plot(results_dir, test_c, density=False)
    bland_altman_plot(results_dir, test_c, density=True)
    # bland_altman_plot(results_dir, test_c, density=False)
    four_quadrant_plot(results_dir, test_c)

    return results_file
