import os
import re
import tqdm
import time
import glob
import logging

import pandas as pd
import numpy as np

import torch
from torch.utils.data import Dataset  # data loading


class Datasets(Dataset):
    """Characterizes a dataset for PyTorch - torch.utils.data"""

    def __init__(self, all_x, all_y, all_a, all_c, flag=None):
        """ Initialization of the Datasets object. Values true in flag will be selected from the arrays"""
        self.flag = flag

        if self.flag is None:
            self._wave = all_x
            self._aswh = all_a
            self._ylabel = all_y
            self._chart = all_c
        else:
            self._wave = all_x[self.flag]
            self._aswh = all_a[self.flag]
            self._ylabel = all_y[self.flag]
            self._chart = all_c[self.flag]

        self._wave = np.expand_dims(self._wave, axis=2)
        self.wave_pt = torch.from_numpy(np.transpose(self._wave, (0, 2, 1))).float()
        self.aswh_pt = torch.from_numpy(self._aswh).float()
        self.ylabel_pt = torch.unsqueeze(torch.from_numpy(np.array(self._ylabel)).float(), 1)
        self.chart_pt = self._chart

    def __len__(self):
        """Denotes the total number of samples"""
        return len(self.ylabel_pt)

    def __getitem__(self, index):
        """Get specific index from dataset"""
        x = [self.aswh_pt[index], self.wave_pt[index]]
        y = self.ylabel_pt[index]
        c = self.chart_pt[index]

        return x, y, c

    def get_yvals(self):
        return self.ylabel_pt

    def get_patient_demographics(self):
        demographics = np.concatenate([self.chart_pt.reshape(len(self.chart_pt), 1), self.aswh_pt], axis=1)
        return pd.DataFrame(demographics, columns=['id', 'age', 'sex', 'weight', 'height']
                            ).groupby('id').mean().reset_index()

    def get_patient_mean_sv(self):
        if len(self.ylabel_pt.shape) > 2:
            self.ylabel_pt = self.ylabel_pt.resize(len(self.ylabel_pt), 2)
            sv = np.concatenate([self.chart_pt.reshape(len(self.chart_pt), 1), self.ylabel_pt], axis=1)
            return pd.DataFrame(sv, columns=['id', 'sv_flotrac', 'sv_pac']).groupby('id').mean().reset_index()
        else:
            sv = np.concatenate([self.chart_pt.reshape(len(self.chart_pt), 1), self.ylabel_pt], axis=1)
            return pd.DataFrame(sv, columns=['id', 'sv']).groupby('id').mean().reset_index()

    def get_patient_mean_map(self):
        mean_abp = np.concatenate([self.chart_pt.reshape(len(self.chart_pt), 1), self.wave_pt.mean(axis=2)], axis=1)
        return pd.DataFrame(mean_abp, columns=['id', 'map']).groupby('id').mean().reset_index()


def load_datasets(dataset_dir, version):
    """
    Load the datasets from the .npy files. Load the waveform data from the .pt file if available.
    Divides the waveform data by 100 to bring it closer to the range of 0-1 for easier NN handling.
    :param dataset_dir:str      The directory where the .npy files are located
    :param version:str          The version of the dataset to be loaded
    :return:
           all_x:torch.Tensor   ABP wave data, 20 second 100Hz segments. Shape (batch, 2000)
           all_y:np.array       Target SV data. Shape (batch, )
           all_a:np.array       Demographic data with order of columns: age, sex, weight, height. Shape (batch, 4)
           all_c:np.array       Chart data, case ID's of each data point used to split the dataset. Shape (batch, )
    """
    logger = logging.getLogger('load_datasets')

    logger.info(f"\tLoad version: {version}")

    load_data = {}
    path_x = os.path.join(dataset_dir, f"np_x_{version}.npy")
    all_x = None
    for file in ['w', 'sv', 'a', 'c']:
        filepath = os.path.join(dataset_dir, f"np_{file}_{version}.npy")
        if file == 'w' and os.path.exists(path_x):
            logger.info(f"\tLoading data from {path_x}")
            all_x = np.load(path_x, mmap_mode='r')
            continue

        # Load from the .npy files
        logger.info(f"\tLoading data from {filepath}")
        load_data[file] = np.load(filepath, mmap_mode='r+')

        if file == 'w':
            # Data is brought closer to range of 0-1 so the network can handle it easier
            # noinspection PyProtectedMember
            try:
                logger.info("\tDividing all_w data by 100")
                load_data[file] = load_data[file] / 100
            except np.core._exceptions._ArrayMemoryError:  # If not enough memory available, loop over the array
                logger.info("\tDividing all_w data by 100 per entry")
                with tqdm.tqdm(total=len(load_data[file])) as pbar:
                    for i in range(len(load_data[file])):
                        load_data[file][i] = load_data[file][i] / 100
                        pbar.update(1)
            # The calculation of all_w / 100 takes very long, so it is done once and saved to a file X
            np.save(path_x, load_data[file], allow_pickle=True)
            all_x = np.load(path_x, mmap_mode='r')

    return all_x, load_data['sv'], load_data['a'], load_data['c']


def split_datasets(data_c, dataset_dir, results_dir=None, sampling_rate_val=0.2, sampling_rate_test=0.1,
                   regex_rule=None):
    """
    Split the dataset into train, validation and test sets based on the unique ids.
    :param data_c:np.ndarray            Chart data, case ID's of each data point used to split the dataset.
    :param dataset_dir:str              Directory where the .npy files are located
    :param results_dir:str              Directory where the indices for the splits and the trained network will be saved
    :param sampling_rate_val:float      Percentage of the dataset to be used for validation
    :param sampling_rate_test:float     Percentage of the dataset to be used for testing
    :param regex_rule:NoneType          Regex rule to be used for filtering the dataset
    :return:
           indices_train:np.ndarray     Indices of the training set
           indices_val:np.ndarray       Indices of the validation set
           indices_test:np.ndarray      Indices of the test set
    """
    file_train = os.path.join(dataset_dir, 'indices_train_*.npy')
    file_val = os.path.join(dataset_dir, 'indices_val_*.npy')
    file_test = os.path.join(dataset_dir, 'indices_test_*.npy')
    if glob.glob(file_train) and glob.glob(file_val) and glob.glob(file_test):
        indices_train = np.load(glob.glob(file_train)[0])
        indices_val = np.load(glob.glob(file_val)[0])
        indices_test = np.load(glob.glob(file_test)[0])

        if results_dir:
            # Save the indices for the splits to the results directory
            np.save(os.path.join(results_dir, os.path.basename(glob.glob(file_train)[0])), indices_train)
            np.save(os.path.join(results_dir, os.path.basename(glob.glob(file_val)[0])), indices_val)
            np.save(os.path.join(results_dir, os.path.basename(glob.glob(file_test)[0])), indices_test)

    else:
        # Calculate sampling rate for the train split
        sampling_rate_train = round(1 - sampling_rate_val - sampling_rate_test, 1)
        np.random.seed(3290)  # Set seed for reproducibility

        unique_ids = np.unique(data_c)
        random_index = np.random.choice(['train', 'val', 'test'], size=len(unique_ids),
                                        p=[sampling_rate_train, sampling_rate_val, sampling_rate_test])

        train_chart = unique_ids[np.where(random_index == 'train')]
        val_chart = unique_ids[np.where(random_index == 'val')]
        test_chart = unique_ids[np.where(random_index == 'test')]

        sel_idx_train = np.array([c in train_chart for c in data_c])
        sel_idx_val = np.array([c in val_chart for c in data_c])
        sel_idx_test = np.array([c in test_chart for c in data_c])

        if regex_rule is not None:
            r1 = re.compile(regex_rule)
            v_match_1 = np.vectorize(lambda x: bool(r1.match(x)))
            regex_matched_index = np.array(v_match_1(data_c))
        else:
            regex_matched_index = np.array([True] * len(data_c))

        indices_train = (sel_idx_train & regex_matched_index)
        indices_val = (sel_idx_val & regex_matched_index)
        indices_test = (sel_idx_test & regex_matched_index)

        # Save the indices for the splits to the dataset directory
        np.save(file_train.replace('*', time.strftime('%y%m%d')), indices_train)
        np.save(file_val.replace('*', time.strftime('%y%m%d')), indices_val)
        np.save(file_test.replace('*', time.strftime('%y%m%d')), indices_test)

        if results_dir:
            # Save the indices for the splits to the network training results directory
            np.save(os.path.join(results_dir, f"indices_train_{time.strftime('%y%m%d')}"), indices_train)
            np.save(os.path.join(results_dir, f"indices_val_{time.strftime('%y%m%d')}"), indices_val)
            np.save(os.path.join(results_dir, f"indices_test_{time.strftime('%y%m%d')}"), indices_test)

    if results_dir:
        # Save the subject IDs used for the splits to the network training results directory
        save_subject_ids(data_c[indices_train], 'training', results_dir)
        save_subject_ids(data_c[indices_val], 'validation', results_dir)
        save_subject_ids(data_c[indices_test], 'testing', results_dir)

    return indices_train, indices_val, indices_test


def save_subject_ids(subject_ids, dataset, results_dir):
    """
    Record used subject IDs for given dataset in a .csv file
    :param subject_ids:np.ndarray   Subject id's belonging to the samples that ended up in 'dataset'
    :param dataset:str              Name of the dataset
    :param results_dir:str          Directory where the results will be saved
    """
    subject_ids_unique, counts_per_id = np.unique(subject_ids, return_counts=True)
    with open(os.path.join(results_dir, f"subject_ids_used_in_{dataset}.csv"), 'wt') as f:
        f.write('chart_names, counts\n')
        for o1, o2 in zip(subject_ids_unique, counts_per_id):
            f.write(f"{o1}, {o2}\n")
