import numpy as np
import pandas as pd
import scipy
import os
import time
from dotenv import load_dotenv

from apconet_packages.load_data import Datasets, load_datasets, split_datasets

filepath_env = 'vars.env'
load_dotenv(filepath_env)

stage = 'finetune'
dataset_version = '240302'
dataset_dir = os.path.join(os.environ['DATA_FOLDER_PATH'], f'{stage}_{dataset_version}')

# %% =================================== Load the data and create the data splits ======================================
print(f"Start loading data from dataset version: {dataset_dir}")
all_x, all_y, all_a, all_c = load_datasets(dataset_dir, stage)
indices_train, indices_val, indices_test = split_datasets(data_c=all_c, dataset_dir=dataset_dir, )
print(f"Data loading done. Length of Data: {len(all_x)} samples")

start_time_data_build = time.time()
print("\tStart building datasets")
full_data = Datasets(all_x=all_x, all_y=all_y, all_a=all_a, all_c=all_c)
train_set = Datasets(all_x=all_x, all_y=all_y, all_a=all_a, all_c=all_c, flag=indices_train)
val_set = Datasets(all_x=all_x, all_y=all_y, all_a=all_a, all_c=all_c, flag=indices_val)
test_set = Datasets(all_x=all_x, all_y=all_y, all_a=all_a, all_c=all_c, flag=indices_test)
print("\tDataset building finished, "
      f"elapsed time: {time.strftime('%M:%S', time.localtime(time.time() - start_time_data_build))}")

print('Getting patient demographics...')
demographics = full_data.get_patient_demographics()
demographics_train = train_set.get_patient_demographics()
demographics_val = val_set.get_patient_demographics()
demographics_test = test_set.get_patient_demographics()

print('Getting patient stroke volumes...')
sv_mean = full_data.get_patient_mean_sv()
sv_mean_train = train_set.get_patient_mean_sv()
sv_mean_val = val_set.get_patient_mean_sv()
sv_mean_test = test_set.get_patient_mean_sv()

print('Getting patient mean arterial pressures...')
map_mean = full_data.get_patient_mean_map()
map_mean_train = train_set.get_patient_mean_map()
map_mean_val = val_set.get_patient_mean_map()
map_mean_test = test_set.get_patient_mean_map()

statistics = pd.concat([demographics, sv_mean['sv'], map_mean['map']*100], axis=1)
statistics_train = pd.concat([demographics_train, sv_mean_train['sv'], map_mean_train['map']*100], axis=1)
statistics_val = pd.concat([demographics_val, sv_mean_val['sv'], map_mean_val['map']*100], axis=1)
statistics_test = pd.concat([demographics_test, sv_mean_test['sv'], map_mean_test['map']*100], axis=1)

# %% ==================== Display total number of samples per split and number of IDs per split ========================
print("_____________________________________________________________________\n")
total = len(val_set.chart_pt) + len(train_set.chart_pt) + len(test_set.chart_pt)
ids = np.unique(all_c)
ids_train = np.unique(train_set.chart_pt)
ids_val = np.unique(val_set.chart_pt)
ids_test = np.unique(test_set.chart_pt)
print(f"Total nr of IDs:\t\t\t{len(ids):3.0f},\t Total nr of samples:\t{total}")
print(f"Train set nr of IDs: \t\t{len(ids_train):3.0f},\t Percentage of samples:\t{len(train_set.chart_pt) / total * 100:7.2f}%")
print(f"Validation set nr of IDs: \t{len(ids_val):3.0f},\t Percentage of samples:\t{len(val_set.chart_pt) / total * 100:7.2f}%")
print(f"Test set nr of IDs: \t\t{len(ids_test):3.0f},\t Percentage of samples:\t{len(test_set.chart_pt) / total * 100:7.2f}%")
print("_____________________________________________________________________\n")


# %% ================================== Exploratory Data Analysis on Demographics ======================================

print("___________________________________________________________\n")
print("Descriptive statistics for the full data set:\n ")
print(statistics[['age', 'sex', 'height', 'weight', 'sv', 'map']].describe())
print(f"Number of male in train set: {np.sum(statistics.sex.sum())}")
print("___________________________________________________________\n")
print("Descriptive statistics for the training data set:\n ")
print(statistics_train[['age', 'sex', 'height', 'weight', 'sv', 'map']].describe())
print(f"Number of male in train set: {np.sum(statistics_train.sex.sum())}")
print("___________________________________________________________\n")
print("Descriptive statistics for the validation data set:\n ")
print(statistics_val[['age', 'sex', 'height', 'weight', 'sv', 'map']].describe())
print(f"Number of male in val set: {np.sum(statistics_val.sex.sum())}")
print("___________________________________________________________\n")
print("Descriptive statistics for the test data set:\n ")
print(statistics_test[['age', 'sex', 'height', 'weight', 'sv', 'map']].describe())
print(f"Number of male in test set: {np.sum(statistics_test.sex.sum())}")
print("___________________________________________________________\n")

# %% =========== Normality tests on all continuous variables (age, height, weight, mean SV, and mean MAP) ==============

statistics = [statistics_train, statistics_val, statistics_test]
for i, labels in enumerate(['Train', 'Validation', 'Test']):
    print("___________________________________________________________")
    print(f"{labels} set Shapiro-Wilk normality tests\n")
    print(f"Age:\t\tp-value = {scipy.stats.shapiro(statistics[i]['age'])[1]}")
    print(f"Height:\t\tp-value = {scipy.stats.shapiro(statistics[i]['height'])[1]}")
    print(f"Weight:\t\tp-value = {scipy.stats.shapiro(statistics[i]['weight'])[1]}")
    print(f"Mean SV:\tp-value = {scipy.stats.shapiro(statistics[i]['sv'])[1]}")
    print(f"Mean MAP:\tp-value = {scipy.stats.shapiro(statistics[i]['map'])[1]}\n")
    print("___________________________________________________________\n")

# %% ================= Mann-Whitney U test for comparing data set distributions continuous variables ===================
# ======================== Pearson chi-square test for comparing data set distributions on gender ======================
# ========================= If p-value < 0.05 variable distributions are significantly different =======================

print("Mann-Whitney U test p-values for continuous variables (age, height, weight, mean SV, and mean MAP)\n"
      "Pearson chi-square test for categorical variables (sex)\n")
statistics = [(statistics_train, statistics_val), (statistics_train, statistics_test),
                (statistics_val, statistics_test)]
for i, labels in enumerate([('Train', 'Validation'), ('Train', 'Test'), ('Validation', 'Test')]):
    statistics1 = statistics[i][0]
    statistics2 = statistics[i][1]
    print("___________________________________________________________")
    print(f"{labels[0]} set vs {labels[1]} set\n")
    print(f"Age:\t\tp-value = {scipy.stats.mannwhitneyu(statistics1['age'], statistics2['age'])[1]}")
    observed_table = np.array([[np.sum(statistics1['sex']), np.sum(statistics2['sex'])],
                               [np.sum(statistics1['sex'] == 0), np.sum(statistics2['sex'] == 0)]])
    print(f"Sex:\t\tp-value = {scipy.stats.chi2_contingency(observed_table)[1]}")
    print(f"Height\t\tp-value = {scipy.stats.mannwhitneyu(statistics1['height'], statistics2['height'])[1]}")
    print(f"Weight:\t\tp-value = {scipy.stats.mannwhitneyu(statistics1['weight'], statistics2['weight'])[1]}\n")

    print(f"Mean SV:\tp-value = {scipy.stats.mannwhitneyu(statistics1['sv'], statistics2['sv'])[1]}")
    print(f"Mean MAP:\tp-value = {scipy.stats.mannwhitneyu(statistics1['map'], statistics2['map'])[1]}")

    print("___________________________________________________________\n")
