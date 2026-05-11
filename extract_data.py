import vitaldb
import numpy as np
import pandas as pd
import pickle as pkl
import time
import math
import os
from tqdm import tqdm
from dotenv import load_dotenv
# import matplotlib.pyplot as plt

from other_packages.data_preprocessing import load_record_for_case_id, sample_from_record, lowess_smoothing, \
    remove_unsuitable_samples, read_demographic_data, create_arrays

if __name__ == "__main__":

    # =================================================== SETTINGS ====================================================
    load_pretrain_data_from_vitaldb = True
    load_flotrac_pac_data_from_vitaldb = True
    # If true, load only entries that have both FloTrac ('EV1000', 'Vigileo') and PAC ('Vigilance') data
    load_train_test_data_from_csv = False

    use_pickle = True  # If True, the .npy files will be saved with pickle, which allows for larger files.
    sampling_rate = 1 / 100  # in seconds
    vpb_threshold = 150  # heart rate variability threshold above which a sample is believed to contain VPBs.
    # ================================================= SETTINGS END ==================================================

    # Take environment variables from .env file.
    filepath_env = 'vars.env'
    load_dotenv(filepath_env)
    path_data = os.environ['DATA_FOLDER_PATH']

    preprocessing_start_time = time.time()
    version = '240302'

    if load_pretrain_data_from_vitaldb:

        path_pretrain = f"{path_data}Pretrain_{version}/"
        devices = ['EV1000', 'Vigileo']
        clinical_data = os.environ['DEMOGRAPHICS_FILE_NAME']  # name of the demographic data file

        # Create folders if they don't exist yet
        if not os.path.exists(path_pretrain):
            os.makedirs(path_pretrain)  # makedirs creates more sublevels if needed.
        if not os.path.exists(f"{path_pretrain}separate_ids/") and not load_flotrac_pac_data_from_vitaldb:
            os.mkdir(f"{path_pretrain}separate_ids/")
        elif not os.path.exists(f"{path_pretrain}separate_ids_PAC/") and load_flotrac_pac_data_from_vitaldb:
            os.mkdir(f"{path_pretrain}separate_ids_PAC/")

        all_case_ids = []
        nr_of_samples = 0

        # To save the case id numbers and the total number of samples
        data_stats_file = f"{path_pretrain}data_stats.pkl"
        if load_flotrac_pac_data_from_vitaldb:
            data_stats_file = data_stats_file.replace('.pkl', '_flotrac_pac.pkl')

        # Loop over the FloTrac devices
        for device in devices:

            # If the data_stats.pkl file has been generated, it means all data has been loaded before, skip the loop.
            if os.path.exists(data_stats_file):
                print(f"All pretrain data has been loaded!")
                with open(data_stats_file, "rb") as f:
                    data_stats = pkl.load(f)
                all_case_ids = data_stats['case_ids']
                nr_of_samples = data_stats['nr_of_samples']
                break

            # Set the required tracks that have to be extracted from the records
            track_names = ["SNUADC/ART", f"{device}/SV"]
            if load_flotrac_pac_data_from_vitaldb:  # If we want FloTrac + PAC entries
                track_names.append("Vigilance/SV")
            print(f"Loading {', '.join(track_names)}")

            # Find all case id's in VitalDB that have the required tracks
            case_ids = sorted(vitaldb.find_cases(track_names))
            all_case_ids.extend(case_ids)

            # For each case ID's: load the record, extract samples from the record, remove unsuitable samples
            for nr, case_id in enumerate(case_ids):

                # Check if file for current case id exists and the samples have been loaded and preprocessed before
                file_path = f"{path_pretrain}separate_ids/{case_id}"
                if load_flotrac_pac_data_from_vitaldb:
                    file_path = f"{path_pretrain}separate_ids_PAC/{case_id}_PAC"
                if os.path.exists(file_path + '.npy'):
                    print(f"Case ID: {case_id} already preprocessed.\tnr {nr} / {len(case_ids)}")
                    samples = np.load(f"{file_path}.npy")
                    nr_of_samples += len(samples)
                    continue

                start = time.time()
                print(f"------------------------------------\nCase ID: {case_id}\t\t\tnr {nr} / {len(case_ids)}"
                      f"\n\nLoading record...")

                # Load the record for the current case id if all the required tracks contain data
                record = load_record_for_case_id(case_id=case_id, track_names=track_names, sampling_rate=sampling_rate)

                # Create samples by extracting a 20-second ABP fragment before each SV measurement
                samples_abp, samples_sv, samples_sv_pac, indices_sv = (
                    sample_from_record(record=record, sampling_rate=sampling_rate,
                                       pac=load_flotrac_pac_data_from_vitaldb))

                # Perform LOWESS smoothing on the SV values to remove fluctuations that are clinically unlikely
                samples_sv_smoothed = lowess_smoothing(samples_sv=samples_sv, indices_sv=indices_sv,
                                                       sampling_rate=sampling_rate)
                if load_flotrac_pac_data_from_vitaldb:
                    samples_sv_pac_smoothed = lowess_smoothing(samples_sv=samples_sv_pac, indices_sv=indices_sv,
                                                               sampling_rate=sampling_rate)
                else:
                    samples_sv_pac_smoothed = None

                # # For quick visualisation of LOWESS results
                # x_time = [int(i * sampling_rate) / 3600 for i in indices_sv]
                # plt.scatter(x_time, samples_sv, alpha=0.5, s=5)
                # plt.plot(x_time, samples_sv_smoothed, "r")
                # plt.xlabel("Time (h)")
                # plt.ylabel("Stroke volume (mL)")
                # plt.title("Smoothed Stroke Volumes using LOWESS")
                # plt.show()

                # Remove samples that are unsuitable for training the NN model based on physiological thresholds
                samples_abp_suit, samples_sv_suit, samples_sv_pac_suit = remove_unsuitable_samples(
                    samples_abp=samples_abp, samples_sv=samples_sv_smoothed, samples_sv_pac=samples_sv_pac_smoothed,
                    sampling_rate=sampling_rate, vpb_threshold=vpb_threshold)

                # Save all suitable samples to a .npy file
                if load_flotrac_pac_data_from_vitaldb:
                    # Save all suitable samples to a .npy file
                    samples = np.concatenate([samples_sv_suit, samples_sv_pac_suit, samples_abp_suit], axis=1)
                else:
                    samples = np.concatenate([samples_sv_suit, samples_abp_suit], axis=1)
                np.save(file_path, samples)

                nr_of_samples += len(samples)

                print("Preprocessing for case id {} finished in {:02d}:{:02d} minutes.\n".format(
                    case_id, math.floor((time.time() - start) / 60), round((time.time() - start) % 60)))

        print("------------------------------------\n"
              "All pretrain data has been loaded!")
        data_stats = {'case_ids': all_case_ids, 'nr_of_samples': nr_of_samples}
        with open(data_stats_file, "wb") as f:
            pkl.dump(data_stats, f)

        # Give a warning if the clinical data has not been downloaded yet
        path_clinical_data = path_pretrain + clinical_data
        if not os.path.exists(path_clinical_data):
            raise Exception(
                "Download all clinical data from VitalDB website and place .csv file in the Pretrain folder!")

        # Read the demographic data
        print("Loading demographics for pretrain data...")
        demographics = read_demographic_data(path_clinical_data)

        # Reformat all the data into the right array structures or the algorithm
        print("Reformatting pretrain data into correct array structures...")
        array_w, array_sv, array_a, array_c = create_arrays(folder_path=path_pretrain, case_ids=all_case_ids,
                                                            nr_of_samples=nr_of_samples, sampling_rate=sampling_rate,
                                                            demographics=demographics,
                                                            pac=load_flotrac_pac_data_from_vitaldb)

        # # Save the arrays to batch files
        # separate_arrays(total_batch_size, path, array_wave, array_sv, array_a, array_c, 20)

        # Save each array to one file
        print("Saving pretrain data to .npy files...")
        save_path = path_pretrain
        if load_flotrac_pac_data_from_vitaldb:
            save_path += "PAC_patients/"
            if not os.path.exists(save_path):
                os.mkdir(save_path)
        np.save(f"{save_path}np_w_pretrain", array_w, allow_pickle=use_pickle)
        np.save(f"{save_path}np_sv_pretrain", array_sv, allow_pickle=use_pickle)
        np.save(f"{save_path}np_a_pretrain", array_a, allow_pickle=use_pickle)
        np.save(f"{save_path}np_c_pretrain", array_c, allow_pickle=use_pickle)

    if load_train_test_data_from_csv:

        path_train = f"{path_data}/Train/"

        # Create folder if it doesn't exist yet
        if not os.path.exists(path_train):
            os.mkdir(path_train)

        # Give a warning if the train data has not been downloaded from GitHub yet
        case_ids_paths = os.listdir(f"{path_train}Train/")
        if not case_ids_paths:
            raise Exception("Download Train data from GitHub: https://github.com/hyunlimy/APCONet"
                            "\n\t\t   Extract all into Train/Train folder!")

        # Count the total number of samples in order to preallocate memory to arrays
        nr_of_samples = 0
        with tqdm(total=len(case_ids_paths)) as pbar:  # define progress bar
            pbar.set_description('Counting the total nr of samples...')
            for case_id in case_ids_paths:
                samples = pd.read_csv(f"{path_train}Train/{case_id}")
                nr_of_samples += len(samples)
                pbar.update(1)
        print(f"Total number of samples: {nr_of_samples}")

        # Reformat all the data into the right array structures or the algorithm
        print("Reformatting train data into correct array structures...")
        array_w, array_sv, array_a, array_c = create_arrays(folder_path=path_train, case_ids=case_ids_paths,
                                                            nr_of_samples=nr_of_samples, sampling_rate=sampling_rate)

        np.save(f"{path_train}np_w_finetune", array_w, allow_pickle=use_pickle)
        np.save(f"{path_train}np_sv_finetune", array_sv, allow_pickle=use_pickle)
        np.save(f"{path_train}np_a_finetune", array_a, allow_pickle=use_pickle)
        np.save(f"{path_train}np_c_finetune", array_c, allow_pickle=use_pickle)

    elapsed = (time.time() - preprocessing_start_time)
    print("\nTOTAL TIME ELAPSED: {:02d}:{:02d}:{:02d} HOURS".format(
        math.floor(elapsed / 3600), math.floor((elapsed % 3600) / 60), round(elapsed % 60)))
