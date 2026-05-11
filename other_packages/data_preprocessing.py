import vitaldb
import numpy as np
import pandas as pd
from tqdm import tqdm
import statsmodels.api as sm
# import matplotlib.pyplot as plt


from other_packages.arr import detect_peaks


def load_record_for_case_id(case_id, track_names, sampling_rate=1 / 500):
    """
    Returns the record of the queried tracks for the given the case_id if all tracks contain data.
    :param case_id:int          queried case id
    :param track_names:list     queried tracks
    :param sampling_rate:float  sampling rate of the data in seconds
    :return:
            record:np.ndarray   record of current case ID with queried tracks, shape (nr_of_timepoints, nr_of_tracks)
    """
    record = vitaldb.vital_recs(ipath=case_id, track_names=track_names, interval=sampling_rate)
    if len(record) == 0:  # finds cases where none of the tracks were found
        print("   No tracks found.")
        return None
    else:  # if the tracks were found
        # if all required tracks are not empty
        if np.all([(not np.isnan(record[:, track_nr]).all()) for track_nr in range(len(track_names))]):
            print("   All tracks found!")
            return record
        else:  # if any are missing
            print("   Missing required tracks.")
            return None


def sample_from_record(record, sampling_rate=1 / 500, pac=False):
    """
    Samples 20-second ABP segments before each SV entry from the full record
    :param record:np.ndarray            the full ABP and SV records with shape (nr_of_timepoints, nr_of_tracks)
    :param sampling_rate:float          sampling rate of the data in seconds
    :param pac:boolean                  if True, two SVs, one for FloTrac and one for PAC, will be available
    :return:
            samples_abp:np.ndarray      20 second ABP segments with shape (nr_of_samples, 1/sampling_rate*20)
            samples_sv:np.ndarray       SVs FloTrac at end of corresponding ABP segment with shape (nr_of_samples, 1)
            samples_sv_pac:np.ndarray   SVs PAC at end of corresponding ABP segment with shape (nr_of_samples, 1)
            indices_sv:np.ndarray       time indices of the SVs with shape (nr_of_samples, 1)
    """
    sample_length = int(1 / sampling_rate * 20)

    track_abp = record[:, 0]
    track_sv = record[:, 1]

    # Find the indices of the SV track that are not NaN
    if pac:  # If PAC is available we want the indices where both SV tracks are not NaN
        track_sv_pac = record[:, 2]
        # Recording mismatch between two measurement techniques can occur, so we forward fill the PAC tracks
        # with 2 / sampling_rate time steps = 2 seconds to make them overlap with the FloTrac tracks.
        pac_forward_fill_limit = int(2 / sampling_rate)
        track_sv_pac = pd.Series(track_sv_pac).ffill(limit=pac_forward_fill_limit).to_numpy()
        indices_sv = np.where(~np.isnan(track_sv) & ~np.isnan(track_sv_pac))[0]
    else:
        track_sv_pac = None
        indices_sv = np.where(~np.isnan(track_sv))[0]

    # Find the indices of the ABP segments that are 20 seconds before the SV indices
    indices_abp = np.transpose(np.linspace(indices_sv - sample_length, indices_sv - 1, num=sample_length))
    indices_abp = indices_abp.reshape(len(indices_sv), sample_length).astype(int)
    indices_sv = indices_sv.reshape(len(indices_sv), 1)

    samples_sv = track_sv[indices_sv]
    print(f"{len(samples_sv)} samples were obtained from the track.")
    samples_abp = track_abp[indices_abp]
    samples_sv_pac = None
    if pac:
        samples_sv_pac = track_sv_pac[indices_sv]
    return samples_abp, samples_sv, samples_sv_pac, indices_sv


def lowess_smoothing(samples_sv, indices_sv, sampling_rate=1 / 500):
    """
    Performs LOWESS smoothing using the statsmodels.nonparametric.smoothers_lowess.lowess package. If SV values were
    not recorded for > 200s within a single record, the LOWESS algorithm is applied to the slices before and after the
    measurement gap separately.
    :param samples_sv:np.ndarray           SVs at the end of the corresponding ABP segment with shape (nr_of_samples, 1)
    :param indices_sv:np.ndarray           time indices of the SVs with shape (nr_of_samples, 1)
    :param sampling_rate:float             sampling rate of the data in seconds
    :return:
            samples_sv_smoothed:np.ndarray SVs smoothed using LOWESS with shape (nr_of_samples, 1)
    """
    diffs = np.diff(indices_sv.reshape(-1))
    slicing_locs = (np.where(diffs > 200 / sampling_rate)[0] + 1).tolist()  # +1 since we want the slice loc
    slicing_locs = [0] + slicing_locs + [len(indices_sv) + 1]  # add start and end of list
    samples_sv_smoothed = np.array([])
    for slice_index in range(1, len(slicing_locs)):  # loop over the slices
        i_slice = indices_sv[slicing_locs[slice_index - 1]:slicing_locs[slice_index]]
        s_slice = samples_sv[slicing_locs[slice_index - 1]:slicing_locs[slice_index]]
        s_slice_smoothed = sm.nonparametric.lowess(exog=i_slice.reshape([len(i_slice)]),
                                                   endog=s_slice.reshape([len(s_slice)]),
                                                   frac=0.03, return_sorted=False)
        samples_sv_smoothed = np.append(samples_sv_smoothed, s_slice_smoothed)
    return samples_sv_smoothed.reshape(len(samples_sv_smoothed), 1)


def remove_unsuitable_samples(samples_abp, samples_sv, samples_sv_pac=None, sampling_rate=1 / 500, vpb_threshold=100):
    """
    Removes samples with a blood pressure <25 mmHg or >250 mmHg and an SV <20 mL or >200 mL.
    Applies beat-detection and removes samples with an HR <30 bpm or >180 bpm, a pulse pressure <20 mm Hg,
    or with frequent (>50%) premature ventricular contractions. REMOVING VPBs NOT CORRECTLY IMPLEMENTED YET!
    :param samples_abp:np.ndarray         20 second ABP segments
    :param samples_sv:np.ndarray          SV measurements at the end of the corresponding ABP segment
    :param samples_sv_pac:np.ndarray      SV measurements at the end of the corresponding ABP segment from PAC
    :param sampling_rate:float            sampling rate of the data in seconds
    :param vpb_threshold:float            threshold for the RMSSD of the HRV to determine if there are VPBs
    :return:
           samples_abp_suit:np.ndarray    20 second ABP segments that are suitable
           samples_sv_suit:np.ndarray     SV measurements at the end of the corresponding ABP segment that are suitable
           samples_sv_pac_suit:np.ndarray SV measurements at the end of the corresponding ABP segment from PAC that are
                                          suitable
    """
    indices_to_be_removed = set()

    # 1. ABP <25 mmHg or >250 mmHg
    min_pressures = samples_abp.min(axis=1)
    max_pressures = samples_abp.max(axis=1)
    indices_to_be_removed.update(np.where(min_pressures < 25)[0])
    indices_to_be_removed.update(np.where(max_pressures > 250)[0])
    indices_to_be_removed.update(np.where(np.isnan(min_pressures))[0])
    indices_to_be_removed.update(np.where(np.isnan(max_pressures))[0])

    # 2. SV <20 mL or >200 mL
    indices_to_be_removed.update(np.where(samples_sv < 20)[0])
    indices_to_be_removed.update(np.where(samples_sv > 200)[0])
    if samples_sv_pac is not None:
        indices_to_be_removed.update(np.where(samples_sv_pac < 20)[0])
        indices_to_be_removed.update(np.where(samples_sv_pac > 200)[0])

    # Remove as many unsuitable samples before here, because the hr, pvb, and pp calculations take long!
    def remove_samples(samples, remove_indices):
        return np.delete(samples, np.array(list(remove_indices)), axis=0)

    samples_abp_suit = samples_abp
    samples_sv_suit = samples_sv
    samples_sv_pac_suit = samples_sv_pac
    if len(indices_to_be_removed):
        samples_abp_suit = remove_samples(samples_abp, indices_to_be_removed)
        samples_sv_suit = remove_samples(samples_sv, indices_to_be_removed)
        if samples_sv_pac is not None:
            samples_sv_pac_suit = remove_samples(samples_sv_pac, indices_to_be_removed)
        indices_to_be_removed = set()

    sampling_rate_hz = 1 / sampling_rate
    with tqdm(total=len(samples_abp_suit)) as pbar:  # define progress bar
        pbar.set_description('Removing unsuitable samples based on peak detection...')

        for sample_index, sample_abp in enumerate(samples_abp_suit):
            # Peak-detection algorithm for the PP and BP: returns indices for where peaks are
            min_peaks, max_peaks = detect_peaks(sample_abp, sampling_rate_hz)
            min_values = sample_abp[min_peaks]
            max_values = sample_abp[max_peaks]

            # 3. HR <30 bpm or >180 bpm
            min_intervals = np.diff(min_peaks)
            max_intervals = np.diff(max_peaks)
            median_interval_length = np.median(np.concatenate([min_intervals, max_intervals]))
            median_hr_bpm = 1 / (median_interval_length * sampling_rate) * 60
            if (median_hr_bpm < 30) or (median_hr_bpm > 180) or np.isnan(median_hr_bpm):
                indices_to_be_removed.add(sample_index)
                pbar.update(1)
                continue

            # ================================= REMOVAL OF VPBs STILL NEEDS UPDATE ====================================

            # 4. Frequent (>50%) premature ventricular contractions
            sbp_intervals_ms = max_intervals * sampling_rate / 1000  # systolic blood pressure intervals in milliseconds
            successive_differences = np.diff(sbp_intervals_ms)
            hrv_rmssd = np.sqrt(np.mean(successive_differences ** 2))  # Root Mean Square of Successive Differences

            if hrv_rmssd > vpb_threshold:
                indices_to_be_removed.add(sample_index)
                pbar.update(1)
                continue

            # =============================== REMOVAL OF VPBs STILL NEEDS UPDATE END ==================================

            # # for quick visualisation of peak detection
            # plt.plot(sample_abp)
            # plt.scatter(x=min_peaks, y=min_values, c="orange")
            # plt.scatter(x=min_peaks, y=min_values, c="orange")
            # plt.xlabel("Time (s)")
            # plt.ylabel("Pressure (mmHg)")
            # plt.title("Peak detection algorithm")
            # plt.show()

            # pulse pressure <20 mmHg
            # pp = (systole) - (diastole just before systole), so based on min and next max
            # systolic pressure always comes first and last (len(max_wave) > len(min_wave))
            pps = [max_values[m + 1] - min_values[m] for m in range(len(min_values))]
            if any(pp < 20 for pp in pps):
                indices_to_be_removed.add(sample_index)
            pbar.update(1)

    # Remove as many samples before here, the PVB calculation takes long
    if len(indices_to_be_removed):
        samples_abp_suit = remove_samples(samples_abp_suit, indices_to_be_removed)
        samples_sv_suit = remove_samples(samples_sv_suit, indices_to_be_removed)
        if samples_sv_pac is not None:
            samples_sv_pac_suit = remove_samples(samples_sv_pac_suit, indices_to_be_removed)

    print("\nOf the {} ABP samples, {} are suitable.".format(len(samples_abp), len(samples_abp_suit)))
    return samples_abp_suit, samples_sv_suit, samples_sv_pac_suit


def read_demographic_data(path):
    """
    This function reads the demographic data from a .csv file
    :param path:string                  path to read .csv file
    :return:
            demographics:pd:DataFrame   demographics for all the case ids
    """
    csv_file = pd.read_csv(path)
    demographics = csv_file[['caseid', 'age', 'sex', 'weight', 'height']].loc[csv_file.caseid != 'Slide ?????? ']
    demographics.reset_index(inplace=True, drop=True)
    demographics = demographics.astype({'caseid': int, 'age': float, 'sex': str, 'weight': float, 'height': float})
    demographics.sex = (demographics.sex == 'M').astype(int)
    return demographics


def create_arrays(folder_path, case_ids, nr_of_samples, sampling_rate=1 / 500, demographics=None, pac=False):
    """
    This function creates the arrays from all the (pre)train files
    :param folder_path:string           path to the pretrain data folder with separate ids
    :param nr_of_samples:int            total amount samples (rows of data)
    :param case_ids:list                case IDs
    :param sampling_rate:float          sampling rate of the data in seconds
    :param demographics:pd.DataFrame    demographic data for all available case IDs
    :param pac:boolean                  if True, extracts 2 SVs from the record
    :return:
            array_w:np.ndarray          wave data points with shape (nr_of_samples, 20/sampling_rate)
            array_sv:np.ndarray         SV values with shape (nr_of_samples, 0)
            array_a:np.ndarray          demographic data with shape (nr_of_samples, 4)
            array_c:np.ndarray          case IDs with shape (nr_of_samples, 0)
    """
    mode = 'train_data'
    if demographics is not None:
        mode = 'pretrain_data'

    # Allocate memory to not truncate the data
    # (data type needs to be float64, but too little memory that can be allocated)
    array_w = np.ndarray((nr_of_samples, int(20 / sampling_rate)), dtype=np.float32)
    if pac:
        array_sv = np.ndarray((nr_of_samples, 2))
    else:
        array_sv = np.ndarray((nr_of_samples,))
    array_a = np.ndarray((nr_of_samples, 4))
    array_c = np.ndarray((nr_of_samples,))

    idx = 0
    with tqdm(total=len(case_ids)) as pbar:  # define progress bar
        pbar.set_description('Stacking case ID arrays of samples...')
        for case_id in case_ids:
            np_w, np_sv, np_a, np_c = None, None, None, None
            if mode == 'pretrain_data':
                path_samples = f"{folder_path}separate_ids\\{case_id}.npy"
                if pac:
                    path_samples = f"{folder_path}separate_ids_PAC\\{case_id}_PAC.npy"
                curr_demographics = demographics.loc[demographics.caseid == case_id]
                np_w, np_sv, np_a, np_c = read_pretrain_data_to_arrays(path_samples, curr_demographics, pac=pac)
            elif mode == 'train_data':
                path_samples = f"{folder_path}Train\\{case_id}"
                np_w, np_sv, np_a, np_c = read_train_data_to_arrays(path_samples)

            curr_nr_of_samples = len(np_sv)

            array_w[idx:idx + curr_nr_of_samples, :] = np_w
            if pac:
                array_sv[idx:idx + curr_nr_of_samples, :] = np_sv
            else:
                array_sv[idx:idx + curr_nr_of_samples] = np_sv
            array_a[idx:idx + curr_nr_of_samples, :] = np_a
            array_c[idx:idx + curr_nr_of_samples] = np_c

            idx += curr_nr_of_samples
            pbar.update(1)

    return array_w, array_sv, array_a, array_c


def read_pretrain_data_to_arrays(path, demographics, pac=False):
    """
    This function reads and re-formats .npy files for pretraining data
    :param path:string                  path to the .npy     file
    :param demographics:pd.DataFrame    demographic data for current case IDs
    :param pac:boolean                  if True, extracts 2 SVs from the record
    :return:
            np_w:np.ndarray             wave data points with shape (nr_of_samples, 20/sampling_rate)
            np_sv:np.ndarray            SV values with shape (nr_of_samples, 0)
            np_a:np.ndarray             demographic data age, sex, weight, height with shape (nr_of_samples, 4)
            np_c:np.ndarray             case IDs with shape (nr_of_samples, 0)
    """
    samples = np.load(path)
    case_id = int(path.split('\\')[-1].strip('.npy').strip('_PAC'))
    if pac:
        np_w = samples[:, 2:]
        np_sv = samples[:, 0:2]
    else:
        np_w = samples[:, 1:]
        np_sv = samples[:, 0]
    np_a = np.repeat(demographics[['age', 'sex', 'weight', 'height']].to_numpy(), len(samples), axis=0)
    np_c = np.repeat(np.array([case_id]), len(samples), axis=0).astype(int)
    return np_w, np_sv, np_a, np_c


def read_train_data_to_arrays(path):
    """
    This function reads and re-formats .csv files for training data
    :param path:string                  path to the .csv file
    :return:
            np_w:np.ndarray             wave data points with shape (nr_of_samples, 20/sampling_rate)
            np_sv:np.ndarray            SV values with shape (nr_of_samples, 0)
            np_a:np.ndarray             demographic data age, sex, weight, height with shape (nr_of_samples, 4)
            np_c:np.ndarray             case IDs with shape (nr_of_samples, 0)
    """
    samples = pd.read_csv(path)
    samples = samples.to_numpy()
    case_id = int(path.split('\\')[-1].strip('.csv'))
    np_w = samples[:, 7:]
    np_sv = samples[:, 1]
    np_a = samples[:, 3:7]
    np_c = np.repeat(np.array([case_id]), len(samples), axis=0).astype(int)
    return np_w, np_sv, np_a, np_c
