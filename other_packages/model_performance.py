import os
import numpy as np
import pandas as pd

from apconet_packages.model_loss_functions import me_loss, mae_loss, mpe_loss, mape_loss


def model_performance(results_dir):
    """
    Calculate the model performance metrics from the true and predicted values.
    :param results_dir:str       The directory to read the SV predictions from and save the performance results to
    """
    try:
        true_pred = np.load(os.path.join(results_dir, 'SV_predictions.npy'))
    except FileNotFoundError:
        raise ValueError(f"No predictions fount in {results_dir}")

    y_true = true_pred[:, 0]
    y_pred = true_pred[:, 1]

    me, me_sd, _ = me_loss(y_pred, y_true)
    mae, mae_sd, _ = mae_loss(y_pred, y_true)
    mpe, mpe_sd, _ = mpe_loss(y_pred, y_true)
    mape, mape_sd, _ = mape_loss(y_pred, y_true)

    print(f"ME:\t{me:.2f} ±\t{me_sd:.2f}")
    print(f"MAE:\t{mae:.2f} ±\t{mae_sd:.2f}")
    print(f"MPE:\t{mpe:.2f} ±\t{mpe_sd:.2f}")
    print(f"MAPE:\t{mape:.2f} ±\t{mape_sd:.2f}")

    save_path_npy = os.path.join(results_dir, 'model_performance.npy')
    save_path_txt = os.path.join(results_dir, 'model_performance.txt')
    np.save(save_path_npy, np.array([me, me_sd, mae, mae_sd, mpe, mpe_sd, mape, mape_sd]))
    with open(save_path_txt, 'w+') as f:
        f.write(f"ME:\t{me:.2f} ±\t{me_sd:.2f}\n"
                f"MAE:\t{mae:.2f} ±\t{mae_sd:.2f}\n"
                f"MPE:\t{mpe:.2f} ±\t{mpe_sd:.2f}\n"
                f"MAPE:\t{mape:.2f} ±\t{mape_sd:.2f}\n")

    # Write results to xlsx file
    if os.path.split(results_dir)[-1] == 'flotrac_pac':
        model = results_dir.split('\\')[3] + '_flotrac_pac'
        stage = results_dir.split('\\')[2].split('_')[-1]
    else:
        model = os.path.basename(results_dir)
        stage = os.path.split(results_dir)[-2].split('_')[-1]
    try:
        if stage == 'pretrain':
            df_results = pd.read_excel('./results/test_pretrain_errors.xlsx')
        elif stage == 'finetune':
            df_results = pd.read_excel('./results/test_finetune_errors.xlsx')
        else:
            raise ValueError('No results file found')
    except FileNotFoundError:
        # Create a new results file if it does not exist
        df_results = pd.DataFrame(columns=['model', 'ME', 'ME_SD', 'MAE', 'MAE_SD', 'MPE', 'MPE_SD', 'MAPE', 'MAPE_SD'])

    # Check if results are already there, if so, overwrite them
    model_loc = df_results.index[df_results.model == model].tolist()
    if model_loc:
        df_results.loc[model_loc[0]] = [model, me.item(), me_sd.item(), mae.item(), mae_sd.item(), mpe.item(),
                                        mpe_sd.item(), mape.item(), mape_sd.item()]
    # If not, append them to the end
    else:
        df_results.loc[len(df_results)] = [model, me.item(), me_sd.item(), mae.item(), mae_sd.item(), mpe.item(),
                                           mpe_sd.item(), mape.item(), mape_sd.item()]

    # (Over)write the results to a xlsx file
    df_results.to_excel(f'./results/test_{stage}_errors.xlsx', index=False)
