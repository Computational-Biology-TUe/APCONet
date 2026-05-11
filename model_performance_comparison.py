import os
import numpy as np
from scipy.stats import mannwhitneyu
from apconet_packages.model_loss_functions import me_loss, mae_loss, mpe_loss, mape_loss


# %% STATISTICAL COMPARISON OF ERRORS OF TWO MODELS

# Load the errors from the two models
stage = 'finetune'
model_yang = 'AF-15'
model_new = 'AF-11'
true_pred_yang = np.load(os.path.join(os.getcwd(), 'results', f'test_{stage}', model_yang, 'flotrac_pac', "SV_predictions.npy"))
true_pred_new = np.load(os.path.join(os.getcwd(), 'results', f'test_{stage}', model_new, 'flotrac_pac', "SV_predictions.npy"))

me, me_sd, errors = me_loss(true_pred_new[:, 1], true_pred_new[:, 0])
mae, mae_sd, absolute_errors = mae_loss(true_pred_new[:, 1], true_pred_new[:, 0])
mpe, mpe_sd, percentage_errors = mpe_loss(true_pred_new[:, 1], true_pred_new[:, 0])
mape, mape_sd, absolute_percentage_errors = mape_loss(true_pred_new[:, 1], true_pred_new[:, 0])

me_Yang, me_Yang_sd, errors_Yang = me_loss(true_pred_yang[:, 1], true_pred_yang[:, 0])
mae_Yang, mae_Yang_sd, absolute_errors_Yang = mae_loss(true_pred_yang[:, 1], true_pred_yang[:, 0])
mpe_Yang, mpe_Yang_sd, percentage_errors_Yang = mpe_loss(true_pred_yang[:, 1], true_pred_yang[:, 0])
mape_Yang, mape_Yang_sd, absolute_percentage_errors_Yang = mape_loss(true_pred_yang[:, 1], true_pred_yang[:, 0])

print(len(errors))

print("-------------- Mann-Whitney U test results -------------- ")
print(f"New error: \t\t\t\t\t\t{me:.1f} ({me_sd:.1f}),\tYang error: \t\t\t\t\t\t{me_Yang:.1f} ({me_Yang_sd:.1f}),\t test results: {mannwhitneyu(errors, errors_Yang)}")
print(f"New absolute error: \t\t\t{mae:.1f} ({mae_sd:.1f}),\tYang absolute error: \t\t\t\t{mae_Yang:.1f} ({mae_Yang_sd:.1f}),\t test results: {mannwhitneyu(absolute_errors, absolute_errors_Yang)}")
print(f"New percentage error: \t\t\t{mpe:.1f} ({mpe_sd:.1f}),\tYang percentage error: \t\t\t\t{mpe_Yang:.1f} ({mpe_Yang_sd:.1f}),\t test results: {mannwhitneyu(percentage_errors, percentage_errors_Yang)}")
print(f"New absolute percentage error: \t{mape:.1f} ({mape_sd:.1f}),\tYang absolute percentage error: \t{mape_Yang:.1f} ({mape_Yang_sd:.1f}),\t test results: {mannwhitneyu(absolute_percentage_errors, absolute_percentage_errors_Yang)}")
print("--------------------------------------------------------- ")
