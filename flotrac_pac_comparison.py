import os
import numpy as np

from other_packages.model_performance import model_performance
from other_packages.custom_plots import scatter_plot, bland_altman_plot, four_quadrant_plot


# %% ============================================== Load the data ==================================================
# First column is FloTrac, second column is PAC, but PAC is true value in true_pred, so swap them.
test_c = np.load(r'D:\abpco\Finetune_240302\PAC_patients\np_c_finetune.npy')
svs = np.load(r'D:\abpco\Finetune_240302\PAC_patients\np_sv_finetune.npy')
svs = svs[:, [1, 0]]
results_dir = r'.\results\test_finetune\FloTrac-PAC'
np.save(os.path.join(results_dir, 'SV_predictions.npy'), svs)


# %% ==================================== Calculate test performance and plots =====================================
# Calculate and print model performance metrics
model_performance(results_dir)

# Create and save scatter, bland-altman and four-quadrant plots
scatter_plot(results_dir, test_c, density=True)
scatter_plot(results_dir, test_c, density=False)
bland_altman_plot(results_dir, test_c, density=True)
bland_altman_plot(results_dir, test_c, density=False)
four_quadrant_plot(results_dir, test_c)
