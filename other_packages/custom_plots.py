import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, spearmanr, pearsonr


def subplots(rows, cols, figsize=(10, 6)):
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    return fig, axes


def fig_ax_true_pred(results_dir):
    fig, ax = plt.subplots(1, 1)
    try:
        true_pred = np.load(os.path.join(results_dir, 'SV_predictions.npy'))
    except FileNotFoundError:
        raise ValueError(f"No predictions found in {results_dir}")

    true = true_pred[:, 0]
    pred = true_pred[:, 1]

    return fig, ax, true, pred


def scatter_plot(results_dir, test_c, density=True):
    fig, ax, true, pred = fig_ax_true_pred(results_dir)

    if density:
        # Color is density
        mode = "density"
        palette = "viridis"
        if os.path.isfile(os.path.join(results_dir, f"scatter_density.npy")):
            true, pred, test_c = np.load(os.path.join(results_dir, f"scatter_density.npy"))
        else:
            # Create data for density graph
            xy = np.vstack([true, pred])
            z = gaussian_kde(xy)
            z2 = z.evaluate(xy)
            idx = z2.argsort()
            true, pred, density = np.array(true)[idx], np.array(pred)[idx], z2[idx]
            test_c = density
            np.save(os.path.join(results_dir, f"scatter_{mode}.npy"), np.array([true, pred, density]))
    else:
        # Color per patient
        mode = "patient"
        palette = "Spectral_r"

    ax.scatter(x=true, y=pred, c=test_c, cmap=palette, edgecolor="none", s=12)
    ax.axline((0, 0), slope=1, linestyle="--", color="black", alpha=0.5)

    if os.path.split(results_dir)[0].split('_')[1] == 'finetune':
        ax.set_xlabel("SV$_{PAC}$ (mL)")
    elif os.path.split(results_dir)[0].split('_')[1] == 'pretrain':
        ax.set_xlabel("SV$_{FloTrac}$ (mL)")
    else:
        raise ValueError("Unknown stage")
    if os.path.split(results_dir)[1] == 'FloTrac-PAC':
        ax.set_ylabel("SV$_{FloTrac}$ (mL)")
    else:
        ax.set_ylabel("SV$_{DL}$ (mL)")
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 200)

    # Calculate Spearman correlation coefficient
    # nan_policy determines how to handle when nan values appear
    # null hypothesis: there is no correlation between the two variables
    # alternative hypothesis: there is a nonzero correlation which can be negative or positive
    rho, p_spear = spearmanr(true, pred, axis=0, nan_policy='propagate', alternative='two-sided')
    print(f"Spearman correlation coefficient: {rho:.2f}, p-value: {p_spear:.3f}")
    r, p_pears = pearsonr(true, pred, alternative='two-sided')
    print(f"Pearson correlation coefficient: {r:.2f}, p-value: {p_pears:.3f}")

    # Annotate the plot with Spearman rho value
    bbox = {'facecolor': 'w', 'alpha': 0.7, 'linestyle': ''}
    ax.text(195, 15, f"Pearson's$-r$ = {r:.2f}" "\n" fr"Spearman's$-\rho$ = {rho:.2f}", fontsize=10,
            horizontalalignment='right', bbox=bbox)

    # Save the figure
    plt.savefig(os.path.join(results_dir, f"scatter_{mode}.png"), dpi=400, transparent=True)
    # Show the plot
    plt.show()


def bland_altman_plot(results_dir, test_c, density=False):
    fig, ax, true, pred = fig_ax_true_pred(results_dir)

    # Calculate data for Bland-Altman plot
    mean = np.mean([true, pred], axis=0)
    diff = pred - true  # Difference between true and pred

    # mean_diff = np.mean(diff)  # mean difference
    # sd = np.std(diff, axis=0)  # std of the difference
    # upper_limit = mean_diff + 1.96 * sd
    # lower_limit = mean_diff - 1.96 * sd

    median_diff = np.median(diff)
    upper_limit_perc = np.percentile(diff, 97.5)
    lower_limit_perc = np.percentile(diff, 2.5)

    # # Test if differences are normally distributed
    # p = lilliefors(diff)[1]
    # if p < 0.05:
    #     raise ValueError(f"p = {p} Differences are not normally distributed! Limits of agreement are not valid!")

    if density:
        # Color is density
        mode = "density"
        palette = "viridis"
        if os.path.isfile(os.path.join(results_dir, "bland_altman_density.npy")):
            mean, diff, test_c = np.load(os.path.join(results_dir, "bland_altman_density.npy"))
        else:
            # Create data for density graph
            xy = np.vstack([mean, diff])
            z = gaussian_kde(xy)
            z2 = z.evaluate(xy)
            idx = z2.argsort()
            mean, diff, density = mean[idx], diff[idx], z2[idx]
            test_c = density
            np.save(os.path.join(results_dir, f"bland_altman_{mode}.npy"), np.array([mean, diff, density]))
    else:
        # Color per patient
        mode = "patient"
        palette = "Spectral_r"

    ax.scatter(mean, diff, c=test_c, cmap=palette, edgecolor="none", s=12)
    # ax.hlines(mean_diff, 20, 180, color='gray', linestyle='-', linewidth=0.7)
    # ax.hlines(upper_limit, 20, 180, color='gray', linestyle=':', linewidth=1)
    # ax.hlines(lower_limit, 20, 180, color='gray', linestyle=':', linewidth=1)
    ax.hlines(median_diff, 20, 180, color='gray', linestyle='-', linewidth=0.7)
    ax.hlines(upper_limit_perc, 20, 180, color='gray', linestyle=':', linewidth=1)
    ax.hlines(lower_limit_perc, 20, 180, color='gray', linestyle=':', linewidth=1)

    if os.path.split(results_dir)[0].split('_')[1] == 'finetune':
        if os.path.split(results_dir)[1] == 'FloTrac-PAC':
            ax.set_xlabel("(SV$_{FloTrac}$ + SV$_{PAC}$)/2 (mL)")
            ax.set_ylabel("SV$_{FloTrac}$ - SV$_{PAC}$ (mL)")
        else:
            ax.set_xlabel("(SV$_{DL}$ + SV$_{PAC}$)/2 (mL)")
            ax.set_ylabel("SV$_{DL}$ - SV$_{PAC}$ (mL)")
    elif os.path.split(results_dir)[0].split('_')[1] == 'pretrain':
        ax.set_xlabel("(SV$_{DL}$ + SV$_{FloTrac}$)/2 (mL)")
        ax.set_ylabel("SV$_{DL}$ - SV$_{FloTrac}$ (mL)")
    else:
        raise ValueError("Unknown stage")

    ax.set_xlim(20, 180)
    ax.set_ylim(-75, 75)

    # add limits of agreement and mean difference as text
    bbox = {'facecolor': 'w', 'alpha': 0.7, 'linestyle': ''}
    # ax.text(178, 62, '+ SD 1.96: {:.3f}'.format(upper_limit), fontsize=10,
    #         horizontalalignment='right', bbox=bbox)
    # ax.text(178, int(mean_diff) - 8, 'mean diff:\n{:.3f}'.format(mean_diff), fontsize=10,
    #         horizontalalignment='right', bbox=bbox)
    # ax.text(178, -62, '- SD 1.96: {:.3f}'.format(lower_limit), fontsize=10,
    #         horizontalalignment='right', bbox=bbox)
    ax.text(178, 62, r"97.5$^{th}$ percentile: " f"{upper_limit_perc:.3f}", fontsize=10,
            horizontalalignment='right', bbox=bbox)
    ax.text(178, int(median_diff) - 8, 'median diff:\n{:.3f}'.format(median_diff), fontsize=10,
            horizontalalignment='right', bbox=bbox)
    ax.text(178, -62, r"2.5$^{th}$ percentile: " f"{lower_limit_perc:.3f}", fontsize=10,
            horizontalalignment='right', bbox=bbox)

    # Save the figure
    plt.savefig(os.path.join(results_dir, f"bland_altman_{mode}.png"), dpi=400, transparent=True)
    # Show the plot
    plt.show()


def four_quadrant_plot(results_dir, test_c):
    fig, ax, true, pred = fig_ax_true_pred(results_dir)

    pred_diff = []
    true_diff = []
    color_diff = []
    for patient in np.unique(test_c):
        # Loop over the patients
        pat_true = true[test_c == patient]
        pat_pred = pred[test_c == patient]
        for i in range(len(pat_pred) - 1):
            # Calculate the relative percentage change in SV between two consecutive measurements for pred and true
            true_diff.append((pat_true[i + 1] - pat_true[i])/pat_true[i] * 100)
            pred_diff.append((pat_pred[i + 1] - pat_pred[i])/pat_pred[i] * 100)
            color_diff.append(patient)

    ax.scatter(true_diff, pred_diff, c=color_diff, cmap="Spectral", edgecolor="none", s=12, alpha=0.5)
    ax.vlines(0, -50, 50, color="gray", linestyle="--", linewidth=1)
    ax.hlines(0, -50, 50, color="gray", linestyle="--", linewidth=1)
    # Add exclusion zone 10% mark
    ex = 10
    exclusion_zone = plt.Rectangle((-ex, -ex), ex*2, ex*2, edgecolor=(1, 0, 0, 1), linestyle="--", linewidth=1,
                                   fill=True, facecolor=(1, 0, 0, 0.3))
    ax.add_patch(exclusion_zone)

    if os.path.split(results_dir)[0].split('_')[1] == 'finetune':
        ax.set_xlabel("ΔSV$_{PAC}$ (%)")
    elif os.path.split(results_dir)[0].split('_')[1] == 'pretrain':
        ax.set_xlabel("ΔSV$_{FloTrac}$ (%)")
    else:
        raise ValueError("Unknown stage")
    if os.path.split(results_dir)[1] == 'FloTrac-PAC':
        ax.set_ylabel("ΔSV$_{FloTrac}$ (%)")
    else:
        ax.set_ylabel("ΔSV$_{DL}$ (%)")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)

    # Divide the data into three categories: agreement, disagreement, and exclusion zone, and calculate the
    # conventional concordance rate (CCR)
    excluded = [(x, y) for x, y in zip(true_diff, pred_diff) if ((abs(x) <= ex) and (abs(y) <= ex))]
    q1 = [(x, y) for x, y in zip(true_diff, pred_diff) if (x < -ex and y >= 0) or (x < 0 and y > ex)]
    q2 = [(x, y) for x, y in zip(true_diff, pred_diff) if (x > ex and y >= 0) or (x >= 0 and y > ex)]
    q3 = [(x, y) for x, y in zip(true_diff, pred_diff) if (x < -ex and y < 0) or (x < 0 and y < -ex)]
    q4 = [(x, y) for x, y in zip(true_diff, pred_diff) if (x > ex and y < 0) or (x >= 0 and y < -ex)]
    agreement = q2 + q3
    disagreement = q1 + q4
    if len(excluded) + len(agreement) + len(disagreement) != len(true_diff):
        raise ValueError("Data points are not correctly categorized")
    ccr = len(agreement) / (len(agreement) + len(disagreement)) * 100

    # Annotate the plot with the concordance rate and exclusion zone
    bbox = {'facecolor': 'w', 'alpha': 0.7, 'linestyle': ''}
    perc_included = (len(agreement) + len(disagreement)) / len(true_diff) * 100
    ax.text(47, -40, f"Concordance rate={ccr:.1f}% \n(exclusion zone={ex}%)\n(% included: {perc_included:.1f}%)",
            fontsize=10, horizontalalignment='right', bbox=bbox)

    # Save the figure
    plt.savefig(os.path.join(results_dir, f"four_quadrant.png"), dpi=400, transparent=True)
    # Show the plot
    plt.show()
