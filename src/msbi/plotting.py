"""Consistent figure style for notebooks and reports."""
import matplotlib.pyplot as plt

PROFILE_COLORS = {"S1": "C0", "S2": "C1", "S3": "C2", "S4": "C3", "S5": "C4", "D1": "C5", "D3": "C6", "A1": "0.5"}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "legend.frameon": False,
    })
