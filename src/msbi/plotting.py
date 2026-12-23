"""Consistent figure style for notebooks and reports."""
import matplotlib.pyplot as plt

PROFILE_COLORS = {"S1": "C0", "S2": "C1", "S3": "C2", "S4": "C3", "S5": "C4", "T1": "C5", "O1": "C6", "A1": "0.5"}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "legend.frameon": False,
    })


def plot_gamma2_grid(df, req130, req280, col="gamma2", profiles=("S1", "S2", "S3", "S4", "S5"),
                     fields=("gaussian", "lognormal"), summaries=("ps", "peaks", "l1"), ylim=(1e-4, 1e3)):
    """gamma^2 (or gamma^2_M with col='gamma2_M') against area for each field type (rows) and summary (columns),
    with 95% bootstrap bands and the 130 / 280 requirements."""
    fig, axs = plt.subplots(len(fields), len(summaries), figsize=(11, 3.2 * len(fields)), sharex=True, sharey=True, squeeze=False)
    for i, f in enumerate(fields):
        for j, s in enumerate(summaries):
            ax = axs[i, j]
            for p in profiles:
                g = df[(df.field == f) & (df.summary == s) & (df.profile == p)].sort_values("N")
                ax.plot(g.N, g[col], "o-", ms=3, color=PROFILE_COLORS[p], label=p)
                ax.fill_between(g.N, g[f"{col}_lo"], g[f"{col}_hi"], color=PROFILE_COLORS[p], alpha=0.2, lw=0)
            ax.axhline(req130, color="k", ls="--", lw=1)
            ax.axhline(req280, color="k", ls=":", lw=1)
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(*ylim)
            ax.set_title(f"{f}, {s}")
            if i == len(fields) - 1:
                ax.set_xlabel("N (pixels per side; L = 0.4 N)")
            if j == 0:
                ax.set_ylabel(col)
    axs[0, 0].legend(ncol=5, loc="lower left")
    axs[0, -1].text(0.98, 0.9, "130 (dashed), 280 (dotted)", transform=axs[0, -1].transAxes, ha="right", fontsize=8)
    fig.tight_layout()
    return fig
