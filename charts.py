"""Static charts for the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pipeline import RESULTS, TENORS

BLUE, ORANGE, AQUA, RED, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#ec4647", "#191919", "#666666", "#e6e6e6"
LABELS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "savefig.dpi": 150,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name)
    plt.close(fig)


def slope_history(quarterly):
    slope = quarterly["DGS10"] - quarterly["DGS2"]
    dates = slope.index.to_timestamp(how="end")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(dates, slope, color=BLUE, lw=2)
    ax.fill_between(dates, slope, 0, where=slope < 0, color=RED, alpha=0.35, interpolate=True, label="Inverted (10Y below 2Y)")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(title="Treasury slope, 10Y minus 2Y, quarter-end", ylabel="Percentage points")
    ax.legend(frameon=False)
    save(fig, "slope_history.png")


def pca_loadings(quarterly):
    pca = PCA(3).fit(StandardScaler().fit_transform(quarterly[TENORS]))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for vec, share, name, color in zip(pca.components_, pca.explained_variance_ratio_, ["Level", "Slope", "Curvature"], [BLUE, ORANGE, AQUA]):
        ax.plot(LABELS, vec * np.sign(vec[-1]), color=color, lw=2, marker="o", ms=7, label=f"{name} ({share:.2%} of variance)")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(title="Three PCA factors describe almost all curve movement", ylabel="Loading")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "pca_loadings.png")


def accuracy(direction):
    d = direction.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = [MUTED if "baseline" in name else BLUE for name in d.index]
    ax.hlines(d.index, d.ci_low, d.ci_high, color=colors, lw=2)
    ax.scatter(d.accuracy, d.index, color=colors, s=70, zorder=3)
    for y, r in enumerate(d.itertuples()):
        ax.text(r.accuracy, y + 0.2, f"{r.accuracy:.0%}", ha="center", va="bottom")
    ax.axvline(0.5, color=INK, lw=1, ls="--")
    ax.set_ylim(-0.6, len(d) - 0.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set(title="Slope-direction accuracy with 95% intervals (dashed line: coin flip)")
    save(fig, "direction_accuracy.png")


def rmse_heatmap(ratio):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    values = ratio.to_numpy()
    reach = max(abs(values - 1).max(), 0.05)
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])
    ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(1, 1 - reach, 1 + reach), aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=INK)
    ax.set_xticks(range(len(LABELS) + 1), LABELS + ["10Y-2Y"])
    ax.set_yticks(range(len(ratio)), ratio.index)
    ax.grid(False)
    ax.set_title("RMSE relative to a no-change forecast (below 1.00 is better)")
    save(fig, "rmse_vs_no_change.png")


def draw_all(quarterly, direction, ratio):
    slope_history(quarterly)
    pca_loadings(quarterly)
    accuracy(direction)
    rmse_heatmap(ratio)
