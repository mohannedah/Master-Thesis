"""
Experiment 01: classical Isomap baseline on the Swiss roll.

Embeds the same Swiss roll with classical MDS twice, once from Euclidean
distances and once from Isomap geodesic distances, then repeats the Isomap
embedding for several neighbourhood sizes K. Figures go to
results/01_isomap_baseline/.

Run from the project root:
    python experiments/01_isomap_baseline/run.py
"""
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from sneodesic.data import generate_swissroll_data_set
from sneodesic.distances import EuclideanDistance, IsoMapDistance
from sneodesic.embedding import ClassicalMDS
from sneodesic.point_info import Point

# Parameters
N_POINTS = 1000
NOISE = 0.05
SEED = 0
K_MAIN = 10
K_VALUES = (5, 10, 20, 30)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "01_isomap_baseline"

# One-hue light-to-dark ramp for the roll's position t (a continuous value).
POSITION_CMAP = LinearSegmentedColormap.from_list(
    "position", ["#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def scatter_embedding(ax, Y, t, title):
    ax.scatter(Y[:, 0], Y[:, 1], c=t, cmap=POSITION_CMAP, s=8, linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#c8c8c8")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, t = generate_swissroll_data_set(N_POINTS, NOISE, random_state=SEED)
    points = [Point(x) for x in X]

    euclid_distances = EuclideanDistance(points).compute()
    Y_euclid = ClassicalMDS(euclid_distances).compute()

    print(f"Swiss roll: N={N_POINTS}, noise={NOISE}, seed={SEED}")
    print(f"{'K':>4} {'time (s)':>9} {'connected':>10} {'inf pairs':>10} {'negative eigenvalue share':>26}")
    embeddings = {}
    for k in K_VALUES:
        start = time.perf_counter()
        geodesic = IsoMapDistance(points, k=k).compute()
        elapsed = time.perf_counter() - start

        inf_pairs = int(np.isinf(geodesic).sum())
        if inf_pairs:
            embeddings[k] = None
            print(f"{k:>4} {elapsed:>9.2f} {'no':>10} {inf_pairs:>10} {'-':>26}")
            continue

        cmds = ClassicalMDS(geodesic)
        embeddings[k] = cmds.compute()
        # How far the geodesic distances are from being Euclidean (Section 4)
        negative_share = -cmds.eigenvalues[cmds.eigenvalues < 0].sum() / np.abs(cmds.eigenvalues).sum()
        print(f"{k:>4} {elapsed:>9.2f} {'yes':>10} {inf_pairs:>10} {negative_share:>26.1%}")

    # Figure 1: the data, Euclidean + CMDS, Isomap + CMDS
    fig = plt.figure(figsize=(13, 4.2))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap=POSITION_CMAP, s=6, linewidths=0)
    ax.set_title("Swiss roll (3-D data)", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    scatter_embedding(fig.add_subplot(1, 3, 2), Y_euclid, t, "Euclidean distances + CMDS")
    if embeddings[K_MAIN] is not None:
        scatter_embedding(fig.add_subplot(1, 3, 3), embeddings[K_MAIN], t,
                          f"Isomap distances (K = {K_MAIN}) + CMDS")
    colorbar = fig.colorbar(plt.cm.ScalarMappable(cmap=POSITION_CMAP, norm=plt.Normalize(t.min(), t.max())),
                            ax=fig.axes, shrink=0.8, pad=0.04)
    colorbar.set_label("position t along the roll")
    fig.savefig(RESULTS_DIR / "euclidean_vs_isomap.png", dpi=150, bbox_inches="tight")

    # Figure 2: Isomap embeddings for each K
    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(3.4 * len(K_VALUES), 3.6))
    for ax, k in zip(axes, K_VALUES):
        if embeddings[k] is None:
            ax.text(0.5, 0.5, "graph disconnected", ha="center", va="center", transform=ax.transAxes, color="#555555")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"K = {k}", fontsize=10)
        else:
            scatter_embedding(ax, embeddings[k], t, f"K = {k}")
    fig.suptitle("Isomap + CMDS for different neighbourhood sizes K", fontsize=11)
    fig.savefig(RESULTS_DIR / "isomap_k_sweep.png", dpi=150, bbox_inches="tight")

    print(f"Figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
