# 01 — Isomap baseline

Classical Isomap rebuilt from the project's own parts, on the Swiss roll:

1. Euclidean distances → classical MDS
2. Isomap geodesic distances (K-NN graph + Floyd–Warshall with ordinary addition) → classical MDS
3. Step 2 repeated for K ∈ {5, 10, 20, 30}

Parameters are at the top of `run.py` (N = 1000, noise = 0.05, seed = 0).

```bash
python experiments/01_isomap_baseline/run.py
```

Outputs (not tracked by git) in `results/01_isomap_baseline/`:

- `euclidean_vs_isomap.png` — the data, Euclidean + CMDS, Isomap (K = 10) + CMDS
- `isomap_k_sweep.png` — Isomap + CMDS for each K

The script also prints, for each K, how long the geodesic distances took, whether the graph is connected, and the share of negative eigenvalues in classical MDS (how far the geodesic distances are from being Euclidean).
