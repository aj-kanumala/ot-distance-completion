# Theorem 5.2 experiments (`thm:full_data_comparison`)

Code for the numerical validation of Theorem 5.2 (MDS stability under an estimated
distance matrix). All Nyström estimates use the repo's own
`research/nystrom.py` (`nystrom_completion`, `nystrom_completion_rank`).

| Script | Paper | What it does | Output (in `outputs/`) |
|---|---|---|---|
| `thm52_synthetic_experiment.py` | Tables `tab:thm_counts`, `tab:thm_hyp_runs` | Synthetic spectra `λ_i = exp(-β i)`, N = 500, d ∈ {2, 5, 10}, β ∈ {0.5,…,2.0}, δ ∈ {30, 50, 70}%, 20 draws → 1,260 runs. `nystrom_completion`, spectral norm. | `thm_synth_paper.csv` |
| `thm52_make_figs.py` | Fig. `fig:thm_synthetic` | Figures from the CSV above. | `fig_thm52_eigs.*`, `fig_thm52_synthetic.*` |
| `thm52_organc_nystrom_spectral.py` | "Real data" paragraph | OrganCMNIST (N = 2000). Full-D check of the hypothesis for every d, then `nystrom_completion` with d ∈ {2, 5, 10, 20, 50}, δ ∈ {5, 10, 20, 30, 50, 70, 90}%, 10 draws → 350 runs. Spectral norm. | `thm52_organc_fullD.csv`, `thm52_organc_nystrom.csv`, `fig_thm52_organc_nystrom.png` |
| `thm52_organc_experiment.py` | earlier version, not in paper | OrganCMNIST, d = 10, `nystrom_completion_rank`, Frobenius norm (p = 2). | `theorem52_results.csv`, `theorem52_fig{1,2,3}_*.png` |

## Running

From the repo root:

```bash
python research/theorem5_2/thm52_synthetic_experiment.py      # ~10 s
python research/theorem5_2/thm52_make_figs.py
python research/theorem5_2/thm52_organc_nystrom_spectral.py   # ~25 s
```

The OrganCMNIST matrix `Wass_distance_medmnist_organc_2000points.npy` is not in the repo
(32 MB). By default the OrganC scripts look for it three levels above this folder
(`CapstoneProject/`); set `ORGANC_D_PATH` to point elsewhere.

## Results of `thm52_organc_nystrom_spectral.py` (seed 2026)

- Full D: smallest gap ratio λ_{d+1}/λ_d for d ≤ 50 is 0.520 (d = 4); the hypothesis
  LHS/RHS is ≥ 2.08 for every d ≤ N−2 (d = N−1 is the trivial full-dimensional embedding).
- Nyström: hypothesis holds in 0/350 runs, bound holds in 350/350,
  actual/bound between 0.02% and 10.3%. The paper says 0.03%–8%; that run's column-draw
  seed was not recorded, so the extremes differ slightly.

## Reproducibility of the synthetic d = 5 counts

`outputs/thm_synth_paper.csv` is the CSV the paper's tables and figure were built from.
Re-running `thm52_synthetic_experiment.py` (numpy 2.4.3 / scipy 1.17.1, macOS) gives the
same d = 2 counts (180 runs satisfy the hypothesis) but **0 instead of 54** for d = 5.
The bound still holds in all 1,260 runs.

Cause: for these spectra D is numerically low-rank, so the sampled block `U = D[I, I]` has
condition number ~1e19 and `np.linalg.pinv(U)` inside `nystrom_completion` is driven by
round-off. The resulting Gram error ‖B(D_est) − B(D)‖₂ (~1e-5 to 1e-4) depends on the
BLAS/LAPACK build. For d = 5 the hypothesis margin λ₅/4 − λ₆ is only 1.5e-5 (β = 1.5) and
1.1e-5 (β = 1.8), the same size as that error, so whether d = 5 runs pass is decided by
round-off. For d = 2 the margin is ~1e-3, far above the Gram error, and the count is stable.
