# Theorem 5.2 experiments (`thm:full_data_comparison`)

Code for the numerical validation of Theorem 5.2 (MDS stability under an estimated
distance matrix). All Nyström estimates use the repo's own
`research/nystrom.py` (`nystrom_completion`, `nystrom_completion_rank`).

| Script | What it does | Output (in `outputs/`) |
|---|---|---|
| `thm52_synthetic_experiment.py` | Synthetic spectra `λ_i = exp(-β i)`, N = 500, d ∈ {2, 5, 10}, β ∈ {0.5,…,2.0}, δ ∈ {30, 50, 70}%, 20 draws → 1,260 runs. `D_est = nystrom_completion(D, col_idx)`, spectral norm (p = ∞). | `thm_synth_paper.csv` |
| `thm52_make_figs.py` | Paper figures from the CSV above: eigenvalue decay and hypothesis ratio / actual-vs-bound. | `fig_thm52_eigs.{pdf,png}`, `fig_thm52_synthetic.{pdf,png}` |
| `thm52_organc_experiment.py` | Real data: pre-computed 2000×2000 OrganCMNIST W₂² matrix, d = 10, `nystrom_completion_rank`, Frobenius norm (p = 2). | `theorem52_results.csv`, `theorem52_fig{1,2,3}_*.png` |

## Running

From the repo root:

```bash
python research/theorem5_2/thm52_synthetic_experiment.py   # ~10 s
python research/theorem5_2/thm52_make_figs.py
ORGANC_D_PATH=/path/to/Wass_distance_medmnist_organc_2000points.npy \
  python research/theorem5_2/thm52_organc_experiment.py
```

The OrganCMNIST distance matrix is not in the repo (32 MB). By default the script
looks for it three levels above this folder (`CapstoneProject/`).

## Note on reproducibility

`outputs/thm_synth_paper.csv` is the CSV the paper's tables and figure were built from.
Re-running `thm52_synthetic_experiment.py` with numpy 2.4.3 / scipy 1.17.1 on macOS
gives the same d = 2 counts (180 runs satisfy the hypothesis) but **0** instead of 54
for d = 5: the Nyström Gram error is about 2× larger, because `np.linalg.pinv` of the
ill-conditioned sampled block `U` is sensitive to the BLAS/LAPACK build. The bound
still holds in all 1,260 runs.
