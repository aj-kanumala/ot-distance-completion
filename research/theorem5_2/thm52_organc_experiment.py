"""
Experiment: Testing Theorem 5.2 (thm:full_data_comparison) from the paper.

Theorem 5.2 states:
  Let D be a symmetric distance matrix, B(D) = V Λ V^T with λ_d > 0.
  Let Y = Λ_d^{1/2} V_d^T (d-dim MDS embedding from D).
  Let D_est be a symmetric estimated distance matrix.

  If  ‖B(D_est) - B(D)‖_{S_p} + (Σ_{k>d} |λ_k|^p)^{1/p} ≤ λ_d / 4,

  then D_est admits a d-dimensional MDS embedding Z satisfying:
      min_{Q ∈ O(d)} ‖Z - QY‖_{S_p}
          ≤ (2(1+√2) / √λ_d) * (‖B(D_est) - B(D)‖_{S_p} + (Σ_{k>d} |λ_k|^p)^{1/p})

We use p=2 (Schatten-2 / Frobenius norm) throughout.
D is the pre-computed 2000×2000 OrganCMNIST Wasserstein² distance matrix.
D_est is produced by nystrom_completion_rank (Algorithm 2 in the paper).
"""

import sys, time, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from scipy.sparse.linalg import eigsh

warnings.filterwarnings('ignore')

# ── Import nystrom_completion_rank from the repo ──────────────────────────────
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'outputs'); os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, os.path.dirname(HERE))  # ot-ccs-utils/research
# Pre-computed 2000x2000 OrganCMNIST W2^2 matrix in ot-ccs-utils/data/; override with ORGANC_D_PATH
D_PATH = os.environ.get('ORGANC_D_PATH', os.path.join(HERE, '..', '..', 'data', 'Wass_distance_medmnist_organc_2000points.npy'))
from nystrom import nystrom_completion_rank

# ─────────────────────────────────────────────────────────────────────────────
#  Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def double_center(M):
    """B(M) = -½ H M H, H = I - (1/N)11^T"""
    row_mean = M.mean(axis=1, keepdims=True)
    col_mean = M.mean(axis=0, keepdims=True)
    grand_mean = M.mean()
    return -0.5 * (M - row_mean - col_mean + grand_mean)


def mds_embed_from_eig(eigenvalues, eigenvectors, d):
    """
    Given sorted (descending) eigenvalues/vectors of B(D),
    return Y = Λ_d^{1/2} V_d^T ∈ R^{d×N}
    """
    Lambda_d = np.sqrt(np.maximum(eigenvalues[:d], 0))
    Y = (eigenvectors[:, :d] * Lambda_d[np.newaxis, :]).T   # d×N
    return Y


def procrustes_frobenius(Z, Y):
    """
    min_{Q ∈ O(d)} ‖Z - Q Y‖_F

    Z, Y: d×N matrices.
    Optimal Q = U V^T where Z Y^T = U diag(s) V^T.
    Returns the minimised Frobenius distance.
    """
    M = Z @ Y.T                           # d×d
    U, s, Vt = np.linalg.svd(M)
    Q_star = U @ Vt                       # d×d orthogonal
    diff = Z - Q_star @ Y                 # d×N
    return np.linalg.norm(diff, 'fro')


def mds_embed_matrix(D_est, d):
    """Compute d-dim MDS embedding Z from a distance matrix D_est using partial eigsh."""
    B_est = double_center(D_est)
    # Compute only top d eigenvalues (sufficient for MDS embedding)
    eigenvalues, eigenvectors = eigsh(B_est, k=d, which='LM', tol=1e-5)
    # eigsh returns ascending order → reverse
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    return mds_embed_from_eig(eigenvalues, eigenvectors, d), eigenvalues


# ─────────────────────────────────────────────────────────────────────────────
#  Load D and compute spectral quantities that depend only on D
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("  Theorem 5.2 Verification Experiment")
print("=" * 70)

print("\n[1/4] Loading distance matrix D ...")
D = np.load(D_PATH)
N = D.shape[0]
print(f"      D shape: {D.shape}, dtype: {D.dtype}")
print(f"      D symmetric: {np.allclose(D, D.T, atol=1e-6)}")
print(f"      D zero diagonal: {np.allclose(np.diag(D), 0, atol=1e-6)}")

print("\n[2/4] Computing B(D) and its spectral decomposition ...")
t0 = time.time()
B_D = double_center(D)
print(f"      double-centering done ({time.time()-t0:.1f}s)")

# Embedding dimension
d = 10

# Get top d+50 eigenvalues via ARPACK (fast partial eig)
t0 = time.time()
k_eigs = min(d + 100, N - 2)
lam_top, vecs_top = eigsh(B_D, k=k_eigs, which='LM', tol=1e-6)
# eigsh returns ascending order → reverse
idx = np.argsort(lam_top)[::-1]
lam_top = lam_top[idx]
vecs_top = vecs_top[:, idx]
print(f"      eigsh (top {k_eigs} eigs) done ({time.time()-t0:.1f}s)")

lam_d = lam_top[d - 1]
print(f"\n      Embedding dimension d = {d}")
print(f"      Top {d} eigenvalues: {np.round(lam_top[:d], 3)}")
print(f"      λ_d = {lam_d:.4f}")
print(f"      λ_{{d+1}} = {lam_top[d]:.4f}   (spectral gap = {lam_d - lam_top[d]:.4f})")

# MDS embedding Y from D
Y = mds_embed_from_eig(lam_top, vecs_top, d)   # d×N

# MDS tail  ‖B - B_d‖_F  (Schatten-2 of residual)
# = sqrt( ‖B‖_F^2 - Σ_{k=1}^d λ_k^2 )
t0 = time.time()
B_fro_sq = np.linalg.norm(B_D, 'fro') ** 2
print(f"\n      ‖B‖_F computed ({time.time()-t0:.1f}s)")
mds_tail = np.sqrt(max(0.0, B_fro_sq - np.sum(lam_top[:d] ** 2)))
print(f"      MDS tail ‖B - B_d‖_F = {mds_tail:.4f}")
print(f"      λ_d/4 = {lam_d/4:.4f}")

C_BOUND = 2.0 * (1.0 + np.sqrt(2.0))   # 2(1+√2) ≈ 4.828

# ─────────────────────────────────────────────────────────────────────────────
#  Experiment grid: vary (delta, r)
# ─────────────────────────────────────────────────────────────────────────────

delta_values = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
r_values = [5, 10, 20]

print("\n[3/4] Running Nyström experiments ...")
print(f"      Grid: {len(delta_values)} deltas × {len(r_values)} ranks = {len(delta_values)*len(r_values)} runs\n")

rng = np.random.default_rng(42)
results = []

for r in r_values:
    for delta in delta_values:
        num_cols = max(r + 2, round(delta * N))
        col_idx = rng.choice(N, num_cols, replace=False)

        t0 = time.time()
        D_est = nystrom_completion_rank(D, col_idx, r)
        nys_time = time.time() - t0

        # ── Gram-matrix discrepancy ‖B(D_est) - B(D)‖_F ──────────────────
        B_D_est = double_center(D_est)
        gram_err = np.linalg.norm(B_D_est - B_D, 'fro')

        # ── Theorem hypothesis check ───────────────────────────────────────
        hyp_lhs = gram_err + mds_tail
        hyp_satisfied = bool(hyp_lhs <= lam_d / 4)

        # ── Theorem bound (RHS) ────────────────────────────────────────────
        rhs = (C_BOUND / np.sqrt(lam_d)) * hyp_lhs

        # ── Actual Procrustes distance (LHS) ──────────────────────────────
        t0 = time.time()
        (Z, lam_est) = mds_embed_matrix(D_est, d)
        eig_time = time.time() - t0

        proc_dist = procrustes_frobenius(Z, Y)
        bound_holds = bool(proc_dist <= rhs)
        ratio = proc_dist / rhs if rhs > 0 else np.nan

        results.append({
            'r':            r,
            'delta':        delta,
            'num_cols':     num_cols,
            'sample_pct':   100 * num_cols / N,
            'gram_err':     gram_err,
            'mds_tail':     mds_tail,
            'hyp_lhs':      hyp_lhs,
            'lam_d_4':      lam_d / 4,
            'hyp_satisfied': hyp_satisfied,
            'proc_dist':    proc_dist,
            'rhs':          rhs,
            'bound_holds':  bound_holds,
            'ratio':        ratio,
            'nys_time':     nys_time,
        })

        print(f"  r={r:3d}  δ={delta:.2f}  cols={num_cols:4d} ({100*num_cols/N:.1f}%)  "
              f"gram_err={gram_err:8.3f}  proc={proc_dist:8.3f}  "
              f"rhs={rhs:8.3f}  holds={str(bound_holds):5s}  ratio={ratio:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
#  Save results
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
df = pd.DataFrame(results)
df.to_csv(os.path.join(OUT_DIR, 'theorem52_results.csv'), index=False)
print(f"\n      Results saved to theorem52_results.csv")

# Summary
n_total = len(df)
n_holds = df['bound_holds'].sum()
n_hyp   = df['hyp_satisfied'].sum()
print(f"\n[Summary]")
print(f"  Bound holds: {n_holds}/{n_total} ({100*n_holds/n_total:.0f}%)")
print(f"  Hypothesis satisfied: {n_hyp}/{n_total}")
print(f"  Mean ratio (actual/bound): {df['ratio'].mean():.4f}")
print(f"  Min  ratio: {df['ratio'].min():.4f}")
print(f"  Max  ratio: {df['ratio'].max():.4f}")

# ─────────────────────────────────────────────────────────────────────────────
#  Figures
# ─────────────────────────────────────────────────────────────────────────────

print("\n[4/4] Generating figures ...")

COLORS = {5: '#2196F3', 10: '#4CAF50', 20: '#FF5722'}
LINESTYLES = {5: '-o', 10: '-s', 20: '-^'}

# ── Figure 1: Actual vs Theoretical bound ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Theorem 5.2 Verification — OrganCMNIST ($N=2000$, $d=10$, $p=2$)",
             fontsize=13, fontweight='bold')

ax = axes[0]
for r in r_values:
    sub = df[df['r'] == r].sort_values('sample_pct')
    ax.semilogy(sub['sample_pct'], sub['proc_dist'],
                LINESTYLES[r], color=COLORS[r], linewidth=2, markersize=7,
                label=f'Actual  $r={r}$')
    ax.semilogy(sub['sample_pct'], sub['rhs'],
                '--', color=COLORS[r], linewidth=1.5, alpha=0.7,
                label=f'Bound   $r={r}$')

ax.axvline(x=100 * mds_tail / (mds_tail + lam_d/4 - mds_tail), color='grey',
           linestyle=':', linewidth=1, alpha=0.5)
ax.set_xlabel('Sampling fraction (% columns)', fontsize=11)
ax.set_ylabel('Frobenius distance  (log scale)', fontsize=11)
ax.set_title('Procrustes distance: Actual  vs  Upper Bound', fontsize=11)
ax.legend(fontsize=8, ncol=2, loc='upper right')
ax.grid(True, which='both', alpha=0.3)

# ── Figure 2: Ratio = actual / bound ─────────────────────────────────────────
ax = axes[1]
for r in r_values:
    sub = df[df['r'] == r].sort_values('sample_pct')
    ax.plot(sub['sample_pct'], sub['ratio'],
            LINESTYLES[r], color=COLORS[r], linewidth=2, markersize=7,
            label=f'$r={r}$')

ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, label='Ratio = 1 (bound tight)')
ax.set_xlabel('Sampling fraction (% columns)', fontsize=11)
ax.set_ylabel('Ratio  (actual / bound)', fontsize=11)
ax.set_title('Tightness of Theorem 5.2 bound', fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'theorem52_fig1_bound_verification.png'), dpi=150, bbox_inches='tight')
plt.close()
print("      Saved theorem52_fig1_bound_verification.png")


# ── Figure 2: Gram-matrix error vs Procrustes distance ───────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Spectral Error Decomposition — Theorem 5.2",
             fontsize=13, fontweight='bold')

ax = axes[0]
for r in r_values:
    sub = df[df['r'] == r].sort_values('sample_pct')
    ax.semilogy(sub['sample_pct'], sub['gram_err'],
                LINESTYLES[r], color=COLORS[r], linewidth=2, markersize=7,
                label=f'$\\|B(D_{{est}})-B(D)\\|_F$  $r={r}$')

ax.axhline(y=float(mds_tail), color='black', linestyle='-.', linewidth=2,
           label=f'MDS tail $\\|B-B_d\\|_F$ = {mds_tail:.2f}')
ax.axhline(y=float(lam_d / 4), color='purple', linestyle=':', linewidth=2,
           label=f'$\\lambda_d/4$ = {lam_d/4:.2f}')
ax.set_xlabel('Sampling fraction (% columns)', fontsize=11)
ax.set_ylabel('Schatten-2 norm (log scale)', fontsize=11)
ax.set_title('Gram-matrix discrepancy vs MDS tail', fontsize=11)
ax.legend(fontsize=8)
ax.grid(True, which='both', alpha=0.3)

ax = axes[1]
# Hypothesis region shading
for r in r_values:
    sub = df[df['r'] == r].sort_values('sample_pct')
    ax.plot(sub['sample_pct'], sub['hyp_lhs'],
            LINESTYLES[r], color=COLORS[r], linewidth=2, markersize=7,
            label=f'$r={r}$')

ax.axhline(y=float(lam_d / 4), color='red', linestyle='--', linewidth=2,
           label=f'Threshold $\\lambda_d/4 = {lam_d/4:.2f}$')
ax.fill_between(df['sample_pct'].unique(), 0, float(lam_d / 4),
                alpha=0.08, color='green', label='Hypothesis satisfied region')
ax.set_xlabel('Sampling fraction (% columns)', fontsize=11)
ax.set_ylabel('$\\|B(D_{est})-B(D)\\|_F + \\|B-B_d\\|_F$', fontsize=11)
ax.set_title('Theorem 5.2 hypothesis: LHS $\\leq \\lambda_d/4$', fontsize=11)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'theorem52_fig2_spectral_errors.png'), dpi=150, bbox_inches='tight')
plt.close()
print("      Saved theorem52_fig2_spectral_errors.png")


# ── Figure 3: Heatmap of ratio across (r, delta) ─────────────────────────────
import seaborn
seaborn.set_theme(style='white')

pivot_ratio = df.pivot_table(index='r', columns='delta', values='ratio')
pivot_holds = df.pivot_table(index='r', columns='delta', values='bound_holds')

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
fig.suptitle("Theorem 5.2 — Heatmaps over $(r, \\delta)$ Grid", fontsize=13, fontweight='bold')

# Ratio heatmap
seaborn.heatmap(pivot_ratio, ax=axes[0], annot=True, fmt='.3f', cmap='YlOrRd_r',
                vmin=0, vmax=1.0, linewidths=0.5, cbar_kws={'label': 'Ratio (actual/bound)'})
axes[0].set_title('Tightness ratio (lower = looser bound)', fontsize=11)
axes[0].set_xlabel('Column fraction $\\delta$', fontsize=10)
axes[0].set_ylabel('Rank $r$', fontsize=10)

# Bound holds heatmap
seaborn.heatmap(pivot_holds.astype(float), ax=axes[1], annot=True, fmt='.0f',
                cmap='RdYlGn', vmin=0, vmax=1, linewidths=0.5,
                cbar_kws={'label': 'Bound holds (1=yes, 0=no)'})
axes[1].set_title('Theorem bound satisfied? (1=yes)', fontsize=11)
axes[1].set_xlabel('Column fraction $\\delta$', fontsize=10)
axes[1].set_ylabel('Rank $r$', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'theorem52_fig3_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("      Saved theorem52_fig3_heatmap.png")

print("\n[Done]  All figures saved.")
print(f"\nFinal summary table:")
print(df[['r', 'delta', 'sample_pct', 'gram_err', 'proc_dist', 'rhs',
          'bound_holds', 'ratio', 'hyp_satisfied']].to_string(index=False))
