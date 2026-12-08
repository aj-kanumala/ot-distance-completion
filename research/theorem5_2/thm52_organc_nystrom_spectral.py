"""
Theorem 5.2 (thm:full_data_comparison) on real data: OrganCMNIST, spectral norm (p = infinity).
This is the experiment behind the paper's "Real data" paragraph.

D      = pre-computed 2000x2000 OrganCMNIST W2^2 matrix (loaded, not recomputed)
D_est  = nystrom_completion(D, col_idx)   (standard Nystrom from research/nystrom.py, no rank truncation)

Part 1 (full D, D_est = D): hypothesis reduces to max_{k>d}|lam_k| <= lam_d/4. Reports the gap ratios
        lam_{d+1}/lam_d for d <= 50 and the smallest LHS/RHS over all d.
Part 2 (Nystrom): d in {2,5,10,20,50}, delta in {5,10,20,30,50,70,90}%, 10 column draws -> 350 runs.
        Hypothesis: ||B(D_est)-B(D)||_2 + max_{k>d}|lam_k| <= lam_d/4
        Bound:      min_Q ||Z - QY||_2 <= 2(1+sqrt2)/sqrt(lam_d) * (same LHS)
"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'outputs'); os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, os.path.dirname(HERE))  # ot-ccs-utils/research
from nystrom import nystrom_completion

D_PATH = os.environ.get('ORGANC_D_PATH',
                        os.path.join(HERE, '..', '..', 'data', 'Wass_distance_medmnist_organc_2000points.npy'))
DS     = [2, 5, 10, 20, 50]
DELTAS = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
TRIALS = 10
C      = 2 * (1 + np.sqrt(2))
rng    = np.random.default_rng(2026)


def Bof(M):
    """B(M) = -1/2 H M H, symmetrised."""
    B = -0.5 * (M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean())
    return 0.5 * (B + B.T)


def procrustes_spectral(Z, Y):
    """min_{Q in O(d)} ||Z - QY||_2 with Q from the orthogonal Procrustes (SVD) solution; Z, Y are d x N."""
    a, _, bt = np.linalg.svd(Z @ Y.T)
    return float(np.linalg.norm(Z - (a @ bt) @ Y, 2))


# ── Full D ───────────────────────────────────────────────────────────────────
D = np.load(D_PATH); N = D.shape[0]
assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
B = Bof(D)
lam, V = np.linalg.eigh(B); o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
# tail(d) = max_{k>d} |lam_k|  (lam sorted decreasing, so check both ends)
tail = np.array([max(abs(lam[d]), abs(lam[-1])) for d in range(1, N)])  # index d-1 -> d
lhs_rhs_full = tail / (lam[:N - 1] / 4)
lhs_rhs_full[lam[:N - 1] <= 0] = np.inf
# d = N-1 is the trivial full-dimensional embedding (tail = the zero eigenvalue of B(D) on the 1-vector): skip it
lhs_rhs_full[N - 2] = np.inf
print(f'N = {N}, lam_1 = {lam[0]:.4f}, smallest eigenvalue = {lam[-1]:.2e}')
gap = lam[1:51] / lam[:50]
print(f'full D: min gap ratio lam_(d+1)/lam_d over d<=50 = {gap.min():.3f} (d = {gap.argmin() + 1})')
print(f'full D: min LHS/RHS over d <= N-2 = {lhs_rhs_full.min():.2f} (d = {lhs_rhs_full.argmin() + 1})'
      f' -> hypothesis holds for {int((lhs_rhs_full <= 1).sum())} values of d')
pd.DataFrame(dict(d=np.arange(1, 51), lam_d=lam[:50], lam_d1=lam[1:51], gap_ratio=gap,
                  tail=tail[:50], lhs_over_rhs=lhs_rhs_full[:50])).to_csv(
    os.path.join(OUT_DIR, 'thm52_organc_fullD.csv'), index=False)

# ── Nystrom runs ─────────────────────────────────────────────────────────────
rows = []
for delta in DELTAS:
    m = round(delta * N)
    for t in range(TRIALS):
        col = rng.choice(N, m, replace=False)
        Be = Bof(nystrom_completion(D, col))
        gram = float(abs(eigsh(Be - B, k=1, which='LM', tol=1e-10, return_eigenvectors=False)[0]))
        w, U = eigsh(Be, k=max(DS), which='LA', tol=1e-12); o = np.argsort(w)[::-1]; w, U = w[o], U[:, o]
        for d in DS:
            ld = lam[d - 1]; lhs = gram + tail[d - 1]
            Y = (V[:, :d] * np.sqrt(lam[:d])).T
            if w[d - 1] > 0:
                Z = (U[:, :d] * np.sqrt(w[:d])).T; proc = procrustes_spectral(Z, Y)
            else:
                proc = np.nan
            rows.append(dict(delta=delta, trial=t, num_cols=m, d=d, lam_d=ld, tail=tail[d - 1], gram=gram,
                             lhs=lhs, hyp=bool(lhs <= ld / 4), proc=proc, bound=C / np.sqrt(ld) * lhs))
    print(f'delta = {delta:.2f} done', flush=True)

df = pd.DataFrame(rows); df['ratio'] = df.proc / df.bound
df.to_csv(os.path.join(OUT_DIR, 'thm52_organc_nystrom.csv'), index=False)
print(f'\nruns: {len(df)}, Z defined in {int(df.proc.notna().sum())}')
print(f'hypothesis holds: {int(df.hyp.sum())}/{len(df)}')
print(f'bound holds:      {int((df.proc <= df.bound).sum())}/{len(df)}')
print(f'actual/bound:     {df.ratio.min():.4f} .. {df.ratio.max():.4f}')
print('\nmean actual / mean bound:')
print(df.groupby(['d', 'delta']).agg(proc=('proc', 'mean'), bound=('bound', 'mean')).unstack('delta')
      .round(3).to_string())

# ── Figure: actual vs bound, and tightness ratio ─────────────────────────────
cols = plt.cm.viridis(np.linspace(0, 0.9, len(DS)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for d, c in zip(DS, cols):
    g = df[df.d == d].groupby('delta').agg(p=('proc', 'mean'), lo=('proc', 'min'), hi=('proc', 'max'),
                                           b=('bound', 'mean'), r=('ratio', 'mean'))
    x = 100 * g.index
    ax[0].plot(x, g.p, 'o-', color=c, label=f'd={d} actual'); ax[0].fill_between(x, g.lo, g.hi, color=c, alpha=.15)
    ax[0].plot(x, g.b, '--', color=c, label=f'd={d} bound')
    ax[1].plot(x, g.r, 'o-', color=c, label=f'd={d}')
ax[0].set(yscale='log', xlabel=r'sampling ratio $\delta$ (% of columns)', ylabel='spectral-norm distance',
          title='OrganCMNIST + Nyström: actual (solid) vs bound (dashed)')
ax[1].set(yscale='log', xlabel=r'sampling ratio $\delta$ (%)', ylabel='actual / bound', title='Tightness ratio')
for a in ax: a.grid(alpha=.3, which='both'); a.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig_thm52_organc_nystrom.png'), dpi=200)
