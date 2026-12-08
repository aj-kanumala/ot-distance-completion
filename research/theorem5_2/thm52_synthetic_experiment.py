"""
Synthetic validation of Theorem (thm:full_data_comparison), spectral norm (p = infinity).
D is built from a prescribed Gram spectrum: B = Qc diag(lam) Qc^T with Qc an orthonormal basis of 1-perp
(so B1 = 0 exactly and B(D) = B), D_ij = B_ii + B_jj - 2 B_ij.
Exponential spectrum lam_i = exp(-beta i); hypothesis threshold beta* = ln 4.
D_est = nystrom_completion(D, col_idx)  (standard Nystrom, no rank truncation).
"""
import sys, numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'outputs'); os.makedirs(OUT_DIR, exist_ok=True)

from scipy.sparse.linalg import eigsh
sys.path.insert(0, os.path.dirname(HERE))  # ot-ccs-utils/research
from nystrom import nystrom_completion

N, TRIALS = 500, 20
DS     = [2, 5, 10]
BETAS  = [0.5, 0.8, 1.1, 1.3, 1.5, 1.8, 2.0]
DELTAS = [0.3, 0.5, 0.7]
C = 2*(1+np.sqrt(2))
rng = np.random.default_rng(2026)

def Bof(M):
    B = -0.5*(M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()); return 0.5*(B+B.T)

rows = []
for beta in BETAS:
    lam = np.exp(-beta*np.arange(1, N))
    for t in range(TRIALS):
        G = rng.standard_normal((N, N-1)); G -= G.mean(0, keepdims=True)
        Q, _ = np.linalg.qr(G)
        B = (Q*lam) @ Q.T; dB = np.diag(B)
        D = dB[:, None] + dB[None, :] - 2*B; np.fill_diagonal(D, 0)
        assert np.linalg.norm(Bof(D) - B, 2) < 1e-12
        for delta in DELTAS:
            m = round(delta*N); col = rng.choice(N, m, replace=False)
            Be = Bof(nystrom_completion(D, col))
            gram = float(abs(eigsh(Be - B, k=1, which='LM', tol=1e-10, return_eigenvectors=False)[0]))
            w, U = eigsh(Be, k=max(DS), which='LA', tol=1e-12); o = np.argsort(w)[::-1]; w, U = w[o], U[:, o]
            for d in DS:
                ld, tail = lam[d-1], lam[d]
                lhs = gram + tail; rhs = C/np.sqrt(ld)*lhs
                Y = (Q[:, :d]*np.sqrt(lam[:d])).T
                if w[d-1] > 0:
                    Z = (U[:, :d]*np.sqrt(w[:d])).T
                    a, _, bt = np.linalg.svd(Z @ Y.T); proc = float(np.linalg.norm(Z - (a@bt)@Y, 2))
                else: proc = np.nan
                rows.append(dict(beta=beta, trial=t, delta=delta, d=d, gram=gram, lam_d=ld, tail=tail,
                                 ratio_exact=tail/(ld/4), ratio_nys=lhs/(ld/4), hyp_nys=bool(lhs <= ld/4),
                                 hyp_exact=bool(tail <= ld/4), proc=proc, bound=rhs))
    print('beta', beta, 'done', flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'thm_synth_paper.csv'), index=False)
print('DONE')
