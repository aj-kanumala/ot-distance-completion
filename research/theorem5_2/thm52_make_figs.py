import numpy as np, pandas as pd, matplotlib
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'outputs'); os.makedirs(OUT_DIR, exist_ok=True)

matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7,'axes.titlesize':8,
                     'pdf.fonttype':42,'font.family':'serif','mathtext.fontset':'cm'})
OUT=OUT_DIR+os.sep
bstar=np.log(4)
# ---------- Fig 1: synthetic eigenvalues (same construction as thm_synth_paper.py) ----------
N=500; rng=np.random.default_rng(2026)
def Bof(M):
    B=-0.5*(M-M.mean(1,keepdims=True)-M.mean(0,keepdims=True)+M.mean()); return 0.5*(B+B.T)
fig,ax=plt.subplots(figsize=(3.5,2.6)); K=22; k=np.arange(1,K+1)
for beta,c,lab in [(1.0,'#2e7d32',r'$\beta=1$'),(bstar,'#1f4e9c',r'$\beta=\ln 4$'),(2.0,'#c0392b',r'$\beta=2$')]:
    lam=np.exp(-beta*np.arange(1,N))
    G=rng.standard_normal((N,N-1)); G-=G.mean(0,keepdims=True); Q,_=np.linalg.qr(G)
    B=(Q*lam)@Q.T; dB=np.diag(B); D=dB[:,None]+dB[None,:]-2*B; np.fill_diagonal(D,0)
    w=np.sort(np.linalg.eigvalsh(Bof(D)))[::-1]
    ax.plot(k,lam[:K],'-',color=c,lw=1.3,alpha=.5)
    m=w[:K]>1e-14
    ax.plot(k[m],w[:K][m],'o',ms=3,color=c,label=lab+r' ($\lambda_{k+1}/\lambda_k=%.2f$)'%np.exp(-beta))
    print(beta,'max abs err',np.abs(w[:N-1]-lam).max())
ax.set_yscale('log'); ax.set_ylim(1e-15,1.5); ax.set_xlabel(r'index $k$'); ax.set_ylabel(r'eigenvalue $\lambda_k$ of $B(D)$')
ax.legend(loc='upper right'); ax.grid(alpha=.25,which='both'); plt.tight_layout()
plt.savefig(OUT+'fig_thm52_eigs.pdf'); plt.savefig(OUT+'fig_thm52_eigs.png',dpi=200); plt.close()
# ---------- Fig 2 ----------
d=pd.read_csv(os.path.join(OUT_DIR,'thm_synth_paper.csv')); s=d[d.delta==0.5]
col={2:'#1f4e9c',5:'#2e7d32',10:'#c0392b'}
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7)); a=ax[0]; xx=np.linspace(0.45,2.05,200)
a.plot(xx,4*np.exp(-xx),'k-',lw=1.6,label=r'exact $B(D_{\rm est})=B(D)$: $4e^{-\beta}$')
for kk,c in col.items():
    g=s[s.d==kk].groupby('beta').ratio_nys.mean(); a.plot(g.index,g.values,'o--',ms=3.5,lw=1,color=c,label=fr'Nyström, $d={kk}$')
a.axhline(1,color='gray',ls=':',lw=1); a.axvline(bstar,color='gray',ls='-.',lw=1)
a.text(bstar+0.02,0.05,r'$\beta^*=\ln 4$',fontsize=7,color='gray'); a.set_yscale('log'); a.set_ylim(0.03,3e5)
a.set_xlabel(r'decay rate $\beta$  ($\lambda_i=e^{-\beta i}$)'); a.set_ylabel(r'hypothesis LHS / ($\lambda_d/4$)')
a.set_title(r'(a) hypothesis holds when ratio $\leq 1$'); a.legend(loc='upper left'); a.grid(alpha=.25,which='both')
b=ax[1]; lo=5e-3; hi=60
b.plot([lo,hi],[lo,hi],'k-',lw=1,label='actual = bound')
for kk,c in col.items():
    t=d[d.d==kk]; f=t[~t.hyp_nys]; h=t[t.hyp_nys]
    b.scatter(f.bound,f.proc,s=6,facecolors='none',edgecolors=c,lw=.5,alpha=.35,zorder=2)
    if len(h): b.scatter(h.bound,h.proc,s=7,color=c,alpha=.9,lw=0,zorder=3)
    b.scatter([],[],s=10,color=c,label=fr'$d={kk}$')
b.scatter([],[],s=10,facecolors='none',edgecolors='gray',label='hypothesis fails (open)')
b.scatter([],[],s=10,color='gray',label='hypothesis holds (filled)')
b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(lo,hi); b.set_ylim(1e-9,3)
b.set_xlabel('bound (right-hand side of Thm.)'); b.set_ylabel('actual Procrustes error')
b.set_title('(b) actual vs bound, all 1,260 runs'); b.legend(loc='lower right',ncol=2,columnspacing=0.8,handletextpad=0.2); b.grid(alpha=.25,which='both')
plt.tight_layout(); plt.savefig(OUT+'fig_thm52_synthetic.pdf'); plt.savefig(OUT+'fig_thm52_synthetic.png',dpi=200)
