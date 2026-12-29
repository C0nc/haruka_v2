#!/usr/bin/env python3
"""Fig. 6l: the 132 treated nodules on z-PC1 x z-PC2, coloured by the s-specific Itgb6+ treatment effect.
  z-PC1, z-PC2      PCA of the section-centred nodule mean z (bench_kras_xenium/nodule_te/name_bad_te_z.py)
  s-specific TE     real Itgb6+ TE minus the mean of the 3 shuffled-s null TEs (bad_te_background.py -> bad_te_nodules.csv)
  marker            Itgb6+-dominant nodule (> 50% of its tumour cells are Itgb6+) vs other tumour nodule
Nodules: tumour cells, 25 um radius graph per section, connected components with >= 50 cells.
"""
import os as _os, pathlib as _pl
_HR = _os.environ.get('HARUKA_ROOT') or str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'notebooks' / 'repro.py').exists()))
import os, sys, warnings
for v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
sys.path.insert(0, f'{_HR}/figures_paper'); import paperstyle as ps
ps.setup(); MM = ps.MM
HERE = Path(__file__).resolve().parent; DAT = HERE / 'data'; NT = Path(_HR) / 'bench_kras_xenium/nodule_te'
CZ, CS, GREY = ps.LATENT['z'], ps.LATENT['s'], ps.NEUTRAL['mid']
F2 = np.load(NT / 'name_zPC2_fig.npz', allow_pickle=True)
N = pd.read_csv(NT / 'bad_te_nodules.csv')

# ---- observed Itgb6+ share per nodule (same nodule order as name_bad_te_z.py: sections sorted, components in label order)
DAT.mkdir(exist_ok=True); cache = DAT / 'zpc2_check_nodules.csv'
if not cache.exists():
    import anndata as ad
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import radius_neighbors_graph
    a = ad.read_h5ad(f'{_HR}/data/mouselung_kras_xenium_clean_noC3.h5ad', backed='r'); o = a.obs
    ct = o.celltype.astype(str).to_numpy(); sl = o.slice_id.astype(str).to_numpy()
    treated = (o.condition_label.astype(str) == 'KRASi_treated').to_numpy()
    xy = np.c_[o.x_centroid.to_numpy(float), o.y_centroid.to_numpy(float)]
    tum = np.isin(ct, ['Tumor_EMT', 'Tumor_epithelial', 'Tumor_epithelial_Itgb6'])
    rows = []
    for s_ in np.unique(sl):
        q = np.flatnonzero((sl == s_) & tum); _, lab = connected_components(radius_neighbors_graph(xy[q], 25.0, mode='connectivity'), directed=False)
        for l in np.flatnonzero(np.bincount(lab) >= 50):
            i = q[lab == l]; rows.append(dict(section=s_, treated=bool(treated[i[0]]), n=len(i), itgb6=np.mean(ct[i] == 'Tumor_epithelial_Itgb6')))
    pd.DataFrame(rows).to_csv(cache, index=False)
C = pd.read_csv(cache)
Ct, Cc = C[C.treated].reset_index(drop=True), C[~C.treated].reset_index(drop=True)
assert (Ct.section.to_numpy() == F2['treated_section']).all() and (Ct.n.to_numpy() == N.n.to_numpy()).all()
assert (Cc.section.to_numpy() == F2['control_section']).all()
zt, zc = F2['treated_score'], F2['control_score']
assert spearmanr(zt, N.zPC2).statistic ** 2 > 0.999

st = Ct.section.to_numpy()
null = N[['null0', 'null1', 'null2']].mean(1).to_numpy(); spec = N.te.to_numpy() - null

# ---- z-PC1 x z-PC2 of the 132 treated nodules, coloured by the s-specific Itgb6+ TE (real - mean of 3 shuffled-s nulls)
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
fig, ax = plt.subplots(figsize=(60 * MM, 48 * MM))
lim = np.percentile(np.abs(spec), 95)
dom = Ct.itgb6.to_numpy() > 0.5; cmap = LinearSegmentedColormap.from_list('div', ps.DIVERGING); nrm = TwoSlopeNorm(0, -lim, lim)
for mk, sel, nm in [('o', dom, 'Itgb6+-dominant nodule'), ('^', ~dom, 'other tumour nodule')]:
    im = ax.scatter(N.zPC1[sel], zt[sel], c=np.clip(spec[sel], -lim, lim), cmap=cmap, norm=nrm, marker=mk, s=12 if mk == 'o' else 15,
                    edgecolors=ps.INK, lw=0.25, label=nm)
ax.legend(fontsize=5.6, loc='lower left', handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
for h in ax.get_legend().legend_handles: h.set_facecolor(ps.NEUTRAL['light'])
ax.axhline(0, color=ps.NEUTRAL['mid'], lw=0.4, zorder=0); ax.axvline(0, color=ps.NEUTRAL['mid'], lw=0.4, zorder=0)
ax.set_xlabel('z-PC1'); ax.set_ylabel('z-PC2')
ax.set_title(f'treated nodules (n = {len(zt)}, 4 sections)', pad=2)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.ax.tick_params(labelsize=5.8); cb.outline.set_linewidth(0.4)
cb.set_label('s-specific Δ Itgb6+ share\n(real − shuffled-s TE)', fontsize=5.8)
print('rho(spec, zPC1) pooled', round(spearmanr(N.zPC1, spec).statistic, 2), '| rho(spec, zPC2) pooled', round(spearmanr(zt, spec).statistic, 2))
ps.panel_label(ax, 'l', x=-0.22); fig.tight_layout(); ps.save(fig, HERE / 'kr_ed_zpc1_zpc2_te'); plt.close(fig)
print('wrote', HERE / 'kr_ed_zpc1_zpc2_te.svg')
