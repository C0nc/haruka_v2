#!/usr/bin/env python3
"""KRASi-treated (condition-arm) cells only, with the Haruka results and the Fig. 6 nodule readouts saved in one h5ad.
Input : <fitted dir>/07_kras/mouselung_kras_xenium_clean_noC3_haruka_fitted.h5ad (all 920,681 cells, Haruka fit in obsm)
Output: <fitted dir>/07_kras/mouselung_kras_treated_haruka_fitted.h5ad (4 treated sections, JB_M0-M3)
Kept from the fitted file: X (normalised log1p), layers['counts'], obs, obsm (X_haruka_z / X_haruka_s, haruka_D_z0 =
D([z,0]), haruka_D_zs = D([z,s]), haruka_salient_shift = TE, haruka_null_shift_0-2 = TE from shuffled-s models, spatial,
X_scVI, X_umap), uns. obsp (kNN graph over all cells) is dropped.
Added obs columns (Fig. 6 definitions, bench_kras_xenium/define_biological_responder.py and nodule_te/*.py):
  MAPK_MPAS            MPAS per tumour cell (NaN for non-tumour cells)
  responder            tumour cell with MPAS below the control 25th percentile of its subtype
  nodule_id            '<section>_<k>' for tumour cells in a nodule (>= 50 tumour cells, 25 um graph), '' otherwise
  nodule_n_tumour      tumour cells in the nodule
  nodule_te_itgb6      nodule mean of the tumour Itgb6+ component of the TE
  nodule_te_itgb6_specific   real minus mean of the 3 shuffled-s TEs (the s-specific TE of Fig. 6L)
  nodule_zPC2          z-PC2 of the nodule (section-centred nodule mean z; + = larger s-specific TE)
  nodule_zPC2_tertile  high / mid / low within section (Fig. 6N-Q)
"""
import os as _os, pathlib as _pl
_HR = _os.environ.get('HARUKA_ROOT') or str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'notebooks' / 'repro.py').exists()))
import os, sys
for v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd, anndata as ad, json
from pathlib import Path
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import radius_neighbors_graph
FIT = Path(sys.argv[1] if len(sys.argv) > 1 else '/project/zhihuanglab/yancui/haruka_v2_fitted') / '07_kras'
H = Path(_HR); NT = H / 'bench_kras_xenium/nodule_te'
a = ad.read_h5ad(FIT / 'mouselung_kras_xenium_clean_noC3_haruka_fitted.h5ad')
o = a.obs; ct = o.celltype.astype(str).to_numpy(); sl = o.slice_id.astype(str).to_numpy()
treated = (o.condition_label.astype(str) == 'KRASi_treated').to_numpy()
TUMOR = ['Tumor_EMT', 'Tumor_epithelial', 'Tumor_epithelial_Itgb6']; tum = np.isin(ct, TUMOR)
xy = np.c_[o.x_centroid.to_numpy(float), o.y_centroid.to_numpy(float)]
# MPAS + responder
sig = pd.read_csv(H / 'bench_kras_xenium/biological_responder/all_tumor_signature_scores.csv.gz')
assert len(sig) == tum.sum() and (sig.ct.to_numpy() == ct[tum]).all()
mpas = np.full(len(ct), np.nan); mpas[tum] = sig.MAPK_MPAS.to_numpy()
p25 = {t: np.nanpercentile(mpas[tum & ~treated & (ct == t)], 25) for t in TUMOR}
resp = tum & (np.nan_to_num(mpas, nan=np.inf) < np.array([p25.get(c, -np.inf) for c in ct]))
# nodules (same construction and order as nodule_te/name_bad_te_z.py)
types = list(json.load(open(H / 'results_kras_te_null/mouselung_kras_xenium_clean_noC3/haruka_shared_full_niche_compgated_decoderbatch8_batchmode-decoder_only_seed0/meta.json'))['cell_type_categories'])
jI = types.index('Tumor_epithelial_Itgb6'); te = np.asarray(a.obsm['haruka_salient_shift'])[:, jI]
nul = np.mean([np.asarray(a.obsm[f'haruka_null_shift_{k}'])[:, jI] for k in range(3)], 0)
N = pd.read_csv(NT / 'bad_te_nodules.csv'); F2 = np.load(NT / 'name_zPC2_fig.npz', allow_pickle=True)
nid = np.full(len(ct), '', dtype=object); cols = {k: np.full(len(ct), np.nan) for k in ['nodule_n_tumour', 'nodule_te_itgb6', 'nodule_te_itgb6_specific', 'nodule_zPC2']}
tert = np.full(len(ct), '', dtype=object); k_tr = 0
for s_ in np.unique(sl[treated]):
    q = np.flatnonzero((sl == s_) & tum); _, lab = connected_components(radius_neighbors_graph(xy[q], 25.0, mode='connectivity'), directed=False)
    big = np.flatnonzero(np.bincount(lab) >= 50); zs = F2['treated_score'][k_tr:k_tr + len(big)]
    cut = np.quantile(zs, [1 / 3, 2 / 3])
    for j, l in enumerate(big):
        i = q[lab == l]; assert N.section[k_tr] == s_ and N.n[k_tr] == len(i)
        nid[i] = f'{s_}_{j}'; cols['nodule_n_tumour'][i] = len(i); cols['nodule_te_itgb6'][i] = te[i].mean()
        cols['nodule_te_itgb6_specific'][i] = te[i].mean() - nul[i].mean(); cols['nodule_zPC2'][i] = zs[j]
        tert[i] = 'high' if zs[j] >= cut[1] else ('low' if zs[j] <= cut[0] else 'mid'); k_tr += 1
assert k_tr == len(N)
a.obs['MAPK_MPAS'] = mpas; a.obs['responder'] = resp; a.obs['nodule_id'] = pd.Categorical(nid)
for k, v in cols.items(): a.obs[k] = v
a.obs['nodule_zPC2_tertile'] = pd.Categorical(tert)
b = a[treated].copy(); del b.obsp
for k in list(b.uns):
    if k in ('neighbors',): del b.uns[k]
b.uns['fig6_readouts'] = dict(note=__doc__, mpas_genes='Dusp4,Dusp6,Spry2,Spry4,Etv4,Etv5,Ccnd1,Epha2',
                             responder_threshold_control_p25={k: float(v) for k, v in p25.items()}, neighbour_types=np.array(types))
out = FIT / 'mouselung_kras_treated_haruka_fitted.h5ad'; b.write_h5ad(out, compression='gzip')
print(b); print('treated cells', b.n_obs, '| nodules', (b.obs.nodule_id != '').sum() and b.obs.nodule_id[b.obs.nodule_id != ''].nunique(), '| wrote', out)
