# -*- coding: utf-8 -*-
"""STEP 6 - How far does the surrogate's skill reach? R2 versus spatial block size, and skill versus distance to the nearest training point.
Run from the folder that contains Training_data.xlsx (D:\\aban):   python step6_block_size_curve.py [Training_data.xlsx]
Uses the same predictors and XGBoost settings as step 4. Outputs go to step6_out/."""
import sys, os, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
try:
    import xgboost as xgb; HAVE_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor; HAVE_XGB = False
    print("xgboost missing -> HistGradientBoosting used (results NOT final)")
SEED = 42; OUT = 'step6_out'; os.makedirs(OUT, exist_ok=True)
BLOCK_SIZES = [250, 500, 1000, 2500, 5000]          # metres
BINS = [0, 100, 250, 500, 1000, 2000, np.inf]       # distance to nearest training point (m)
PARAMS = dict(n_estimators=1000, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8)
def make():
    if HAVE_XGB: return xgb.XGBRegressor(objective='reg:squarederror', random_state=SEED, n_jobs=-1, verbosity=0, **PARAMS)
    return HistGradientBoostingRegressor(max_depth=6, learning_rate=0.1, max_iter=400, random_state=SEED)

raw = pd.read_excel(sys.argv[1] if len(sys.argv) > 1 else 'Training_data.xlsx')
df = raw.drop_duplicates(['x', 'y']).reset_index(drop=True)
FEAT = [c for c in df.columns if c not in ('x', 'y', 'topsis_score', 'cost_class', 'in_city')]
X = df[FEAT]; y = df['topsis_score'].values; xy = df[['x', 'y']].values
print(f"unique rows {len(df)}; features {len(FEAT)}")
var_all = float(np.var(y))

def run(splits, label):
    pred = np.full(len(df), np.nan); dist = np.full(len(df), np.nan); fold_r2 = []
    for a, b in splits:
        imp = SimpleImputer(strategy='median').fit(X.iloc[a]); m = make(); m.fit(imp.transform(X.iloc[a]), y[a])
        pred[b] = m.predict(imp.transform(X.iloc[b])); fold_r2.append(float(r2_score(y[b], pred[b])))
        dist[b] = cKDTree(xy[a]).query(xy[b])[0]
    pooled = float(r2_score(y, pred))
    print(f"{label:>18}: fold mean R2 {np.mean(fold_r2):7.3f} +/- {np.std(fold_r2):.3f} | pooled R2 {pooled:7.3f} | median dist to training {np.median(dist):7.0f} m")
    return dict(label=label, fold_mean=float(np.mean(fold_r2)), fold_sd=float(np.std(fold_r2)), folds=fold_r2, pooled=pooled,
                median_dist=float(np.median(dist))), pred, dist

rows, binned = [], []
r, pred, dist = run(KFold(5, shuffle=True, random_state=SEED).split(X), 'random')
r['block_m'] = 0; rows.append(r)
for B in BLOCK_SIZES:
    g = pd.factorize((df.x // B).astype(int).astype(str) + '_' + (df.y // B).astype(int).astype(str))[0]
    r, pred, dist = run(GroupKFold(5).split(X, y, g), f'block {B} m')
    r['block_m'] = B; r['n_blocks'] = int(g.max() + 1); rows.append(r)
    cat = pd.cut(dist, BINS, right=False)
    for iv, idx in pd.Series(np.arange(len(df))).groupby(cat):
        if len(idx) < 30: continue
        mse = float(np.mean((y[idx] - pred[idx]) ** 2))
        binned.append(dict(block_m=B, dist_lo=float(iv.left), dist_bin=str(iv), n=len(idx), RMSE=float(np.sqrt(mse)), skill=1 - mse / var_all))
res = pd.DataFrame(rows); bn = pd.DataFrame(binned)
res.drop(columns='folds').to_csv(f'{OUT}/block_size_results.csv', index=False); bn.to_csv(f'{OUT}/skill_by_distance.csv', index=False)
json.dump(rows, open(f'{OUT}/block_size_results.json', 'w'), indent=1)
print('\nSkill (1 - MSE/Var(y)) by distance to the nearest training point:'); print(bn.pivot(index=['dist_lo','dist_bin'], columns='block_m', values='skill').round(3).droplevel(0).to_string())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
bm = res[res.block_m > 0]
ax[0].errorbar(bm.block_m, bm.fold_mean, yerr=bm.fold_sd, fmt='o-', capsize=3, label='block CV (mean ± SD of folds)')
ax[0].plot(bm.block_m, bm.pooled, 's--', label='block CV (pooled)')
ax[0].axhline(float(res.loc[res.block_m == 0, 'fold_mean'].iloc[0]), color='C2', ls=':', label='random CV')
ax[0].axhline(0, color='k', lw=.8); ax[0].set_xscale('log'); ax[0].set_xlabel('Block size (m)'); ax[0].set_ylabel('R²'); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title('(a)', loc='left')
for B in BLOCK_SIZES:
    s = bn[bn.block_m == B]; ax[1].plot(range(len(s)), s.skill.values, 'o-', label=f'{B} m blocks')
labs = [str(i) for i in bn[bn.block_m == BLOCK_SIZES[-1]].dist_bin] if len(bn) else []
ax[1].axhline(0, color='k', lw=.8); ax[1].set_xlabel('Distance to nearest training point (bin, m)'); ax[1].set_ylabel('Skill = 1 − MSE / Var(index)')
ax[1].legend(frameon=False, fontsize=8); ax[1].set_title('(b)', loc='left')
if labs: ax[1].set_xticks(range(len(labs))); ax[1].set_xticklabels(labs, rotation=30, fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/block_size_curve.png', dpi=250); print(f"\nSaved results to {OUT}/")
