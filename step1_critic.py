# -*- coding: utf-8 -*-
"""STEP 1 - CRITIC weights (replaces CRITIC.py).
Fixes: (a) weights are computed on the SAME cost-score matrix that TOPSIS uses, for all in-city grid points
       (not on 150 random points with different scores); (b) correct CRITIC formula (no fill_diagonal);
       (c) seeded stability tests + alternative scalings + bootstrap CI.
Run:  python step1_critic.py        Output: output/critic_weights.xlsx, output/decision_matrix.parquet|csv"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from fardis_common import *
print("Building grid and criteria ..."); g = build_grid_table()
print(f"grid points: {len(g)}  in city: {int(g.in_city.sum())}  outside: {int((~g.in_city).sum())}  'unknown' land use inside city: {(g.loc[g.in_city,'landuse_type']=='unknown').mean():.1%}")
cols = ['x','y','landuse_type','landvalue_new','pop_dist']+CRITERIA+['in_city']
g[cols].to_csv(os.path.join(OUTPUT_FOLDER,'decision_matrix.csv'), index=False)
M = g.loc[g.in_city, CRITERIA].to_numpy(float)
w = critic_weights(M)
names = ['Land Use','Population Access','Land Value']
pd.DataFrame({'Criterion':names,'CRITIC_Weight':w,'Percentage':[f"{x*100:.2f}%" for x in w]}).to_excel(os.path.join(OUTPUT_FOLDER,'critic_weights.xlsx'),index=False)
print("CRITIC weights:", dict(zip(names, w.round(4))))
corr = pd.DataFrame(M,columns=names).corr(); print(corr.round(3)); corr.to_csv(os.path.join(OUTPUT_FOLDER,'critic_correlation.csv'))
# stability tests (seeded)
rng = np.random.default_rng(SEED); rows=[]
for sc in ('minmax','zscore','sum'): rows.append((f'scaling={sc}', *critic_weights(M,sc)))
B = np.array([critic_weights(M[rng.integers(0,len(M),len(M))]) for _ in range(200)])
lo,hi = np.percentile(B,[2.5,97.5],axis=0)
for n,a,b,wt in zip(names,lo,hi,w): print(f"bootstrap 95% CI {n}: {a:.4f} - {b:.4f} (point {wt:.4f})")
pd.DataFrame(rows,columns=['test']+names).to_excel(os.path.join(OUTPUT_FOLDER,'critic_scaling_sensitivity.xlsx'),index=False)
pd.DataFrame({'criterion':names,'weight':w,'ci_low':lo,'ci_high':hi}).to_excel(os.path.join(OUTPUT_FOLDER,'critic_bootstrap_ci.xlsx'),index=False)
for r in rows: print(r[0], np.round(r[1:],4))
fig,ax=plt.subplots(figsize=(7,4)); ax.bar(names,w,yerr=[w-lo,hi-w],capsize=4,color=['#ff9999','#66b3ff','#99ff99']); ax.set_ylabel('CRITIC weight'); plt.savefig(os.path.join(OUTPUT_FOLDER,'critic_weights_chart.png'),dpi=300,bbox_inches='tight')
