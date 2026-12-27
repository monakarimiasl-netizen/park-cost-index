# -*- coding: utf-8 -*-
"""STEP 2 - TOPSIS cost index (replaces the park_cost_assessment scripts; the curly-quote duplicate is dropped).
Reads output/decision_matrix.csv + critic_weights.xlsx.  Writes output/cost.xlsx (x, y, topsis_score, cost_class, criteria, in_city)
Fixes: no duplicated rows; city mask; ideal solutions from in-city points only; seeded repeated weight-noise test;
       tie-aware Spearman; no 'top-100 among ties'; alternative-score sensitivity; correct colour map."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata
from fardis_common import *
dm = pd.read_csv(os.path.join(OUTPUT_FOLDER,'decision_matrix.csv'))
w = pd.read_excel(os.path.join(OUTPUT_FOLDER,'critic_weights.xlsx'))['CRITIC_Weight'].to_numpy(float); w/=w.sum()
ins = dm.in_city.values; M = dm.loc[ins,CRITERIA].to_numpy(float)
c = topsis(M,w)
dm['topsis_score']=np.nan; dm.loc[ins,'topsis_score']=c
dm['cost_class']=dm['topsis_score'].apply(lambda v: classify_cost(v) if np.isfinite(v) else 'outside_city')
print(dm.loc[ins,'cost_class'].value_counts(normalize=True).mul(100).round(1)); print('distinct closeness values:', pd.Series(c).round(8).nunique())
rng=np.random.default_rng(SEED); res={}
# 1) repeated 5% weight noise (200 draws)
sp=[];ch=[]
for _ in range(200):
    wn=np.clip(w*(1+rng.normal(0,.05,3)),1e-6,None); wn/=wn.sum(); cn=topsis(M,wn)
    sp.append(spearmanr(rankdata(c),rankdata(cn))[0]); ch.append(np.mean(np.abs(cn-c)/(c+1e-12)))
res['weight_noise_5pct_spearman_mean']=float(np.mean(sp)); res['weight_noise_5pct_spearman_min']=float(np.min(sp)); res['weight_noise_mean_rel_change']=float(np.mean(ch))
# 2) criterion exclusion
for i,n in enumerate(['landuse','population','landvalue']):
    wx=w.copy(); wx[i]=0; wx/=wx.sum(); cx=topsis(M,wx)
    res[f'without_{n}_spearman']=float(spearmanr(rankdata(c),rankdata(cx))[0]); res[f'without_{n}_class_change_pct']=float(np.mean([classify_cost(a)!=classify_cost(b) for a,b in zip(c,cx)])*100)
# 3) +-10% weight perturbation (each criterion up/down, renormalised)
for i,n in enumerate(['landuse','population','landvalue']):
    for s in (0.9,1.1):
        wx=w.copy(); wx[i]*=s; wx/=wx.sum(); res[f'w_{n}_x{s}_spearman']=float(spearmanr(rankdata(c),rankdata(topsis(M,wx)))[0])
# 4) alternative monotone scores (land value monotone 1..4 -> 2,4,6,8 reversed etc.)
alt=dm.loc[ins].copy(); alt['landvalue_cost']=alt['landvalue_new'].round().map({1:2,2:4,3:6,4:8}).fillna(5)
res['alt_monotone_landvalue_spearman']=float(spearmanr(rankdata(c),rankdata(topsis(alt[CRITERIA].to_numpy(float),w)))[0])
import json; json.dump(res,open(os.path.join(OUTPUT_FOLDER,'topsis_sensitivity.json'),'w'),indent=1); print(json.dumps(res,indent=1))
dm[['x','y','topsis_score','cost_class','landuse_cost','population_cost','landvalue_cost','in_city']].to_excel(os.path.join(OUTPUT_FOLDER,'cost.xlsx'),index=False)
col={'very_low_cost':'darkgreen','low_cost':'lightgreen','medium_cost':'yellow','high_cost':'orange','very_high_cost':'red'}
fig,ax=plt.subplots(figsize=(10,8)); d=dm[ins]
for k,v in col.items(): s=d[d.cost_class==k]; ax.scatter(s.x,s.y,s=1,c=v,label=k)
ax.set_aspect('equal'); ax.legend(markerscale=8); plt.savefig(os.path.join(OUTPUT_FOLDER,'cost_map.png'),dpi=300,bbox_inches='tight')
print("saved cost.xlsx  -> copy it to", DATA_FOLDER, "for step 3")
