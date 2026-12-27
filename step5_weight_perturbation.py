# -*- coding: utf-8 -*-
"""STEP 5 - the missing +-10% CRITIC-weight perturbation + retraining analysis (section 2.8 of the paper).
Needs output/decision_matrix.csv, output/critic_weights.xlsx (step 1) and Training_data.xlsx (step 3). Run in D:\\aban or pass paths."""
import sys, json, warnings; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd, os
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, KFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
try:
    import xgboost as xgb; mk=lambda: xgb.XGBRegressor(objective='reg:squarederror',n_estimators=1000,learning_rate=.1,max_depth=6,subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=-1,verbosity=0)
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor as H; mk=lambda: H(max_depth=6,learning_rate=.1,max_iter=400,random_state=42); print('xgboost missing: fallback model')
DM=sys.argv[1] if len(sys.argv)>1 else r"D:\mehr\output\decision_matrix.csv"; WF=sys.argv[2] if len(sys.argv)>2 else r"D:\mehr\output\critic_weights.xlsx"; TD=sys.argv[3] if len(sys.argv)>3 else 'Training_data.xlsx'
dm=pd.read_csv(DM); dm=dm[dm.in_city]; w=pd.read_excel(WF)['CRITIC_Weight'].to_numpy(float)
tr=pd.read_excel(TD).drop_duplicates(['x','y']); tr=tr.merge(dm[['x','y','landuse_cost','population_cost','landvalue_cost']].drop_duplicates(['x','y']),on=['x','y'],how='inner')
C=['landuse_cost','population_cost','landvalue_cost']
def topsis(M,w):
    V=M/np.sqrt((M**2).sum(0))*w; db=np.linalg.norm(V-V.min(0),axis=1); dw=np.linalg.norm(V-V.max(0),axis=1); return dw/(db+dw+1e-12)
FEAT=[c for c in tr.columns if c not in ('x','y','topsis_score','cost_class','in_city')+tuple(C)]
X=tr[FEAT]; grp=pd.factorize((tr.x//2500).astype(int).astype(str)+'_'+(tr.y//2500).astype(int).astype(str))[0]; M=tr[C].to_numpy(float)
def run(wv):
    yv=topsis(M,wv); out={}
    for tag,sp,g in (('random',KFold(5,shuffle=True,random_state=42),None),('block',GroupKFold(5),grp)):
        sc=[];imps=[]
        for a,b in sp.split(X,yv,g):
            imp=SimpleImputer(strategy='median').fit(X.iloc[a]); m=mk().fit(imp.transform(X.iloc[a]),yv[a]); sc.append(r2_score(yv[b],m.predict(imp.transform(X.iloc[b]))))
        out[tag]=float(np.mean(sc))
    m=mk().fit(SimpleImputer(strategy='median').fit_transform(X),yv); out['importance']=getattr(m,'feature_importances_',np.zeros(len(FEAT))).tolist(); return out
base=run(w); rows=[]
for i,n in enumerate(['landuse','population','landvalue']):
    for s in (0.9,1.1):
        wv=w.copy(); wv[i]*=s; wv/=wv.sum(); r=run(wv)
        rows.append(dict(criterion=n,factor=s,R2_random=r['random'],R2_block=r['block'],dR2_random_pct=100*(r['random']-base['random'])/base['random'],importance_rank_spearman=float(spearmanr(base['importance'],r['importance'])[0])))
res=pd.DataFrame(rows); print('baseline',base['random'],base['block']); print(res.round(4).to_string()); res.to_csv('weight_perturbation_results.csv',index=False)
