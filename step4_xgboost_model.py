# -*- coding: utf-8 -*-
"""STEP 4 - XGBoost surrogate with spatial validation (replaces the XGBoost/SHAP and sensitivity scripts).
Run from the folder that contains Training_data.xlsx (D:\\aban) or pass the path:  python step4_xgboost_model.py [Training_data.xlsx]
Fixes: duplicates removed; early stopping uses a separate validation set (test set never touched); spatial block hold-out and
block CV reported next to random ones; Moran's I of residuals; ablations; hyperparameter sensitivity on validation blocks only;
class labels use classify_cost (high closeness = LOW cost); SHAP in metres."""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
try:
    import xgboost as xgb; HAVE_XGB=True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor; HAVE_XGB=False; print("xgboost missing -> HistGradientBoosting used (results NOT final)")
try: import shap; HAVE_SHAP=True
except ImportError: HAVE_SHAP=False
SEED=42; BLOCK=2500; OUT='step4_out'; import os; os.makedirs(OUT,exist_ok=True)
PARAMS=dict(n_estimators=1000,learning_rate=0.1,max_depth=6,subsample=0.8,colsample_bytree=0.8)
def classify_cost(c): return ('very_low_cost' if c>=.8 else 'low_cost' if c>=.6 else 'medium_cost' if c>=.4 else 'high_cost' if c>=.2 else 'very_high_cost')
def make(early=False, **kw):
    p={**PARAMS,**kw}
    if HAVE_XGB: return xgb.XGBRegressor(objective='reg:squarederror',random_state=SEED,n_jobs=-1,verbosity=0,**({'early_stopping_rounds':50} if early else {}),**p)
    return HistGradientBoostingRegressor(max_depth=p['max_depth'],learning_rate=p['learning_rate'],max_iter=min(p['n_estimators'],400),random_state=SEED,**({'early_stopping':True,'validation_fraction':.15,'n_iter_no_change':50} if early else {'early_stopping':False}))
raw=pd.read_excel(sys.argv[1] if len(sys.argv)>1 else 'Training_data.xlsx'); n_raw=len(raw)
df=raw.drop_duplicates(['x','y']).reset_index(drop=True)
FEAT=[c for c in df.columns if c not in ('x','y','topsis_score','cost_class','in_city')]
X=df[FEAT]; y=df['topsis_score'].values; print(f"rows {n_raw} -> unique {len(df)}; features {len(FEAT)}; NaN cells {int(X.isna().sum().sum())}")
blocks=pd.factorize((df.x//BLOCK).astype(int).astype(str)+'_'+(df.y//BLOCK).astype(int).astype(str))[0]
res={'model':'XGBoost' if HAVE_XGB else 'HistGB fallback','n_unique':len(df),'features':FEAT}
def metrics(yt,yp): return dict(R2=r2_score(yt,yp),MAE=mean_absolute_error(yt,yp),RMSE=float(np.sqrt(mean_squared_error(yt,yp))))
def fit_eval(Xtr,ytr,Xva,yva,early=True,**kw):
    imp=SimpleImputer(strategy='median').fit(Xtr); m=make(early,**kw)
    if HAVE_XGB and early: m.fit(imp.transform(Xtr),ytr,eval_set=[(imp.transform(Xva),yva)],verbose=False)
    else: m.fit(imp.transform(Xtr),ytr)
    return imp,m
# ---- A. random 60/20/20 and B. block 60/20/20 (validation only for early stopping; test untouched) ----
def three_way(idx_split):
    tr,va,te=idx_split; imp,m=fit_eval(X.iloc[tr],y[tr],X.iloc[va],y[va]); p=m.predict(imp.transform(X.iloc[te]))
    return metrics(y[te],p),m,imp,te,p
rng=np.random.default_rng(SEED); idx=rng.permutation(len(df)); n=len(df)
res['random_holdout'],_,_,_,_=three_way((idx[:int(.6*n)],idx[int(.6*n):int(.8*n)],idx[int(.8*n):]))
ub=np.unique(blocks); rb=rng.permutation(ub); nb=len(ub)
bt=set(rb[:int(.6*nb)]); bv=set(rb[int(.6*nb):int(.8*nb)])
tr=np.where(np.isin(blocks,list(bt)))[0]; va=np.where(np.isin(blocks,list(bv)))[0]; te=np.where(~np.isin(blocks,list(bt|bv)))[0]
res['block_holdout'],model,imp,te_idx,pte=three_way((tr,va,te)); res['block_holdout']['n_train_val_test']=[len(tr),len(va),len(te)]
print('random hold-out',res['random_holdout']); print('block hold-out',res['block_holdout'])
# ---- C. 5-fold random and block CV (fixed n_estimators, no early stopping) ----
def cv(splitter,groups=None,cols=FEAT,**kw):
    sc=[]
    for a,b in splitter.split(X[cols],y,groups):
        imp,m=fit_eval(X.iloc[a][cols],y[a],None,None,early=False,**kw); sc.append(r2_score(y[b],m.predict(imp.transform(X.iloc[b][cols]))))
    return dict(mean=float(np.mean(sc)),sd=float(np.std(sc)),folds=[float(s) for s in sc])
res['cv_random']=cv(KFold(5,shuffle=True,random_state=SEED)); res['cv_block']=cv(GroupKFold(5),blocks); print('CV random',res['cv_random']['mean'],'CV block',res['cv_block']['mean'])
# ---- D. baselines under block CV ----
for name,mk in (('RandomForest',lambda:make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(300,min_samples_leaf=2,n_jobs=-1,random_state=SEED))),('LinearRegression',lambda:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearRegression()))):
    for tag,sp,g in (('random',KFold(5,shuffle=True,random_state=SEED),None),('block',GroupKFold(5),blocks)):
        sc=[r2_score(y[b],mk().fit(X.iloc[a],y[a]).predict(X.iloc[b])) for a,b in sp.split(X,y,g)]; res[f'{name}_cv_{tag}']=dict(mean=float(np.mean(sc)),sd=float(np.std(sc)))
# ---- E. ablations (block CV) ----
for drop in ('dist_to_road','is_flat_area',['topography_cost_index','terrain_ruggedness','land_quality_index','is_flat_area','slope','elevation']):
    d=[drop] if isinstance(drop,str) else drop; cols=[c for c in FEAT if c not in d]
    res['ablation_block_without_'+('+'.join(d) if len(d)<3 else 'all_terrain')]=cv(GroupKFold(5),blocks,cols)
# ---- F. hyper-parameter sensitivity: fit on train blocks, score on validation blocks only ----
sens={}
for k,vals in {'max_depth':[3,4,5,6,7,8],'learning_rate':[.01,.05,.1,.15,.2],'n_estimators':[500,1000,1500],'subsample':[.6,.8,1.0],'colsample_bytree':[.6,.8,1.0]}.items():
    sens[k]={}
    for v in vals:
        imp_,m_=fit_eval(X.iloc[tr],y[tr],None,None,early=False,**{k:v}); sens[k][str(v)]=float(r2_score(y[va],m_.predict(imp_.transform(X.iloc[va]))))
res['hyperparam_sensitivity_val_blocks']=sens
# ---- G. Moran's I of out-of-fold residuals ----
ix=((df.x-df.x.min())/50).round().astype(int).values; iy=((df.y-df.y.min())/50).round().astype(int).values
def moran(v):
    G=np.full((iy.max()+1,ix.max()+1),np.nan); G[iy,ix]=v; M=~np.isnan(G); Z=np.where(M,G-np.nanmean(G),0.); num=W=0.
    sl=lambda A,a,b:A[max(a,0):A.shape[0]+min(a,0),max(b,0):A.shape[1]+min(b,0)]
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dy==dx==0: continue
            both=sl(M,dy,dx)&sl(M,-dy,-dx); num+=(sl(Z,dy,dx)*sl(Z,-dy,-dx))[both].sum(); W+=both.sum()
    return float((M.sum()/W)*num/(Z**2).sum())
def oof(splitter,groups=None):
    p=np.zeros(len(y))
    for a,b in splitter.split(X,y,groups): imp_,m_=fit_eval(X.iloc[a],y[a],None,None,early=False); p[b]=m_.predict(imp_.transform(X.iloc[b]))
    return p
pr=oof(KFold(5,shuffle=True,random_state=SEED)); pb=oof(GroupKFold(5),blocks)
res['moran_target']=moran(y); res['moran_resid_random']=moran(y-pr); res['moran_resid_block']=moran(y-pb)
res['moran_resid_shuffled_null']=moran(np.random.default_rng(1).permutation(y-pr))
res['pooled_R2_random']=float(r2_score(y,pr)); res['pooled_R2_block']=float(r2_score(y,pb))
# ---- H. importance, SHAP, predictions ----
if HAVE_XGB:
    imp_df=pd.DataFrame({'feature':FEAT,'gain_importance':model.feature_importances_}).sort_values('gain_importance',ascending=False); imp_df.to_csv(f'{OUT}/gain_importance.csv',index=False); res['gain_top5']=imp_df.head(5).to_dict('records')
    if HAVE_SHAP:
        Xs=pd.DataFrame(imp.transform(X.iloc[te_idx]),columns=FEAT).sample(min(2000,len(te_idx)),random_state=SEED); sv=shap.TreeExplainer(model).shap_values(Xs)
        shap.summary_plot(sv,Xs,show=False); plt.savefig(f'{OUT}/shap_summary.png',dpi=300,bbox_inches='tight'); plt.close()
        j=FEAT.index('dist_to_road'); plt.figure(figsize=(7,5)); plt.scatter(Xs['dist_to_road'],sv[:,j],s=4,alpha=.5); plt.xlabel('distance to road (m)'); plt.ylabel('SHAP (target = closeness; + = lower cost)'); plt.savefig(f'{OUT}/shap_road_metres.png',dpi=300,bbox_inches='tight'); plt.close()   # raw metres, no standardisation
allp=pd.Series(pb,index=df.index)      # out-of-fold (block) predictions: honest map
out=df[['x','y']].copy(); out['actual_closeness']=y; out['predicted_closeness_blockCV']=pb; out['actual_class']=[classify_cost(v) for v in y]; out['predicted_class']=[classify_cost(v) for v in pb]
out.to_excel(f'{OUT}/predictions.xlsx',index=False); res['class_agreement_block']=float((out.actual_class==out.predicted_class).mean())
json.dump(res,open(f'{OUT}/results.json','w'),indent=1,default=float); print(json.dumps({k:res[k] for k in res if k not in('features','hyperparam_sensitivity_val_blocks')},indent=1,default=float)[:3500])
