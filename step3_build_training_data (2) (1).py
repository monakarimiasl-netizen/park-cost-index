# -*- coding: utf-8 -*-
"""STEP 3 - build Training_data.xlsx (replaces the 'اکسل آموزشی' script).
Run from anywhere; reads cost.xlsx from OUTPUT_FOLDER and the layers from DATA_FOLDER.
Fixes: only in-city points; is_flat_area is derived from SLOPE (not from missing elevation); slope/elevation NaN are never
turned into 0 / flat; distances use a spatial index; composite formulas are kept exactly as in your original script."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from shapely.geometry import Point
from shapely.strtree import STRtree
from fardis_common import *
SLOPE_FLAT_MAX = 5.0     # CHECK: slope.tif values reach 85 and average 50 -> verify units (degrees vs percent) before choosing the threshold
cost = pd.read_excel(os.path.join(OUTPUT_FOLDER,'cost.xlsx')); cost = cost[cost.in_city].reset_index(drop=True)
g = gpd.GeoDataFrame(cost[['x','y','topsis_score','cost_class']], geometry=[Point(a,b) for a,b in zip(cost.x,cost.y)], crs=CRS_METRIC)
gw = g.to_crs("EPSG:4326")
def sample(path, geom):
    with rasterio.open(path) as src:
        v = np.array([s[0] for s in src.sample([(p.x,p.y) for p in geom])],float); nd=src.nodata
    if nd is not None: v[v==nd]=np.nan
    return v
elev = sample(DEM_PATH, gw.geometry); elev[(elev<-1000)|(elev>10000)] = np.nan
g['elevation']=elev; g['slope']=sample(os.path.join(DATA_FOLDER,'slope_utm.tif'), g.geometry)   # slope_utm.tif is in EPSG:32639 (made by step3a)
g['is_flat_area']=(g['slope']<=SLOPE_FLAT_MAX).astype(float); g.loc[g.slope.isna(),'is_flat_area']=np.nan
import time; T0=time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
def dist_to(path):
    lay=gpd.read_file(path).to_crs(CRS_METRIC); geoms=np.array(lay.geometry.values); tree=STRtree(geoms)
    idx=tree.nearest(np.array(g.geometry.values))          # shapely >= 2.0 (vectorised)
    return np.array([p.distance(geoms[i]) for p,i in zip(g.geometry.values, idx)])
log("DEM/slope sampled"); 
g['dist_to_road']=dist_to(os.path.join(DATA_FOLDER,'road.shp')); log("road done")
g['dist_to_water']=dist_to(os.path.join(DATA_FOLDER,'waterways.shp')); log("waterways done")
g['dist_to_existing_park']=dist_to(os.path.join(DATA_FOLDER,'park.shp')); log("park done")
g['dist_to_important_places']=dist_to(os.path.join(DATA_FOLDER,'places.shp')); log("places done")
b=gpd.read_file(os.path.join(DATA_FOLDER,'buildings.shp')).to_crs(CRS_METRIC)[['geometry']]
buf=gpd.GeoDataFrame({'pid':np.arange(len(g))}, geometry=g.geometry.buffer(500).values, crs=CRS_METRIC)
cnt=gpd.sjoin(buf,b,how='inner',predicate='contains').groupby('pid').size()       # buildings lying entirely inside the 500 m circle
g['building_density_500m']=cnt.reindex(np.arange(len(g))).fillna(0).values; log("buildings done")
e=g['elevation']; s=g['slope']
g['accessibility_index']=g['building_density_500m']/(g['dist_to_road']+1)
g['centrality_index']=(g['dist_to_road']+g['dist_to_water']+g['dist_to_important_places']+g['dist_to_existing_park'])/4
g['park_need_index']=g['building_density_500m']*g['dist_to_existing_park']/1000
g['land_quality_index']=1/(s+1)+1/((e-1200).abs()+1)
g['park_suitability_index_v2']=(g['dist_to_road']+g['dist_to_water']+g['dist_to_existing_park']*0.5+g['dist_to_important_places'])/(g['building_density_500m']+1)
g['terrain_ruggedness']=s*e/1000
g['topography_cost_index']=s*0.7+(e/100)*0.3
out=g.drop(columns='geometry'); print(out.isna().sum()[lambda x:x>0]); print(out.shape); print(out[['elevation','slope','is_flat_area']].describe().round(2))
out.to_excel(os.path.join(DATA_FOLDER,'Training_data.xlsx'),index=False); print("saved Training_data.xlsx in", DATA_FOLDER)
