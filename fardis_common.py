# -*- coding: utf-8 -*-
"""Shared settings and functions for the Fardis scripts (keep this file next to the step scripts).
Paths are the ones used in your original code. Change only the CONFIG block."""
import os, numpy as np, pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# ======================= CONFIG =======================
FOLDER_PATH   = r"D:\mehr"                    # landuse.shp, landvalue.shp, 'Population access .shp'  (as in your CRITIC/TOPSIS code)
OUTPUT_FOLDER = os.path.join(FOLDER_PATH, "output")
DATA_FOLDER   = r"D:\aban"                    # folder holding road.shp, waterways.shp, buildings.shp, park.shp, places.shp,
                                              # slope.tif, elevation\w001001.adf, and where Training_data.xlsx is created (as in your code)
CELL_SIZE     = 50                            # metres (your code used 50, not 10)
CRS_METRIC    = "EPSG:32639"                  # UTM 39N (as in your XGBoost script)
SEED          = 42
CITY_BOUNDARY = None                          # optional: path of a city-boundary polygon shapefile, e.g. os.path.join(FOLDER_PATH,'boundary.shp')
DEM_PATH      = os.path.join(DATA_FOLDER, "elevation", "w001001.adf")   # used as the city mask if CITY_BOUNDARY is None
DEM_IS_WGS84  = True                          # your code transformed points to EPSG:4326 before sampling the DEM
# ======================================================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --- cost scores (identical to your TOPSIS code; used for BOTH CRITIC and TOPSIS) ---
LANDUSE_COST = {'recreation_ground':1,'grass':2,'orchard':2,'residential':3,'religious':3,'cemetery':4,'brownfield':4,
                'farmland':5,'commercial':5,'retail':5,'industrial':7,'construction':7,'military':7,'quarry':8,'landfill':8}
LANDUSE_DEFAULT = 6
LANDVALUE_COST = {1:8, 2:4, 3:6, 4:2}       # NOTE: not monotonic - state in the paper what zones 1-4 mean
LANDVALUE_DEFAULT = 5
def landuse_cost(t):  return LANDUSE_COST.get(t, LANDUSE_DEFAULT)
def landvalue_cost(v):
    try: return LANDVALUE_COST.get(int(round(float(v))), LANDVALUE_DEFAULT)
    except Exception: return LANDVALUE_DEFAULT
def population_cost(d):
    if not np.isfinite(d): return 5
    return 1 if d<=100 else 2 if d<=250 else 3 if d<=500 else 5 if d<=1000 else 8
CRITERIA = ['landuse_cost','population_cost','landvalue_cost']

def classify_cost(c):          # c = TOPSIS closeness: HIGH closeness = LOW cost
    return ('very_low_cost' if c>=0.8 else 'low_cost' if c>=0.6 else 'medium_cost' if c>=0.4
            else 'high_cost' if c>=0.2 else 'very_high_cost')

def build_grid_table():
    """50 m grid over the land-use bounds, one row per grid point (no duplicated rows)."""
    landuse   = gpd.read_file(os.path.join(FOLDER_PATH,'landuse.shp'))
    landvalue = gpd.read_file(os.path.join(FOLDER_PATH,'landvalue.shp'))
    pop       = gpd.read_file(os.path.join(FOLDER_PATH,'Population access .shp'))
    xmin,ymin,xmax,ymax = landuse.total_bounds
    xs = np.arange(xmin+CELL_SIZE/2, xmax, CELL_SIZE); ys = np.arange(ymin+CELL_SIZE/2, ymax, CELL_SIZE)
    g = gpd.GeoDataFrame({'geometry':[Point(x,y) for x in xs for y in ys]}, crs=landuse.crs)
    g['x']=g.geometry.x; g['y']=g.geometry.y; n_grid=len(g)
    j = gpd.sjoin(g, landuse[['geometry','type']], how='left', predicate='within').rename(columns={'type':'landuse_type'}).drop(columns='index_right')
    j = j[~j.index.duplicated(keep='first')]                      # FIX: overlapping polygons created 283 duplicate rows
    j = gpd.sjoin(j, landvalue[['geometry','new_value']], how='left', predicate='within').drop(columns='index_right')
    j = j[~j.index.duplicated(keep='first')]
    j['landuse_type'] = j['landuse_type'].fillna('unknown')
    j['landvalue_new'] = j['new_value'].fillna(2.5); j = j.drop(columns='new_value')
    nn = gpd.sjoin_nearest(j[['geometry']], pop[['geometry']], how='left', distance_col='pop_dist')
    nn = nn[~nn.index.duplicated(keep='first')]
    j['pop_dist'] = nn['pop_dist'].fillna(np.inf)
    j['landuse_cost']    = j['landuse_type'].apply(landuse_cost)
    j['population_cost'] = j['pop_dist'].apply(population_cost)
    j['landvalue_cost']  = j['landvalue_new'].apply(landvalue_cost)
    assert len(j)==n_grid, (len(j), n_grid)
    j['in_city'] = city_mask(j)
    return j.reset_index(drop=True)

def city_mask(g):
    """True for points inside the city: boundary polygon if given, otherwise where the DEM has a value."""
    if CITY_BOUNDARY and os.path.exists(CITY_BOUNDARY):
        b = gpd.read_file(CITY_BOUNDARY).to_crs(g.crs).unary_union
        return g.geometry.within(b).values
    import rasterio
    gg = g.to_crs("EPSG:4326") if DEM_IS_WGS84 else g
    with rasterio.open(DEM_PATH) as src:
        vals = np.array([v[0] for v in src.sample([(p.x,p.y) for p in gg.geometry])], dtype=float)
        nd = src.nodata
    ok = np.isfinite(vals) & (vals>-1000) & (vals<10000)
    if nd is not None: ok &= vals!=nd
    return ok

# --- CRITIC (standard form: diagonal contributes 0, |r| used) ---
def critic_weights(M, scaling='minmax'):
    M = np.asarray(M,float)
    if scaling=='minmax': Z=(M-M.min(0))/np.where(np.ptp(M,0)==0,1,np.ptp(M,0))
    elif scaling=='zscore': Z=(M-M.mean(0))/np.where(M.std(0)==0,1,M.std(0))
    elif scaling=='sum': Z=M/M.sum(0)
    else: raise ValueError(scaling)
    sd=Z.std(0); r=np.corrcoef(Z.T)
    info=sd*(1-np.abs(r)).sum(1)                  # r_jj=1 -> its term is 0 (no fill_diagonal!)
    return info/info.sum()

# --- TOPSIS (all criteria cost-type; vector normalisation) ---
def topsis(M, w):
    M=np.asarray(M,float); den=np.sqrt((M**2).sum(0)); den[den==0]=1e-12
    V=(M/den)*w; best=V.min(0); worst=V.max(0)
    db=np.linalg.norm(V-best,axis=1); dw=np.linalg.norm(V-worst,axis=1)
    return dw/(db+dw+1e-12)                       # closeness; higher = LOWER cost
