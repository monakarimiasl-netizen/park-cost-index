# -*- coding: utf-8 -*-
"""STEP 3a - rebuild slope from the DEM in a METRIC CRS (your slope.tif was computed with degree units: min 26.6 deg, mean 52 deg).
Run once BEFORE step3. Output: D:\\aban\\slope_utm.tif  (degrees, EPSG:32639).  Needs rasterio + numpy only."""
import numpy as np, rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from fardis_common import *
RES = 30.0     # metres; keep close to the native DEM resolution
def horn_slope(z, dx, dy):
    zp = np.pad(z, 1, constant_values=np.nan)
    a,b,c = zp[:-2,:-2],zp[:-2,1:-1],zp[:-2,2:]; d_,f = zp[1:-1,:-2],zp[1:-1,2:]; g_,h,i = zp[2:,:-2],zp[2:,1:-1],zp[2:,2:]
    dzdx = ((c+2*f+i)-(a+2*d_+g_))/(8*dx); dzdy = ((g_+2*h+i)-(a+2*b+c))/(8*dy)
    return np.degrees(np.arctan(np.hypot(dzdx,dzdy)))
if __name__=="__main__":
    with rasterio.open(DEM_PATH) as src:
        print("DEM CRS:", src.crs, "| native pixel:", src.res, "| nodata:", src.nodata)
        tr,w,h = calculate_default_transform(src.crs, CRS_METRIC, src.width, src.height, *src.bounds, resolution=RES)
        z = np.full((h,w), np.nan, dtype="float32")
        reproject(rasterio.band(src,1), z, src_transform=src.transform, src_crs=src.crs, dst_transform=tr, dst_crs=CRS_METRIC,
                  resampling=Resampling.bilinear, src_nodata=src.nodata, dst_nodata=np.nan)
    z[(z<-1000)|(z>10000)] = np.nan
    sl = horn_slope(z.astype("float64"), RES, RES).astype("float32")
    print("slope (deg): mean %.2f  median %.2f  p95 %.2f  max %.2f" % (np.nanmean(sl),np.nanmedian(sl),np.nanpercentile(sl,95),np.nanmax(sl)))
    out = os.path.join(DATA_FOLDER,"slope_utm.tif")
    with rasterio.open(out,"w",driver="GTiff",height=h,width=w,count=1,dtype="float32",crs=CRS_METRIC,transform=tr,nodata=np.nan) as dst: dst.write(sl,1)
    print("saved", out)
