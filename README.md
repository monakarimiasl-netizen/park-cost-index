# park-cost-index
# Fardis City land-to-park conversion cost index: CRITIC–TOPSIS and XGBoost surrogate with spatial validation

## Contents
- fardis_common.py – shared settings (paths, grid size, CRS, seed) and functions (cost-score look-ups, CRITIC, TOPSIS, class thresholds).
- step1_critic.py – CRITIC weights, bootstrap intervals, and sensitivity to scaling.
- step2_topsis.py – TOPSIS closeness index, cost classes, and sensitivity analyses.
- step3a_make_slope.py – slope raster computed from the DEM in UTM zone 39N (Horn's method).
- step3_build_training_data.py – builds the training table with the 15 predictors.
- step4_xgboost_model.py – XGBoost with random and spatial block validation, baselines, ablations, Moran's I, SHAP.
- step5_weight_perturbation.py – retraining after ±10% changes of each CRITIC weight.

## Data
The input data (land use, land value, population points, roads, waterways, parks, important places, buildings, DEM) were compiled from Sentinel-2 and Planet imagery and confidential municipal data for 2026. They cannot be shared publicly. They may be made available by the corresponding author on reasonable request, subject to permission from the data owner. The scripts show the expected file names and columns (see fardis_common.py), so the workflow can be run on other data with the same structure.

## Before running: edit the paths
All paths and settings are in the configuration section at the top of fardis_common.py. *The user must change the folder paths there* (FOLDER_PATH, OUTPUT_FOLDER, DATA_FOLDER) to match their own computer. Other settings (grid size 50 m, CRS EPSG:32639, random seed 42) normally need no change.

## Run order
Run the scripts in this order, from the same folder, with all files together:

1. step1_critic.py
2. step2_topsis.py
3. step3a_make_slope.py, then step3_build_training_data.py
4. step4_xgboost_model.py
5. step5_weight_perturbation.py

Each script reads the outputs of the previous steps from the output folder defined in fardis_common.py.

## Software
Python 3.12.3, NumPy 1.26.4, Pandas 2.2.2, scikit-learn 1.5.1, XGBoost 2.1.3, SHAP 0.48.0, GeoPandas 1.1.1, Rasterio 1.4.3, Shapely 2.0.5, SciPy 1.13.1, Matplotlib 3.9.2.

## Citation
Please cite the manuscript and the archived version of this repository (DOI: to be added).

## License
MIT
