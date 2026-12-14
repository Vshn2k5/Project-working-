# External QGIS / Spatial Processing Instructions (Part A11)

Project Oracle keeps full GIS engines external inside `D:\Project_new\ORACLE-Dataset\06_spatial_analysis\` and QGIS.

## Reproducible QGIS Processing Sequence

1. **CRS Alignment:** Reproject all vector layers (Kochi Municipal Wards, canal/drainage networks, road/bridge networks, critical facilities) and KSDMA flood hazard rasters to a common metric projected CRS for Kerala (e.g., `EPSG:32643` — WGS 84 / UTM zone 43N). Never perform area/length calculations in `EPSG:4326` degrees.
2. **Study-Area Clipping:** Clip regional/state layers cleanly to the verified Kochi Municipal Corporation / Ernakulam boundary (`Vector -> Geoprocessing Tools -> Clip`).
3. **Zonal Statistics & Hazard Classification:** Run `Zonal Statistics` (`Processing Toolbox -> Raster analysis -> Zonal statistics`) per ward boundary against each flood hazard scenario and return period cleanly preserving **hazard** depth/extent classes.
4. **Exposure Intersection:** Run `Intersection` (`Vector -> Geoprocessing Tools -> Intersection`) between flood hazard polygons and critical infrastructure/road/canal layers to compute **exposure** (separate from **vulnerability** and **overall_risk**).
5. **Export Verified Outputs:** Save tabular outputs as UTF-8 CSV under `06_spatial_analysis/qgis_outputs/` alongside a metadata JSON file (`source_authority`, `crs`, `return_period`, `flood_scenario`, `boundary_version`, `units`, `known_limitations`) and import them via:
   `D:\Project_new\ORACLE-Dataset\.venv\Scripts\python.exe scripts\prepare_spatial_evidence.py --import-csv 06_spatial_analysis\qgis_outputs\<file>.csv --meta-json 06_spatial_analysis\qgis_outputs\<file>.meta.json`
