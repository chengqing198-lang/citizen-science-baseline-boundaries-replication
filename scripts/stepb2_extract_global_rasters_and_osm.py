"""Step B2: Pure-local CPU extraction of ALL global objective rasters (IUCN 9 layers, Mu 2024 HFP core+gateway,
Nelson 2019 travel time, WorldClim elevation/ruggedness, Kummu 2025 ADM2 GDP) + QLever OSM cableways,
tourism amenities, major roads km, hiking trails km, and World Bank 2023 GDP for ALL 6-continent PAs.
Zero cloud GPU (0.00 CU); GDAL_PAM_ENABLED=NO (zero .aux.xml created!)."""
import os, re, sys, time, json, requests
import numpy as np
import pandas as pd

os.environ["GDAL_PAM_ENABLED"] = "NO"
os.environ["PROJ_NETWORK"] = "OFF"
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
_env = './env'
_bin = os.path.join(_env, "Library", "bin")
os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(_bin)
os.environ["PROJ_DATA"] = os.path.join(_env, "Library", "share", "proj")
os.environ["GDAL_DATA"] = os.path.join(_env, "Library", "share", "gdal")

import geopandas as gpd
from shapely import wkt as shp_wkt
from osgeo import gdal, ogr, osr
gdal.UseExceptions()
ogr.UseExceptions()

GPKG = './external_cache/global_cs_global_6continents/polygons/global_6continent_pas_v1.gpkg'
RAST = './external_cache/rasters'
BIO_DIR = os.path.join(RAST, "biodiversity_mapping", "BiodiversityMapping_TIFFs_2019_03d14")
AW_TSV = './external_cache/api_cache/qlever_global_aerialways.tsv'
CN_TOUR_TSV = './external_cache/api_cache/qlever_china_tourism.tsv'
QLEVER_URL = "https://qlever.cs.uni-freiburg.de/api/osm-planet"
OUT_CSV = str(Path(__file__).resolve().parents[1])

BIO_LAYERS = {
    "iucn_mammals_all": "Mammals/Richness_10km_MAMMALS_mar2018_EckertIV.tif",
    "iucn_mammals_threatened": "Mammals/Richness_10km_MAMMALS_mar2018_EckertIV_threatened.tif",
    "iucn_mammals_endemic": "Mammals/Richness_10km_MAMMALS_mar2018_EckertIV_less_than_median.tif",
    "iucn_birds_all": "Birds/Richness_10km_Birds_v7_EckertIV_no_seabirds.tif",
    "iucn_birds_threatened": "Birds/Richness_10km_Birds_v7_EckertIV_threatened_no_seabirds.tif",
    "iucn_birds_endemic": "Birds/Richness_10km_Birds_v7_EckertIV_less_than_median_no_seabirds2.tif",
    "iucn_amphibians_all": "Amphibians/Richness_10km_AMPHIBIANS_dec2017_EckertIV.tif",
    "iucn_amphibians_threatened": "Amphibians/Richness_10km_AMPHIBIANS_dec2017_EckertIV_threatened.tif",
    "iucn_amphibians_endemic": "Amphibians/Richness_10km_AMPHIBIANS_dec2017_EckertIV_less_than_median.tif",
}

core_gdf = gpd.read_file(GPKG, layer="core_polygons")
gw_gdf = gpd.read_file(GPKG, layer="gateway_5km_rings")
N = len(core_gdf)
print(f"Loaded global 6-continent GPKG: core={N}, gw={len(gw_gdf)}", flush=True)

def rasterize_stats_on_band(ds_path, geoms_proj, band_idx=1, valid_min=None, valid_max=None, zero_fill_nodata=False, extra_stats=()):
    """Fast windowed exact GDAL rasterization per polygon with all_touched + centroid fallback."""
    ds = gdal.Open(ds_path, gdal.GA_ReadOnly)
    band = ds.GetRasterBand(band_idx)
    gt = ds.GetGeoTransform()
    W, H = ds.RasterXSize, ds.RasterYSize
    nd = band.GetNoDataValue()
    x0, dx, _, y0, _, dy = gt
    mem_drv = ogr.GetDriverByName("Memory")
    rast_drv = gdal.GetDriverByName("MEM")

    out_mean = np.full(len(geoms_proj), np.nan)
    out_extra = {k: np.full(len(geoms_proj), np.nan) for k in extra_stats}

    for i, geom in enumerate(geoms_proj):
        if geom is None or geom.is_empty:
            continue
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(np.floor((minx - x0) / dx)))
        c1 = min(W - 1, int(np.floor((maxx - x0) / dx)))
        r0 = max(0, int(np.floor((maxy - y0) / dy)))
        r1 = min(H - 1, int(np.floor((miny - y0) / dy)))
        if c0 > c1 or r0 > r1:
            continue
        rw, rh = c1 - c0 + 1, r1 - r0 + 1
        # Cap giant bounding boxes (e.g. antimeridian wrap) cleanly
        if rw * rh > 4_000_000:
            cx, cy = geom.centroid.x, geom.centroid.y
            cc = min(W - 1, max(0, int(round((cx - x0) / dx))))
            rr = min(H - 1, max(0, int(round((cy - y0) / dy))))
            c0, c1 = max(0, cc - 20), min(W - 1, cc + 20)
            r0, r1 = max(0, rr - 20), min(H - 1, rr + 20)
            rw, rh = c1 - c0 + 1, r1 - r0 + 1
        arr = band.ReadAsArray(c0, r0, rw, rh).astype(np.float64)
        sub_gt = (x0 + c0 * dx, dx, 0.0, y0 + r0 * dy, 0.0, dy)
        # Rasterize polygon into MEM mask
        vds = mem_drv.CreateDataSource("m")
        lyr = vds.CreateLayer("p", geom_type=ogr.wkbUnknown)
        feat = ogr.Feature(lyr.GetLayerDefn())
        og = ogr.CreateGeometryFromWkb(geom.wkb)
        feat.SetGeometry(og)
        lyr.CreateFeature(feat)
        mds = rast_drv.Create("", rw, rh, 1, gdal.GDT_Byte)
        mds.SetGeoTransform(sub_gt)
        gdal.RasterizeLayer(mds, [1], lyr, burn_values=[1], options=[])
        mask = mds.GetRasterBand(1).ReadAsArray() == 1
        if not mask.any():
            gdal.RasterizeLayer(mds, [1], lyr, burn_values=[1], options=["ALL_TOUCHED=TRUE"])
            mask = mds.GetRasterBand(1).ReadAsArray() == 1
        vals = arr[mask]
        if nd is not None:
            if zero_fill_nodata:
                vals = np.where(vals == nd, 0.0, vals)
            else:
                vals = vals[vals != nd]
        vals = vals[np.isfinite(vals)]
        if valid_min is not None:
            vals = vals[vals >= valid_min]
        if valid_max is not None:
            vals = vals[vals <= valid_max]
        if len(vals) == 0 and not zero_fill_nodata:
            # Fallback to nearest valid pixel within small neighborhood of centroid
            cx, cy = geom.centroid.x, geom.centroid.y
            cc = min(W - 1, max(0, int(round((cx - x0) / dx))))
            rr = min(H - 1, max(0, int(round((cy - y0) / dy))))
            p0, p1 = max(0, rr - 3), min(H, rr + 4)
            q0, q1 = max(0, cc - 3), min(W, cc + 4)
            v2 = band.ReadAsArray(q0, p0, q1 - q0, p1 - p0).astype(np.float64).ravel()
            if nd is not None: v2 = v2[v2 != nd]
            v2 = v2[np.isfinite(v2)]
            if valid_min is not None: v2 = v2[v2 >= valid_min]
            if valid_max is not None: v2 = v2[v2 <= valid_max]
            vals = v2
        if len(vals) > 0:
            out_mean[i] = float(np.mean(vals))
            if "p90" in out_extra:
                out_extra["p90"][i] = float(np.percentile(vals, 90))
            if "intact4" in out_extra:
                out_extra["intact4"][i] = float(np.mean(vals < 4.0))
            if "sd" in out_extra:
                out_extra["sd"][i] = float(np.std(vals, ddof=0))
            if "max" in out_extra:
                out_extra["max"][i] = float(np.max(vals))
    ds = None
    return out_mean, out_extra

res = pd.DataFrame({"pa_id": core_gdf["pa_id"]})

# 1. IUCN/BirdLife 9 Layers (10 km Eckert IV — reproject core polygons ONCE to exact raster WKT!)
t0 = time.time()
sample_bio = os.path.join(BIO_DIR, BIO_LAYERS["iucn_mammals_all"])
ds_tmp = gdal.Open(sample_bio, gdal.GA_ReadOnly)
eck_wkt = ds_tmp.GetProjection()
ds_tmp = None
core_eck = core_gdf.to_crs(eck_wkt).geometry.tolist()
print(f"[1/6] Extracting 9 IUCN/BirdLife 10km Eckert IV vertebrate richness layers for N={N}...", flush=True)
for col, relp in BIO_LAYERS.items():
    p = os.path.join(BIO_DIR, relp)
    # Use zero_fill_nodata=True for threatened/endemic where 0 species is encoded as nodata, then mask by valid all-species support
    is_sub = ("threatened" in col) or ("endemic" in col)
    mn, _ = rasterize_stats_on_band(p, core_eck, valid_min=0, valid_max=2000, zero_fill_nodata=is_sub)
    res[col + "_mean"] = mn
# Mask absent terrestrial cells where all 3 *_all_mean are NaN
has_bio = res[["iucn_mammals_all_mean", "iucn_birds_all_mean", "iucn_amphibians_all_mean"]].notna().any(axis=1)
for c in ["iucn_mammals_all_mean", "iucn_birds_all_mean", "iucn_amphibians_all_mean"]:
    res.loc[has_bio & res[c].isna(), c] = 0.0
for c in [k + "_mean" for k in BIO_LAYERS if ("threatened" in k or "endemic" in k)]:
    res.loc[has_bio & res[c].isna(), c] = 0.0
    res.loc[~has_bio, c] = np.nan
res["iucn_vertebrates_mean"] = res["iucn_mammals_all_mean"] + res["iucn_birds_all_mean"] + res["iucn_amphibians_all_mean"]
res["iucn_threatened_mean"] = res["iucn_mammals_threatened_mean"] + res["iucn_birds_threatened_mean"] + res["iucn_amphibians_threatened_mean"]
res["iucn_endemic_mean"] = res["iucn_mammals_endemic_mean"] + res["iucn_birds_endemic_mean"] + res["iucn_amphibians_endemic_mean"]
print(f"  IUCN done in {time.time()-t0:.1f}s | coverage={res['iucn_vertebrates_mean'].notna().sum()}/{N}", flush=True)

# 2. Mu 2024 Global 1km Human Footprint (Core + Gateway 5km!)
t0 = time.time()
hfp_path = os.path.join(RAST, "hfp2024", "hfp2024.tif")
ds_h = gdal.Open(hfp_path, gdal.GA_ReadOnly)
hfp_wkt = ds_h.GetProjection()
ds_h = None
core_hfp_geoms = core_gdf.to_crs(hfp_wkt).geometry.tolist()
gw_hfp_geoms = gw_gdf.to_crs(hfp_wkt).geometry.tolist()
print(f"[2/6] Extracting Mu 2024 HFP (Core + 0-5km Gateway) for N={N}...", flush=True)
h_c_mn, h_c_ex = rasterize_stats_on_band(hfp_path, core_hfp_geoms, valid_min=0, valid_max=50, extra_stats=("p90", "intact4"))
h_g_mn, _ = rasterize_stats_on_band(hfp_path, gw_hfp_geoms, valid_min=0, valid_max=50)
res["hfp2024_core_mean"] = h_c_mn
res["hfp2024_core_p90"] = h_c_ex["p90"]
res["hfp2024_core_intact_share"] = h_c_ex["intact4"]
res["hfp2024_gateway5km_mean"] = h_g_mn
res["hfp2024_edge_gradient"] = h_g_mn - h_c_mn
print(f"  HFP2024 done in {time.time()-t0:.1f}s | core={np.isfinite(h_c_mn).sum()}/{N} | paired={np.isfinite(res['hfp2024_edge_gradient']).sum()}/{N}", flush=True)

# 3. Nelson 2019 Travel Time (50k-50M cities) + WorldClim Elevation + Kummu 2025 ADM2 GDP (all WGS84!)
core_wgs = core_gdf.geometry.tolist()
gw_wgs = gw_gdf.geometry.tolist()
t0 = time.time()
print(f"[3/6] Extracting Nelson 2019 Travel Time, WorldClim Elevation & Kummu 2025 ADM2 GDP...", flush=True)
tt_path = os.path.join(RAST, "travel_time_to_cities_11.tif")
res["travel_time_50k_core_mean_min"], _ = rasterize_stats_on_band(tt_path, core_wgs, valid_min=0, valid_max=50000)
res["travel_time_50k_gw5km_mean_min"], _ = rasterize_stats_on_band(tt_path, gw_wgs, valid_min=0, valid_max=50000)

el_path = os.path.join(RAST, "worldclim_elev", "wc2.1_2.5m_elev.tif")
el_mn, el_ex = rasterize_stats_on_band(el_path, core_wgs, valid_min=-500, valid_max=9000, extra_stats=("sd", "max"))
res["elev_core_mean_m"] = el_mn
res["elev_core_sd_m"] = el_ex["sd"]
res["elev_core_max_m"] = el_ex["max"]

gdp_path = os.path.join(RAST, "kummu2025_rast_adm2_gdp_perCapita_1990_2022.tif")
res["subnational_adm2_gdp_pc_ppp_2022_core"], _ = rasterize_stats_on_band(gdp_path, core_wgs, band_idx=33, valid_min=100, valid_max=500000)
print(f"  Covariate rasters done in {time.time()-t0:.1f}s | tt={res['travel_time_50k_core_mean_min'].notna().sum()}/{N} | gdp={res['subnational_adm2_gdp_pc_ppp_2022_core'].notna().sum()}/{N}", flush=True)

# 4. World Bank 2023 National GDP per capita PPP (fallback & national context)
s = requests.Session()
s.headers.update({"User-Agent": "Global-CS-Boundaries/1.0"})
wb_iso = {}
try:
    rw = s.get("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD?date=2023&format=json&per_page=350", timeout=20).json()
    for it in rw[1]:
        if it.get("value") is not None and it.get("countryiso3code"):
            wb_iso[it["countryiso3code"]] = float(it["value"])
except Exception as e:
    print("WB API err:", e, flush=True)
res["national_gdp_pc_ppp_2023"] = core_gdf["iso_a3"].map(wb_iso)

# 5. Global Scenic Cableways (exact spatial join from cached 19,264 global aerialways!)
print("[4/6] Exact spatial join of 19,264 global scenic cableways (core + 0-5km gateway)...", flush=True)
aw_rows = []
with open(AW_TSV, "r", encoding="utf-8", errors="replace") as fp:
    fp.readline()
    for ln in fp:
        pts = ln.rstrip("\r\n").split("\t")
        if len(pts) >= 4:
            try:
                g = shp_wkt.loads(pts[3].split("^^")[0].strip().strip('"'))
                if not g.is_empty:
                    aw_rows.append({"osm_uri": pts[0], "tag_val": pts[1].strip('"'), "geometry": g})
            except Exception:
                pass
aw_gdf = gpd.GeoDataFrame(aw_rows, crs="EPSG:4326")
cj_aw = gpd.sjoin(core_gdf[["pa_id", "geometry"]], aw_gdf, how="inner", predicate="intersects")
gj_aw = gpd.sjoin(gw_gdf[["pa_id", "geometry"]], aw_gdf, how="inner", predicate="intersects")
c_aw_cnt = cj_aw.groupby("pa_id")["osm_uri"].nunique().to_dict()
g_aw_cnt = gj_aw.groupby("pa_id")["osm_uri"].nunique().to_dict()
res["osm_core_aerialway_ways"] = res["pa_id"].map(c_aw_cnt).fillna(0).astype(int)
res["osm_gw5km_aerialway_ways"] = res["pa_id"].map(g_aw_cnt).fillna(0).astype(int)
res["has_cableway_core"] = (res["osm_core_aerialway_ways"] > 0).astype(int)
res["has_cableway_core_or_gw5km"] = ((res["osm_core_aerialway_ways"] + res["osm_gw5km_aerialway_ways"]) > 0).astype(int)

# 6. QLever OSM Tourism Amenities + Major Roads km + Hiking Trails km for ALL OSM relations + China cached tourism!
print("[5/6] Querying QLever exact ogc:sfIntersects (tourism, major roads km, hiking trails km)...", flush=True)
tour_tot, tour_hotel = {}, {}
road_km, trail_km = {}, {}

# China tourism from cached 44,307 POIs
cn_rows = []
with open(CN_TOUR_TSV, "r", encoding="utf-8", errors="replace") as fp:
    fp.readline()
    for ln in fp:
        pts = ln.rstrip("\r\n").split("\t")
        if len(pts) >= 3:
            try:
                g = shp_wkt.loads(pts[2].split("^^")[0].strip().strip('"'))
                if not g.is_empty:
                    cn_rows.append({"osm_uri": pts[0], "tag_val": pts[1].strip('"'), "geometry": g})
            except Exception:
                pass
cn_tgdf = gpd.GeoDataFrame(cn_rows, crs="EPSG:4326")
cn_sub = core_gdf[core_gdf["country"] == "China"][["pa_id", "geometry"]]
if len(cn_sub) > 0:
    cntj = gpd.sjoin(cn_sub, cn_tgdf, how="inner", predicate="intersects")
    tour_tot.update(cntj.groupby("pa_id")["osm_uri"].nunique().to_dict())
    tour_hotel.update(cntj[cntj["tag_val"].isin(["hotel", "resort"])].groupby("pa_id")["osm_uri"].nunique().to_dict())

# Non-China OSM relations in batches of 50!
rel_map = {str(r["osm_rel_id"]): r["pa_id"] for _, r in core_gdf.iterrows() if str(r["osm_rel_id"]).isdigit()}
rel_ids = sorted(rel_map.keys())
t0 = time.time()
for bi in range(0, len(rel_ids), 50):
    batch = rel_ids[bi:bi+50]
    vals = " ".join(f"osmrel:{rid}" for rid in batch)
    qt = f"""PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osmrel: <https://www.openstreetmap.org/relation/>
PREFIX ogc: <http://www.opengis.net/rdf#>
SELECT ?rel ?v (COUNT(DISTINCT ?x) AS ?n) WHERE {{
  VALUES ?rel {{ {vals} }}
  ?x ogc:sfIntersects ?rel ; osmkey:tourism ?v .
  VALUES ?v {{ "hotel" "resort" "theme_park" "attraction" "viewpoint" }}
}} GROUP BY ?rel ?v"""
    for att in range(3):
        try:
            rt = s.post(QLEVER_URL, data={"query": qt}, headers={"Accept": "application/sparql-results+json"}, timeout=60)
            if rt.status_code == 200:
                for b in rt.json()["results"]["bindings"]:
                    pid = rel_map.get(b["rel"]["value"].split("/")[-1])
                    if not pid: continue
                    n = int(float(b["n"]["value"]))
                    tour_tot[pid] = tour_tot.get(pid, 0) + n
                    if b["v"]["value"] in ("hotel", "resort"):
                        tour_hotel[pid] = tour_hotel.get(pid, 0) + n
                break
        except Exception:
            time.sleep(2)
print(f"  QLever global tourism done ({len(rel_ids)} rels in {time.time()-t0:.1f}s)", flush=True)

t0 = time.time()
for bi in range(0, len(rel_ids), 40):
    batch = rel_ids[bi:bi+40]
    vals = " ".join(f"osmrel:{rid}" for rid in batch)
    qh = f"""PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osm: <https://www.openstreetmap.org/>
PREFIX osmrel: <https://www.openstreetmap.org/relation/>
PREFIX ogc: <http://www.opengis.net/rdf#>
PREFIX osm2rdf: <https://osm2rdf.cs.uni-freiburg.de/rdf#>
SELECT ?rel ?v (SUM(?len) AS ?tot_m) WHERE {{
  VALUES ?rel {{ {vals} }}
  ?x ogc:sfIntersects ?rel ; a osm:way ; osmkey:highway ?v .
  OPTIONAL {{ ?x osm2rdf:length ?len }}
  VALUES ?v {{ "motorway" "trunk" "primary" "secondary" "path" "footway" "bridleway" }}
}} GROUP BY ?rel ?v"""
    for att in range(3):
        try:
            rh = s.post(QLEVER_URL, data={"query": qh}, headers={"Accept": "application/sparql-results+json"}, timeout=90)
            if rh.status_code == 200:
                for b in rh.json()["results"]["bindings"]:
                    pid = rel_map.get(b["rel"]["value"].split("/")[-1])
                    if not pid: continue
                    km = float(b.get("tot_m", {}).get("value", 0.0)) / 1000.0
                    if b["v"]["value"] in ("motorway", "trunk", "primary", "secondary"):
                        road_km[pid] = road_km.get(pid, 0.0) + km
                    else:
                        trail_km[pid] = trail_km.get(pid, 0.0) + km
                break
        except Exception:
            time.sleep(2)
print(f"  QLever global roads/trails done ({len(rel_ids)} rels in {time.time()-t0:.1f}s)", flush=True)

is_rel_set = set(rel_map.values())
res["osm_core_tourism_total"] = res["pa_id"].map(tour_tot).fillna(0).astype(int)
res["osm_core_tourism_hotel_resort"] = res["pa_id"].map(tour_hotel).fillna(0).astype(int)
res["osm_core_major_road_km"] = [round(road_km.get(p, 0.0), 3) if p in is_rel_set else np.nan for p in res["pa_id"]]
res["osm_core_hiking_trail_km"] = [round(trail_km.get(p, 0.0), 3) if p in is_rel_set else np.nan for p in res["pa_id"]]

res.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(f"\n=== STEP B2 COMPLETE -> {OUT_CSV} (n={len(res)}) ===", flush=True)
print("Coverage:", {c: int(res[c].notna().sum()) for c in ["iucn_vertebrates_mean", "hfp2024_core_mean", "hfp2024_edge_gradient", "travel_time_50k_core_mean_min", "subnational_adm2_gdp_pc_ppp_2022_core", "osm_core_major_road_km"]}, flush=True)
