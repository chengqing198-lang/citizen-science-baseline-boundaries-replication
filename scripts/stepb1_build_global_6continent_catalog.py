"""Step B1: Construct a balanced, reproducible 6-continent exact-polygon Global Protected Area Catalog
(N ~ 1,500 terrestrial protected areas across Africa, Asia, Europe, North America, Oceania, South America;
covering Flagship National Parks, Wiki-Visible Strict/Other Reserves, AND Wiki-Invisible Strict Reserves
on ALL 6 continents!) using QLever OSM Planet + Official China NNRs + Natural Earth 50m country borders.

Zero cloud GPU (0.00 CU); GDAL_PAM_ENABLED=NO; large GeoPackage stored on ./external_cache"""
import os, re, sys, time, json, requests
import numpy as np
import pandas as pd

os.environ["GDAL_PAM_ENABLED"] = "NO"
os.environ["PROJ_NETWORK"] = "OFF"
_env = './env'
_bin = os.path.join(_env, "Library", "bin")
if os.path.isdir(_bin):
    os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_bin)
os.environ["PROJ_DATA"] = os.path.join(_env, "Library", "share", "proj")
os.environ["GDAL_DATA"] = os.path.join(_env, "Library", "share", "gdal")

import geopandas as gpd
from shapely import wkt as shp_wkt
from shapely.geometry import Point, Polygon, MultiPolygon

QLEVER_URL = "https://qlever.cs.uni-freiburg.de/api/osm-planet"
NE_SHP = './external_cache/polygons/natural_earth/ne_50m_admin_0_countries.shp'
CN_GPKG = './external_cache/polygons/master_cross_continental_pas_v1.gpkg'
OUT_GPKG = './external_cache/global_cs_global_6continents/polygons/global_6continent_pas_v1.gpkg'
OUT_CSV = str(Path(__file__).resolve().parents[1])
CACHE_DIR = './external_cache/global_cs_global_6continents/api_cache'
os.makedirs(os.path.dirname(OUT_GPKG), exist_ok=True)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

s = requests.Session()
s.headers.update({"User-Agent": "Global-CitizenScience-Boundaries/1.0 (academic)"})

def qlever_tsv(query, cache_name, timeout=90):
    cp = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(cp) and os.path.getsize(cp) > 1000:
        print(f"[CACHE] {cache_name} ({os.path.getsize(cp)/1e6:.2f} MB)", flush=True)
        return open(cp, "r", encoding="utf-8", errors="replace").read()
    t0 = time.time()
    r = s.post(QLEVER_URL, data={"query": query}, headers={"Accept": "text/tab-separated-values"}, timeout=timeout)
    r.raise_for_status()
    with open(cp, "wb") as fp:
        fp.write(r.content)
    print(f"[QLever] {cache_name}: {len(r.content)/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)
    return r.text

# 1. Fetch metadata + first-vertex coordinate for ALL global Wiki-linked national_park & protected_area relations
#    AND a large global pool of non-Wiki strict protected_area relations (area 10 km2 .. 250,000 km2)!
q_np_wiki = """PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osm: <https://www.openstreetmap.org/>
PREFIX osm2rdf: <https://osm2rdf.cs.uni-freiburg.de/rdf#>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
SELECT ?x ?qid ?name ?name_en ?pclass ?area (SUBSTR(STR(?wkt), 1, 70) AS ?whead) WHERE {
  ?x a osm:relation ; osmkey:boundary "national_park" ; osmkey:wikidata ?qid ; osm2rdf:area ?area ; geo:hasGeometry/geo:asWKT ?wkt .
  FILTER(?area >= 10000000 && ?area <= 250000000000)
  OPTIONAL { ?x osmkey:name ?name }
  OPTIONAL { ?x <https://www.openstreetmap.org/wiki/Key:name:en> ?name_en }
  OPTIONAL { ?x osmkey:protect_class ?pclass }
}"""

q_pa_wiki = """PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osm: <https://www.openstreetmap.org/>
PREFIX osm2rdf: <https://osm2rdf.cs.uni-freiburg.de/rdf#>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
SELECT ?x ?qid ?name ?name_en ?pclass ?area (SUBSTR(STR(?wkt), 1, 70) AS ?whead) WHERE {
  ?x a osm:relation ; osmkey:boundary "protected_area" ; osmkey:wikidata ?qid ; osmkey:protect_class ?pclass ; osm2rdf:area ?area ; geo:hasGeometry/geo:asWKT ?wkt .
  VALUES ?pclass { "1" "1a" "1b" "2" "3" "4" "5" "6" }
  FILTER(?area >= 10000000 && ?area <= 250000000000)
  OPTIONAL { ?x osmkey:name ?name }
  OPTIONAL { ?x <https://www.openstreetmap.org/wiki/Key:name:en> ?name_en }
}"""

q_pa_nowiki = """PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osm: <https://www.openstreetmap.org/>
PREFIX osm2rdf: <https://osm2rdf.cs.uni-freiburg.de/rdf#>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
SELECT ?x ?name ?name_en ?pclass ?area (SUBSTR(STR(?wkt), 1, 70) AS ?whead) WHERE {
  ?x a osm:relation ; osmkey:boundary "protected_area" ; osmkey:protect_class ?pclass ; osm2rdf:area ?area ; geo:hasGeometry/geo:asWKT ?wkt .
  VALUES ?pclass { "1" "1a" "1b" "2" "4" }
  FILTER(?area >= 20000000 && ?area <= 150000000000)
  FILTER NOT EXISTS { ?x osmkey:wikidata ?q }
  OPTIONAL { ?x osmkey:name ?name }
  OPTIONAL { ?x <https://www.openstreetmap.org/wiki/Key:name:en> ?name_en }
} LIMIT 12000"""

txt_np = qlever_tsv(q_np_wiki, "qlever_global_np_wiki_meta.tsv")
txt_pa = qlever_tsv(q_pa_wiki, "qlever_global_pa_wiki_meta.tsv")
txt_nw = qlever_tsv(q_pa_nowiki, "qlever_global_pa_nowiki_meta.tsv")

COORD_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
QID_RE = re.compile(r"(Q\d+)")

def clean_val(v):
    if not v: return ""
    v = v.split("^^")[0].strip().strip('"')
    return v

def parse_meta_tsv(txt, btype, has_qid=True):
    rows = []
    lines = txt.strip().splitlines()
    for ln in lines[1:]:
        parts = ln.split("\t")
        if has_qid and len(parts) >= 7:
            x, qid, nm, nmen, pc, area, wh = parts[:7]
        elif (not has_qid) and len(parts) >= 6:
            x, nm, nmen, pc, area, wh = parts[:6]
            qid = ""
        else:
            continue
        m_rel = re.search(r"relation/(\d+)", x)
        m_c = COORD_RE.search(wh)
        if not (m_rel and m_c):
            continue
        lon, lat = float(m_c.group(1)), float(m_c.group(2))
        if not (-180 <= lon <= 180 and -60 <= lat <= 80):
            continue
        try:
            area_km2 = float(clean_val(area)) / 1e6
        except Exception:
            continue
        q_clean = ""
        if qid:
            mq = QID_RE.search(qid)
            if mq: q_clean = mq.group(1)
        rows.append({
            "osm_rel_id": m_rel.group(1),
            "qid": q_clean,
            "has_wiki": bool(q_clean),
            "name_local": clean_val(nm),
            "name_en": clean_val(nmen) or clean_val(nm),
            "boundary_type": btype,
            "protect_class": clean_val(pc) or ("2" if btype == "national_park" else ""),
            "area_km2_approx": area_km2,
            "lon_approx": lon,
            "lat_approx": lat,
        })
    return pd.DataFrame(rows)

df_np = parse_meta_tsv(txt_np, "national_park", True)
df_pa = parse_meta_tsv(txt_pa, "protected_area", True)
df_nw = parse_meta_tsv(txt_nw, "protected_area", False)

cand = pd.concat([df_np, df_pa, df_nw], ignore_index=True)
# Deduplicate by osm_rel_id (preferring national_park / wiki-linked) and by non-empty qid
cand = cand.drop_duplicates(subset=["osm_rel_id"], keep="first")
has_q = cand[cand["qid"] != ""].drop_duplicates(subset=["qid"], keep="first")
no_q = cand[cand["qid"] == ""]
cand = pd.concat([has_q, no_q], ignore_index=True)

# Filter out obvious marine/oceanic/sea parks by name so terrestrial IUCN vertebrates are valid
MARINE_RE = re.compile(r"\b(marine|marino|marinha|maritime|reef|atoll|ocean|sea park|seamount|estuarine|pelagic)\b", re.I)
cand = cand[~cand["name_en"].fillna("").str.contains(MARINE_RE)].copy()
cand = cand[~cand["name_local"].fillna("").str.contains(MARINE_RE)].copy()
print(f"Raw deduplicated terrestrial OSM candidates: {len(cand)} (wiki={cand['has_wiki'].sum()}, no_wiki={(~cand['has_wiki']).sum()})", flush=True)

# 2. Spatial join onto Natural Earth 50m countries to assign exact Country + 6 Continents!
ne = gpd.read_file(NE_SHP)[["ADMIN", "CONTINENT", "ISO_A3", "geometry"]]
ne = ne[ne["CONTINENT"].isin(["Africa", "Asia", "Europe", "North America", "Oceania", "South America"])].copy()
pts = gpd.GeoDataFrame(cand, geometry=gpd.points_from_xy(cand["lon_approx"], cand["lat_approx"]), crs="EPSG:4326")
j = gpd.sjoin(pts, ne, how="inner", predicate="within").drop(columns=["index_right", "geometry"])
j = j.rename(columns={"ADMIN": "country", "CONTINENT": "continent", "ISO_A3": "iso_a3"})
# Normalize Mexico & Central America / Caribbean cleanly: keep Natural Earth 6 continents, merge Central America into South/Latin America OR keep NA/SA standard!
# Standard 6 inhabited continents (Natural Earth): Africa, Asia, Europe, North America, Oceania, South America!
print("\nCandidate pool by 6 continents (Wiki vs No-Wiki):")
print(j.groupby(["continent", "has_wiki"]).size().unstack(fill_value=0).to_string(), flush=True)

# Define institutional tier cleanly:
# Tier 1: Flagship_National_Park (boundary=national_park OR protect_class==2 with Wiki)
# Tier 2: Strict_Reserve_Wiki (protect_class in 1/1a/1b/3/4/5/6 with Wiki, not national_park)
# Tier 3: Strict_Reserve_NoWiki (no Wiki article, protect_class in 1/1a/1b/2/4)
def classify_tier(r):
    if not r["has_wiki"]:
        return "Strict_Reserve_NoWiki"
    if r["boundary_type"] == "national_park" or str(r["protect_class"]) == "2":
        return "Flagship_National_Park"
    return "Strict_Reserve_Wiki"

j["pa_tier"] = j.apply(classify_tier, axis=1)
print("\nCandidate pool by Continent x Institutional Tier:")
print(j.groupby(["continent", "pa_tier"]).size().unstack(fill_value=0).to_string(), flush=True)

# 3. Deterministic, country-balanced stratified selection (~240 per continent x 6 continents = ~1,440 OSM PAs + 120 China official NNRs -> N ~ 1,500-1,560!)
#    Within each (continent, pa_tier), sample evenly across countries (round-robin country sampling by area rank)
#    so NO single country dominates any continent and EVERY megadiverse nation is represented!
rng = np.random.default_rng(20261206)

def round_robin_select(sub_df, target_n, max_per_country=45):
    if len(sub_df) <= target_n:
        return sub_df.copy()
    # Group by country, shuffle deterministically inside each country, pick round-robin
    by_c = {}
    for c, grp in sub_df.groupby("country"):
        idx = grp.sort_values("osm_rel_id").index.to_numpy(copy=True)
        rng.shuffle(idx)
        by_c[c] = list(idx[:max_per_country])
    countries = sorted(by_c.keys())
    rng.shuffle(countries)
    picked = []
    while len(picked) < target_n:
        added = False
        for c in countries:
            if by_c[c] and len(picked) < target_n:
                picked.append(by_c[c].pop(0))
                added = True
        if not added:
            break
    return sub_df.loc[picked].copy()

# Exclude China from OSM pool because we add a crisp balanced 120-PA official China NNR subsample from Zenodo 14875797!
j_non_cn = j[j["country"] != "China"].copy()

selected_parts = []
quotas = {
    "Africa":        {"Flagship_National_Park": 140, "Strict_Reserve_Wiki": 55, "Strict_Reserve_NoWiki": 55},
    "South America": {"Flagship_National_Park": 140, "Strict_Reserve_Wiki": 55, "Strict_Reserve_NoWiki": 55},
    "Oceania":       {"Flagship_National_Park": 130, "Strict_Reserve_Wiki": 60, "Strict_Reserve_NoWiki": 60},
    "Asia":          {"Flagship_National_Park": 115, "Strict_Reserve_Wiki": 35, "Strict_Reserve_NoWiki": 30},  # +120 China NNRs = 300 Asia!
    "North America": {"Flagship_National_Park": 120, "Strict_Reserve_Wiki": 75, "Strict_Reserve_NoWiki": 55},
    "Europe":        {"Flagship_National_Park": 130, "Strict_Reserve_Wiki": 65, "Strict_Reserve_NoWiki": 55},
}

for cont, tmap in quotas.items():
    csub = j_non_cn[j_non_cn["continent"] == cont]
    cont_picks = []
    for tier, qn in tmap.items():
        tsub = csub[csub["pa_tier"] == tier]
        mpc = 75 if cont in ("Oceania", "North America") else 35
        pk = round_robin_select(tsub, qn, max_per_country=mpc)
        cont_picks.append(pk)
    # If any tier fell short (e.g., fewer NoWiki in Africa), top up from remaining PAs in that continent to ~250!
    picked_df = pd.concat(cont_picks, ignore_index=True)
    target_cont = sum(tmap.values())
    if len(picked_df) < target_cont:
        rem = csub[~csub["osm_rel_id"].isin(picked_df["osm_rel_id"])]
        need = target_cont - len(picked_df)
        if len(rem) > 0:
            topup = round_robin_select(rem, need, max_per_country=80)
            picked_df = pd.concat([picked_df, topup], ignore_index=True)
    selected_parts.append(picked_df)

sel_osm = pd.concat(selected_parts, ignore_index=True).drop_duplicates(subset=["osm_rel_id"])
print(f"\nSelected non-China OSM PAs: {len(sel_osm)} across {sel_osm['country'].nunique()} countries!")
print(sel_osm.groupby(["continent", "pa_tier"]).size().unstack(fill_value=0).to_string(), flush=True)

# 4. Batch-fetch FULL exact WKT geometries for our selected OSM relations from QLever (batches of 40!)
rel_ids = sel_osm["osm_rel_id"].tolist()
geom_cache_path = os.path.join(CACHE_DIR, "selected_osm_geoms_wkt.json")
geom_cache = {}
if os.path.exists(geom_cache_path):
    try:
        geom_cache = json.load(open(geom_cache_path, "r", encoding="utf-8"))
    except Exception:
        geom_cache = {}

missing_rels = [rid for rid in rel_ids if rid not in geom_cache]
print(f"\n[QLever] Fetching exact WKT geometries for {len(missing_rels)}/{len(rel_ids)} selected OSM relations...", flush=True)
t0 = time.time()
for bi in range(0, len(missing_rels), 30):
    batch = missing_rels[bi:bi+30]
    vals = " ".join(f"osmrel:{rid}" for rid in batch)
    qg = f"""PREFIX osmrel: <https://www.openstreetmap.org/relation/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
SELECT ?rel ?wkt WHERE {{
  VALUES ?rel {{ {vals} }}
  ?rel geo:hasGeometry/geo:asWKT ?wkt .
}}"""
    for att in range(3):
        try:
            rg = s.post(QLEVER_URL, data={"query": qg}, headers={"Accept": "text/tab-separated-values"}, timeout=90)
            if rg.status_code == 200:
                for ln in rg.text.strip().splitlines()[1:]:
                    pts_l = ln.split("\t")
                    if len(pts_l) >= 2:
                        m = re.search(r"relation/(\d+)", pts_l[0])
                        if m:
                            w_clean = pts_l[1].split("^^")[0].strip().strip('"')
                            # Simplify immediately if very dense (> 4000 chars) to keep GeoPackage lean & fast
                            try:
                                g = shp_wkt.loads(w_clean)
                                if not g.is_valid:
                                    g = g.buffer(0)
                                if len(w_clean) > 25000:
                                    g = g.simplify(0.001, preserve_topology=True)
                                if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty:
                                    geom_cache[m.group(1)] = g.wkt
                            except Exception:
                                pass
                break
        except Exception as e:
            print(f"  geom batch {bi} retry {att}: {e}", flush=True)
            time.sleep(2)
    if (bi // 30 + 1) % 8 == 0 or bi + 30 >= len(missing_rels):
        print(f"  geoms fetched: {min(bi+30, len(missing_rels))}/{len(missing_rels)} | valid={len(geom_cache)} ({time.time()-t0:.1f}s)", flush=True)
        with open(geom_cache_path, "w", encoding="utf-8") as cf:
            json.dump(geom_cache, cf)

with open(geom_cache_path, "w", encoding="utf-8") as cf:
    json.dump(geom_cache, cf)

# Build OSM GeoDataFrame
osm_records = []
for i, r in sel_osm.iterrows():
    rid = r["osm_rel_id"]
    w = geom_cache.get(rid)
    if not w:
        continue
    g = shp_wkt.loads(w)
    if not isinstance(g, (Polygon, MultiPolygon)) or g.is_empty:
        continue
    osm_records.append({
        "pa_id": f"G_{r['iso_a3']}_{rid}",
        "source_type": "OSM_QLever",
        "osm_rel_id": rid,
        "qid": r["qid"],
        "has_wiki": bool(r["has_wiki"]),
        "continent": r["continent"],
        "country": r["country"],
        "iso_a3": r["iso_a3"],
        "pa_tier": r["pa_tier"],
        "boundary_type": r["boundary_type"],
        "protect_class": str(r["protect_class"]),
        "is_5a": False,
        "is_whs": False,
        "name_en": r["name_en"],
        "name_local": r["name_local"],
        "geometry": g,
    })

osm_gdf = gpd.GeoDataFrame(osm_records, crs="EPSG:4326")

# 5. Add clean balanced 120-PA China official NNR subsample (ALL 37 5A/WHS + 43 Wiki-Visible Strict + 40 Wiki-Invisible Strict)
cn_all = gpd.read_file(CN_GPKG, layer="core_polygons")
cn_only = cn_all[cn_all["region"] == "China"].copy()
cn_5a = cn_only[cn_only["subregion_regime"] == "China_5A_WHS_Reserve"].sort_values("pa_id")
cn_sw = cn_only[(cn_only["subregion_regime"] == "China_Strict_NNR") & (cn_only["has_wiki"] == True)].sort_values("pa_id")
cn_sn = cn_only[(cn_only["subregion_regime"] == "China_Strict_NNR") & (cn_only["has_wiki"] == False)].sort_values("pa_id")
cn_sw_pick = cn_sw.iloc[rng.choice(len(cn_sw), size=min(43, len(cn_sw)), replace=False)]
cn_sn_pick = cn_sn.iloc[rng.choice(len(cn_sn), size=min(40, len(cn_sn)), replace=False)]
cn_sel = pd.concat([cn_5a, cn_sw_pick, cn_sn_pick], ignore_index=True)

cn_records = []
for _, r in cn_sel.iterrows():
    is_flag = (r["subregion_regime"] == "China_5A_WHS_Reserve")
    tier = "Flagship_National_Park" if (is_flag and bool(r["has_wiki"])) else ("Strict_Reserve_Wiki" if bool(r["has_wiki"]) else "Strict_Reserve_NoWiki")
    g = r["geometry"]
    if not g.is_valid:
        g = g.buffer(0)
    cn_records.append({
        "pa_id": f"G_CHN_{r['pa_id']}",
        "source_type": "China_Official_NNR",
        "osm_rel_id": "",
        "qid": str(r["qid"]) if pd.notna(r["qid"]) else "",
        "has_wiki": bool(r["has_wiki"]),
        "continent": "Asia",
        "country": "China",
        "iso_a3": "CHN",
        "pa_tier": tier,
        "boundary_type": "national_park" if is_flag else "protected_area",
        "protect_class": "2" if is_flag else "1a",
        "is_5a": bool(r["is_5a"]),
        "is_whs": bool(r["is_whs"]),
        "name_en": str(r["name_en"]),
        "name_local": str(r["name_local"]),
        "geometry": g,
    })

cn_gdf = gpd.GeoDataFrame(cn_records, crs="EPSG:4326")
master = pd.concat([osm_gdf, cn_gdf], ignore_index=True)
master = gpd.GeoDataFrame(master, crs="EPSG:4326")

# 6. Compute exact EPSG:6933 equal-area area_km2, centroids, AND exact 0-5 km external gateway_5km_rings!
ea = master.to_crs("EPSG:6933")
master["area_km2"] = (ea.geometry.area / 1e6).round(3)
# Drop any degenerate polygons < 5 km2 or > 300,000 km2 after exact projection
keep = (master["area_km2"] >= 5.0) & (master["area_km2"] <= 300000.0)
master = master[keep].reset_index(drop=True)
ea = master.to_crs("EPSG:6933")

cent_wgs = gpd.GeoSeries(ea.geometry.centroid, crs="EPSG:6933").to_crs("EPSG:4326")
master["lon"] = cent_wgs.x.round(5)
master["lat"] = cent_wgs.y.round(5)

# Exact 0-5 km external gateway ring = buffer(5000m) - core in EPSG:6933
gw_ea = ea.geometry.buffer(5000.0).difference(ea.geometry)
master["gateway_ring_area_km2"] = (gw_ea.area / 1e6).round(3)
gw_wgs = gpd.GeoSeries(gw_ea, crs="EPSG:6933").to_crs("EPSG:4326")
gw_gdf = gpd.GeoDataFrame({"pa_id": master["pa_id"], "continent": master["continent"], "country": master["country"], "geometry": gw_wgs}, crs="EPSG:4326")

# Write GeoPackage directly to E: and lean CSV to D:
if os.path.exists(OUT_GPKG):
    os.remove(OUT_GPKG)
master.to_file(OUT_GPKG, layer="core_polygons", driver="GPKG")
gw_gdf.to_file(OUT_GPKG, layer="gateway_5km_rings", driver="GPKG")

master.drop(columns=["geometry"]).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print(f"\n=== STEP B1 COMPLETE: N={len(master)} EXACT-POLYGON PAs ACROSS {master['continent'].nunique()} CONTINENTS & {master['country'].nunique()} COUNTRIES ===", flush=True)
print(master.groupby(["continent", "pa_tier"]).size().unstack(fill_value=0).to_string(), flush=True)
print("\nCountries per continent:", master.groupby("continent")["country"].nunique().to_dict(), flush=True)
print(f"GPKG -> {OUT_GPKG} ({os.path.getsize(OUT_GPKG)/1e6:.2f} MB)", flush=True)
print(f"CSV  -> {OUT_CSV}", flush=True)
