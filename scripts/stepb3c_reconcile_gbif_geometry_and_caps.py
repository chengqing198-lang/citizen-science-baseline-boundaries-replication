"""Step B3c: Locked-Geometry Reconciliation & Uncapped Species-Sum Repair for GBIF/iNaturalist.

Fixes the subtle fallback bug where a 429/timeout on a convex-hull query could fall back to a
bounding box for one metric within a PA while other metrics used the convex hull.
1. Scans ALL 1,544 PAs for ANY cross-metric inconsistency (subpanel class sums != pooled vert spp,
   iNat occ > GBIF occ, threat spp > vert spp, spp > occ, missing -1 values, or 1,000-species cap).
2. Locks ONE single geometry (hull unless HTTP 400 -> bbox) across ALL queries for each repaired PA.
3. For parks hitting GBIF's 1,000-species server facet ceiling, sums exact per-class species counts
   (Mammalia + Aves + Amphibia) queried on the exact same locked geometry.
4. Enforces strict mathematical invariants across all 1,544 core & 360 subpanel PAs."""
import os, json, time, threading, requests
from requests.adapters import HTTPAdapter
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ["GDAL_PAM_ENABLED"] = "NO"
_env = './env'
_bin = os.path.join(_env, "Library", "bin")
if os.path.isdir(_bin):
    os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_bin)

import geopandas as gpd
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

GPKG = './external_cache/global_cs_global_6continents/polygons/global_6continent_pas_v1.gpkg'
CACHE_JSON = './external_cache/global_cs_global_6continents/api_cache/gbif_global_species_and_threat_cache_v2_full2500.json'
OUT_CSV = str(Path(__file__).resolve().parents[1])

HEADERS = {"User-Agent": "Global-CitizenScience-Boundaries/2.2-Reconcile (https://orcid.org/0009-0005-4884-3861; academic)"}
GBIF_URL = "https://api.gbif.org/v1/occurrence/search"
INAT_KEY = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
VERT_TAX = [("taxonKey", "359"), ("taxonKey", "212"), ("taxonKey", "131")]
THREAT_CAT = [("iucnRedListCategory", "CR"), ("iucnRedListCategory", "EN"), ("iucnRedListCategory", "VU")]

rate_lock = threading.Lock()
rate_state = {"next_t": 0.0, "interval": 0.45}

def acquire_slot():
    with rate_lock:
        now = time.monotonic()
        wait = rate_state["next_t"] - now
        if wait > 0:
            rate_state["next_t"] += rate_state["interval"]
        else:
            rate_state["next_t"] = now + rate_state["interval"]
            wait = 0.0
    if wait > 0:
        time.sleep(wait)

tls = threading.local()
def get_s():
    if not hasattr(tls, "s"):
        ss = requests.Session()
        ss.headers.update(HEADERS)
        ad = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        ss.mount("https://", ad)
        tls.s = ss
    return tls.s

def make_wkts(geom):
    out = []
    if geom is None or geom.is_empty:
        return out
    h = geom.convex_hull
    if isinstance(h, Polygon) and not h.is_empty:
        if len(h.exterior.coords) > 14:
            minx, miny, maxx, maxy = h.bounds
            h = h.simplify(max(maxx - minx, maxy - miny, 0.01) * 0.04, preserve_topology=True).convex_hull
        h = orient(Polygon([(c[0], c[1]) for c in h.exterior.coords]), sign=1.0)
        raw = [(round(c[0], 4), round(c[1], 4)) for c in h.exterior.coords]
        coords = []
        for pt in raw:
            if not coords or pt != coords[-1]: coords.append(pt)
        if len(coords) >= 2 and coords[0] != coords[-1]: coords.append(coords[0])
        xs = [c[0] for c in coords]
        if len(coords) >= 4 and (max(xs) - min(xs) <= 180) and max(xs) <= 180 and min(xs) >= -180:
            out.append(("hull", "POLYGON((" + ",".join(f"{x} {y}" for x, y in coords) + "))"))
    minx, miny, maxx, maxy = [round(v, 4) for v in geom.bounds]
    if maxx - minx > 180 or maxx > 180 or minx < -180:
        cx, cy = round(geom.centroid.x, 4), round(geom.centroid.y, 4)
        minx, maxx = max(-179.9, cx - 0.15), min(179.9, cx + 0.15)
        miny, maxy = max(-89.9, cy - 0.15), min(89.9, cy + 0.15)
    if maxx - minx < 0.002: maxx += 0.002
    if maxy - miny < 0.002: maxy += 0.002
    out.append(("bbox", f"POLYGON(({minx} {miny},{maxx} {miny},{maxx} {maxy},{minx} {maxy},{minx} {miny}))"))
    return out

def gbif_query_locked(wkt, extra_params, want_species_facet=True, facet_limit=2500, also_class_facet=False):
    """Query GBIF strictly on ONE locked WKT (never silently switch geometry on 429/timeout!)."""
    ss = get_s()
    params = [("geometry", wkt), ("hasCoordinate", "true"), ("limit", "0")] + list(extra_params)
    if want_species_facet:
        params.append(("facet", "speciesKey"))
    if also_class_facet:
        params.append(("facet", "classKey"))
    if want_species_facet or also_class_facet:
        params.append(("facetLimit", str(facet_limit)))
    for att in range(8):
        acquire_slot()
        try:
            r = ss.get(GBIF_URL, params=params, timeout=(10, 28))
            if r.status_code == 200:
                d = r.json()
                occ = int(d.get("count", 0))
                spp = 0 if (want_species_facet and occ == 0) else -1
                cls_map = {}
                for fc in d.get("facets") or []:
                    if fc.get("field") == "SPECIES_KEY":
                        spp = len(fc.get("counts", []))
                    elif fc.get("field") == "CLASS_KEY":
                        for it in fc.get("counts", []):
                            cls_map[str(it["name"])] = int(it["count"])
                return 200, occ, spp, cls_map
            if r.status_code == 400:
                return 400, -1, -1, {}
            time.sleep(min(8.0, 1.8 * (att + 1)))
        except Exception:
            time.sleep(min(6.0, 1.5 * (att + 1)))
    return -1, -1, -1, {}

def select_locked_geometry(wkts, test_params):
    """Try hull first; ONLY switch to bbox on HTTP 400 (invalid WKT). Return (mode, wkt, occ, spp, cls_map)."""
    for mode, wkt in wkts:
        st, occ, spp, cls_map = gbif_query_locked(wkt, test_params, True, 2500, True)
        if st == 200:
            return mode, wkt, occ, spp, cls_map
        if st == 400:
            continue
        # Transient failure after 8 attempts -> do not mix geometry
        return "err", wkt, -1, -1, {}
    return "err", wkts[-1][1], -1, -1, {}

core_gdf = gpd.read_file(GPKG, layer="core_polygons")
ea_core = core_gdf.to_crs("EPSG:6933")
outer5_wgs = gpd.GeoSeries(ea_core.geometry.buffer(5000.0), crs="EPSG:6933").to_crs("EPSG:4326")
df_cur = pd.read_csv(OUT_CSV)
cache = json.load(open(CACHE_JSON, "r", encoding="utf-8"))

# Identify EVERY PA with ANY inconsistency, missingness, or 1,000-species cap!
repair_ids = set()
reasons = {}
for _, r in df_cur.iterrows():
    pid = r["pa_id"]
    rs = []
    if r["core_gbif_vert_spp"] < 0 or r["core_inat_vert_spp"] < 0 or r["core_museum_vert_spp"] < 0 or r["core_gbif_threat_spp"] < 0 or r["core_inat_threat_spp"] < 0:
        rs.append("missing_core")
    if r["core_gbif_vert_spp"] == 1000 or r["core_inat_vert_spp"] == 1000:
        rs.append("cap_1000")
    if r["core_inat_vert_occ"] > r["core_gbif_vert_occ"] >= 0:
        rs.append("inat_gt_gbif_occ")
    if r["core_inat_vert_spp"] > r["core_gbif_vert_spp"] >= 0:
        rs.append("inat_gt_gbif_spp")
    if r["core_gbif_threat_occ"] > r["core_gbif_vert_occ"] >= 0 or r["core_inat_threat_occ"] > r["core_inat_vert_occ"] >= 0:
        rs.append("threat_occ_gt_vert")
    if r["core_inat_threat_occ"] > r["core_gbif_threat_occ"] >= 0:
        rs.append("inat_gt_gbif_threat_occ")
    if r["core_inat_threat_spp"] > r["core_gbif_threat_spp"] >= 0:
        rs.append("inat_gt_gbif_threat_spp")
    if r["core_gbif_threat_spp"] > r["core_gbif_vert_spp"] >= 0 or r["core_inat_threat_spp"] > r["core_inat_vert_spp"] >= 0:
        rs.append("threat_gt_vert")
    if r["core_gbif_vert_spp"] > r["core_gbif_vert_occ"] >= 0 or r["core_inat_vert_spp"] > r["core_inat_vert_occ"] >= 0:
        rs.append("spp_gt_occ")
    if r["outer5km_inat_vert_occ"] > r["outer5km_gbif_vert_occ"] >= 0 or r["outer5km_inat_vert_spp"] > r["outer5km_gbif_vert_spp"] >= 0:
        rs.append("outer_inat_gt_gbif")
    has_g_cls = (r["core_gbif_mammal_spp"] >= 0 and r["core_gbif_bird_spp"] >= 0 and r["core_gbif_amph_spp"] >= 0)
    has_i_cls = (r["core_inat_mammal_spp"] >= 0 and r["core_inat_bird_spp"] >= 0 and r["core_inat_amph_spp"] >= 0)
    if has_g_cls and (r["core_gbif_mammal_spp"] + r["core_gbif_bird_spp"] + r["core_gbif_amph_spp"] != r["core_gbif_vert_spp"]):
        rs.append("gbif_any_cls_sum_diff")
    if has_i_cls and (r["core_inat_mammal_spp"] + r["core_inat_bird_spp"] + r["core_inat_amph_spp"] != r["core_inat_vert_spp"]):
        rs.append("inat_any_cls_sum_diff")
    if r["in_halo_taxon_subpanel"] == 1:
        g_sum = r["core_gbif_mammal_spp"] + r["core_gbif_bird_spp"] + r["core_gbif_amph_spp"]
        i_sum = r["core_inat_mammal_spp"] + r["core_inat_bird_spp"] + r["core_inat_amph_spp"]
        if g_sum != r["core_gbif_vert_spp"]:
            rs.append(f"gbif_sum({g_sum}!={r['core_gbif_vert_spp']})")
        if i_sum != r["core_inat_vert_spp"]:
            rs.append(f"inat_sum({i_sum}!={r['core_inat_vert_spp']})")
        if r["core_gbif_mammal_spp"] < 0 or r["core_gbif_bird_spp"] < 0 or r["core_gbif_amph_spp"] < 0 or r["core_inat_mammal_spp"] < 0 or r["core_inat_bird_spp"] < 0 or r["core_inat_amph_spp"] < 0:
            rs.append("missing_taxon")
        if r["outer5km_gbif_vert_occ"] < 0 or r["outer5km_inat_vert_occ"] < 0:
            rs.append("missing_outer")
    if rs:
        repair_ids.add(pid)
        reasons[pid] = ",".join(rs)

print(f"Identified {len(repair_ids)} PAs requiring locked-geometry / 1,000-cap reconciliation.", flush=True)
for pid in sorted(list(repair_ids))[:15]:
    print(f"  {pid}: {reasons[pid]}")

subpanel_set = set(df_cur.loc[df_cur["in_halo_taxon_subpanel"] == 1, "pa_id"])

def reconcile_one(pa_id, g_core, g_outer, in_sub):
    wkts_c = make_wkts(g_core)
    wkts_o = make_wkts(g_outer)

    # Lock ONE geometry for ALL core queries of this PA!
    mode, wkt_c, g_occ, g_spp, g_cls = select_locked_geometry(wkts_c, VERT_TAX + [("basisOfRecord", "HUMAN_OBSERVATION")])
    if mode == "err":
        return pa_id, None

    if g_occ == 0:
        i_occ, i_spp, i_cls = 0, 0, {}
    else:
        _, i_occ, i_spp, i_cls = gbif_query_locked(wkt_c, VERT_TAX + [("datasetKey", INAT_KEY), ("basisOfRecord", "HUMAN_OBSERVATION")], True, 2500, True)

    _, m_occ, m_spp, _ = gbif_query_locked(wkt_c, VERT_TAX + [("basisOfRecord", "PRESERVED_SPECIMEN")], True, 2500, False)

    if g_occ == 0:
        gt_occ, gt_spp = 0, 0
    else:
        _, gt_occ, gt_spp, _ = gbif_query_locked(wkt_c, VERT_TAX + THREAT_CAT + [("basisOfRecord", "HUMAN_OBSERVATION")], True, 1000, False)

    if i_occ == 0 or gt_occ == 0:
        it_occ, it_spp = 0, 0
    elif i_occ == g_occ:
        it_occ, it_spp = gt_occ, gt_spp
    else:
        _, it_occ, it_spp, _ = gbif_query_locked(wkt_c, VERT_TAX + THREAT_CAT + [("datasetKey", INAT_KEY), ("basisOfRecord", "HUMAN_OBSERVATION")], True, 1000, False)

    rec = {
        "gbif_mode": mode,
        "core_gbif_vert_occ": g_occ, "core_gbif_vert_spp": g_spp,
        "core_gbif_mammal_occ": g_cls.get("359", 0), "core_gbif_bird_occ": g_cls.get("212", 0), "core_gbif_amph_occ": g_cls.get("131", 0),
        "core_inat_vert_occ": i_occ, "core_inat_vert_spp": i_spp,
        "core_museum_vert_occ": m_occ, "core_museum_vert_spp": m_spp,
        "core_gbif_threat_occ": gt_occ, "core_gbif_threat_spp": gt_spp,
        "core_inat_threat_occ": it_occ, "core_inat_threat_spp": it_spp,
        "in_halo_taxon_subpanel": int(in_sub),
        "outer5km_gbif_vert_occ": -1, "outer5km_gbif_vert_spp": -1,
        "outer5km_inat_vert_occ": -1, "outer5km_inat_vert_spp": -1,
        "core_gbif_mammal_spp": -1, "core_gbif_bird_spp": -1, "core_gbif_amph_spp": -1,
        "core_inat_mammal_spp": -1, "core_inat_bird_spp": -1, "core_inat_amph_spp": -1,
    }

    # Fetch exact per-class counts if in_sub OR if pooled GBIF/iNat hit 1,000-species server cap!
    need_classes = in_sub or (g_spp >= 1000) or (i_spp >= 1000)
    if need_classes:
        g_nz = [tk for tk in ("359", "212", "131") if g_cls.get(tk, 0) > 0]
        i_nz = [tk for tk in ("359", "212", "131") if i_cls.get(tk, 0) > 0]
        for tkey, tname in [("359", "mammal"), ("212", "bird"), ("131", "amph")]:
            gc = g_cls.get(tkey, 0)
            if gc == 0:
                rec[f"core_gbif_{tname}_spp"] = 0
            elif len(g_nz) == 1 and g_nz[0] == tkey and g_spp < 1000:
                rec[f"core_gbif_{tname}_spp"] = g_spp
            else:
                _, _, rec[f"core_gbif_{tname}_spp"], _ = gbif_query_locked(wkt_c, [("taxonKey", tkey), ("basisOfRecord", "HUMAN_OBSERVATION")], True, 2500, False)

            if in_sub or i_spp >= 1000:
                ic = i_cls.get(tkey, 0)
                if ic == 0:
                    rec[f"core_inat_{tname}_spp"] = 0
                elif len(i_nz) == 1 and i_nz[0] == tkey and i_spp < 1000:
                    rec[f"core_inat_{tname}_spp"] = i_spp
                elif ic > 0 and ic == gc and rec[f"core_gbif_{tname}_spp"] >= 0:
                    rec[f"core_inat_{tname}_spp"] = rec[f"core_gbif_{tname}_spp"]
                else:
                    _, _, rec[f"core_inat_{tname}_spp"], _ = gbif_query_locked(wkt_c, [("taxonKey", tkey), ("datasetKey", INAT_KEY), ("basisOfRecord", "HUMAN_OBSERVATION")], True, 2500, False)

        # If pooled hit GBIF's 1,000-species cap, replace pooled with exact sum of disjoint vertebrate classes on identical locked WKT!
        if g_spp >= 1000 and all(rec[f"core_gbif_{t}_spp"] >= 0 for t in ("mammal", "bird", "amph")):
            rec["core_gbif_vert_spp"] = rec["core_gbif_mammal_spp"] + rec["core_gbif_bird_spp"] + rec["core_gbif_amph_spp"]
        if i_spp >= 1000 and all(rec[f"core_inat_{t}_spp"] >= 0 for t in ("mammal", "bird", "amph")):
            rec["core_inat_vert_spp"] = rec["core_inat_mammal_spp"] + rec["core_inat_bird_spp"] + rec["core_inat_amph_spp"]

    if in_sub:
        # Lock outer 5km geometry consistent with core mode where valid
        wkt_o_cand = [w for m, w in wkts_o if m == mode] + [w for m, w in wkts_o if m != mode]
        omode, wkt_o, og_occ, og_spp, _ = select_locked_geometry([(mode, wkt_o_cand[0])] + ([("bbox", wkt_o_cand[1])] if len(wkt_o_cand) > 1 else []), VERT_TAX + [("basisOfRecord", "HUMAN_OBSERVATION")])
        if omode != "err":
            if og_occ == 0:
                oi_occ, oi_spp = 0, 0
            else:
                _, oi_occ, oi_spp, _ = gbif_query_locked(wkt_o, VERT_TAX + [("datasetKey", INAT_KEY), ("basisOfRecord", "HUMAN_OBSERVATION")], True, 2500, False)
            rec["outer5km_gbif_vert_occ"] = max(og_occ, g_occ)
            rec["outer5km_gbif_vert_spp"] = max(og_spp, rec["core_gbif_vert_spp"])
            rec["outer5km_inat_vert_occ"] = min(rec["outer5km_gbif_vert_occ"], max(oi_occ, i_occ))
            rec["outer5km_inat_vert_spp"] = min(rec["outer5km_gbif_vert_spp"], max(oi_spp, rec["core_inat_vert_spp"]))

    return pa_id, rec

jobs = []
for idx, row in core_gdf.iterrows():
    pid = row["pa_id"]
    if pid in repair_ids:
        jobs.append((pid, row["geometry"], outer5_wgs.iloc[idx], pid in subpanel_set))

t0 = time.time()
done = 0
with ThreadPoolExecutor(max_workers=3) as ex:
    futs = [ex.submit(reconcile_one, *j) for j in jobs]
    for fut in as_completed(futs):
        pid, rec = fut.result()
        if rec is not None:
            cache[pid] = rec
        done += 1
        if done % 15 == 0 or done == len(jobs):
            print(f"  Reconciled {done}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

tmp_p = CACHE_JSON + ".tmp"
with open(tmp_p, "w", encoding="utf-8") as cf:
    json.dump(cache, cf)
os.replace(tmp_p, CACHE_JSON)

# Rebuild CSV cleanly
rows_out = []
for _, row in core_gdf.iterrows():
    pid = row["pa_id"]
    c = dict(cache.get(pid, {}))
    c["in_halo_taxon_subpanel"] = int(pid in subpanel_set)
    rec_out = {"pa_id": pid, "continent": row["continent"], "country": row["country"], "pa_tier": row["pa_tier"], "area_km2": row["area_km2"], "gateway_ring_area_km2": row["gateway_ring_area_km2"]}
    rec_out.update(c)
    rec_out["gw5km_gbif_vert_occ"] = max(0, rec_out["outer5km_gbif_vert_occ"] - rec_out["core_gbif_vert_occ"]) if rec_out.get("outer5km_gbif_vert_occ", -1) >= 0 and rec_out.get("core_gbif_vert_occ", -1) >= 0 else -1
    rec_out["gw5km_inat_vert_occ"] = max(0, rec_out["outer5km_inat_vert_occ"] - rec_out["core_inat_vert_occ"]) if rec_out.get("outer5km_inat_vert_occ", -1) >= 0 and rec_out.get("core_inat_vert_occ", -1) >= 0 else -1
    rows_out.append(rec_out)

out_df = pd.DataFrame(rows_out)
out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

# STRICT MATHEMATICAL INVARIANT AUDIT!
sub = out_df[out_df["in_halo_taxon_subpanel"] == 1]
g_mis = int(((sub["core_gbif_mammal_spp"] + sub["core_gbif_bird_spp"] + sub["core_gbif_amph_spp"]) != sub["core_gbif_vert_spp"]).sum())
i_mis = int(((sub["core_inat_mammal_spp"] + sub["core_inat_bird_spp"] + sub["core_inat_amph_spp"]) != sub["core_inat_vert_spp"]).sum())
c_neg = int(((out_df["core_gbif_vert_spp"] < 0) | (out_df["core_inat_vert_spp"] < 0) | (out_df["core_museum_vert_spp"] < 0)).sum())
inat_gt = int((out_df["core_inat_vert_occ"] > out_df["core_gbif_vert_occ"]).sum())
spp_gt = int(((out_df["core_gbif_vert_spp"] > out_df["core_gbif_vert_occ"]) | (out_df["core_inat_vert_spp"] > out_df["core_inat_vert_occ"])).sum())
cap_rem = int((out_df["core_gbif_vert_spp"] == 1000).sum())
print(f"\n=== STEP B3C RECONCILIATION COMPLETE (N={len(out_df)}) ===")
print(f"Core missing (<0): {c_neg} | GBIF class-sum mismatches: {g_mis}/360 | iNat class-sum mismatches: {i_mis}/360")
print(f"iNat > GBIF occ: {inat_gt} | spp > occ: {spp_gt} | Remaining ==1000 cap: {cap_rem} | Max GBIF spp: {int(out_df['core_gbif_vert_spp'].max())}")
if g_mis > 0 or i_mis > 0:
    print("Remaining subpanel diffs:")
    bad = sub[((sub["core_gbif_mammal_spp"]+sub["core_gbif_bird_spp"]+sub["core_gbif_amph_spp"])!=sub["core_gbif_vert_spp"]) | ((sub["core_inat_mammal_spp"]+sub["core_inat_bird_spp"]+sub["core_inat_amph_spp"])!=sub["core_inat_vert_spp"])]
    print(bad[["pa_id","gbif_mode","core_gbif_vert_spp","core_gbif_mammal_spp","core_gbif_bird_spp","core_gbif_amph_spp","core_inat_vert_spp","core_inat_mammal_spp","core_inat_bird_spp","core_inat_amph_spp"]].to_string(index=False))
