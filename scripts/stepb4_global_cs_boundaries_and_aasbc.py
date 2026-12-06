"""Step B4: Complete Six-Continent Citizen-Science Baseline Boundaries, Taxonomic & Threatened-Species
Completeness Cliffs, Core-vs-Gateway Halo Falsification, and Attention-Aware Spatial Bias Correction
(AASBC) Spatial-Block Cross-Validation Benchmark (N ~ 1,544 exact PAs across 6 continents & 143 countries).

Pure local CPU (0.00 CU); GDAL_PAM_ENABLED=NO; deterministic seed=20261206; direct final file writes."""
import os, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

os.environ["GDAL_PAM_ENABLED"] = "NO"
warnings.filterwarnings("ignore")

ROOT = str(Path(__file__).resolve().parents[1])
CAT_CSV = os.path.join(ROOT, "01_global_catalog", "global_6continent_pa_catalog_v1.csv")
RAST_CSV = os.path.join(ROOT, "02_raw_extracted_metrics", "global_pa_rasters_and_osm.csv")
ATT_CSV = os.path.join(ROOT, "02_raw_extracted_metrics", "global_pa_multilingual_attention.csv")
GBIF_CSV = os.path.join(ROOT, "02_raw_extracted_metrics", "global_pa_gbif_species_completeness.csv")
OUT_DIR = os.path.join(ROOT, "04_results_tables")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 20261206

# 1. Load & exact 1:1 merge
cat = pd.read_csv(CAT_CSV)
rast = pd.read_csv(RAST_CSV)
att = pd.read_csv(ATT_CSV)
gbif = pd.read_csv(GBIF_CSV)

att_keep = [c for c in att.columns if c != "qid"]
gbif_keep = [c for c in gbif.columns if c not in ("continent", "country", "pa_tier", "area_km2", "gateway_ring_area_km2")]
df = cat.merge(rast, on="pa_id", how="left") \
        .merge(att[att_keep], on="pa_id", how="left") \
        .merge(gbif[gbif_keep], on="pa_id", how="left")

assert len(df) == len(cat) and df["pa_id"].nunique() == len(cat), "Merge integrity check failed!"

# Ensure zero-threatened / zero-endemic high-latitude terrestrial cells (outside amphibian sub-layer extent) are 0.0, NOT NaN!
has_bio = df[["iucn_mammals_all_mean", "iucn_birds_all_mean", "iucn_amphibians_all_mean"]].notna().any(axis=1)
for c in [
    "iucn_mammals_all_mean", "iucn_birds_all_mean", "iucn_amphibians_all_mean",
    "iucn_mammals_threatened_mean", "iucn_birds_threatened_mean", "iucn_amphibians_threatened_mean",
    "iucn_mammals_endemic_mean", "iucn_birds_endemic_mean", "iucn_amphibians_endemic_mean",
]:
    df.loc[has_bio & df[c].isna(), c] = 0.0
df["iucn_vertebrates_mean"] = df["iucn_mammals_all_mean"] + df["iucn_birds_all_mean"] + df["iucn_amphibians_all_mean"]
df["iucn_threatened_mean"] = df["iucn_mammals_threatened_mean"] + df["iucn_birds_threatened_mean"] + df["iucn_amphibians_threatened_mean"]
df["iucn_endemic_mean"] = df["iucn_mammals_endemic_mean"] + df["iucn_birds_endemic_mean"] + df["iucn_amphibians_endemic_mean"]

# Clean negative GBIF sentinels strictly to NaN!
gbif_num_cols = [c for c in gbif_keep if c not in ("pa_id", "gbif_mode", "in_600_subpanel", "in_halo_taxon_subpanel")]
for c in gbif_num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df[c] < 0, c] = np.nan

# Harmonize WHS, GDP, Attention (0 for Wiki-invisible reserves)
df["is_whs_harmonized"] = ((df["is_whs"] == True) | (df["wd_is_whs"] == True)).astype(int)
df["is_flagship_np"] = (df["pa_tier"] == "Flagship_National_Park").astype(int)
df["is_wiki_int"] = (df["has_wiki"] == True).astype(int)
df["gdp_pc_ppp_harmonized"] = df["subnational_adm2_gdp_pc_ppp_2022_core"].fillna(df["national_gdp_pc_ppp_2023"])
df["views_2325_zero"] = df["all_lang_views_2023_2025"].fillna(0.0)
df["views_1925_zero"] = df["all_lang_views_2019_2025"].fillna(0.0)
df["views_2019_zero"] = df["all_lang_views_2019_precovid"].fillna(0.0)
df["local_views_2325_zero"] = df["local_lang_views_2023_2025"].fillna(0.0)
df["log_views_2325"] = np.log1p(df["views_2325_zero"])
df["log_views_1925"] = np.log1p(df["views_1925_zero"])
df["log_views_2019"] = np.log1p(df["views_2019_zero"])
df["log_local_views"] = np.log1p(df["local_views_2325_zero"])
df["log_wiki_langs"] = np.log1p(df["n_wiki_langs_total"].fillna(0.0))

# Standard controls & spatial block
df["log_area_km2"] = np.log(df["area_km2"].clip(lower=0.1))
df["log_travel_time_min"] = np.log1p(df["travel_time_50k_core_mean_min"].clip(lower=0))
df["log_gdp_2022"] = np.log(df["gdp_pc_ppp_harmonized"].clip(lower=100))
df["log_elev_sd"] = np.log1p(df["elev_core_sd_m"].clip(lower=0))
df["abs_lat"] = df["lat"].abs()
df["log_tourism_core"] = np.log1p(df["osm_core_tourism_total"].fillna(0).clip(lower=0))
df["log_hotels_core"] = np.log1p(df["osm_core_tourism_hotel_resort"].fillna(0).clip(lower=0))
df["log_road_km"] = np.log1p(df["osm_core_major_road_km"].clip(lower=0))
df["log_trail_km"] = np.log1p(df["osm_core_hiking_trail_km"].clip(lower=0))
df["spatial_block_5deg"] = df.apply(lambda r: f"{int(np.floor(r['lat']/5.0))}_{int(np.floor(r['lon']/5.0))}", axis=1)
df["macro_hemisphere"] = np.where(df["continent"].isin(["Europe", "North America", "Oceania"]), "Global_North", "Global_South")

# Occurrence densities & Species Inventory Completeness (S_obs / S_IUCN)
df["gbif_vert_occ_per_km2"] = df["core_gbif_vert_occ"] / df["area_km2"]
df["inat_vert_occ_per_km2"] = df["core_inat_vert_occ"] / df["area_km2"]
df["museum_vert_occ_per_km2"] = df["core_museum_vert_occ"] / df["area_km2"]
df["log_gbif_occ_km2"] = np.log1p(df["gbif_vert_occ_per_km2"])
df["log_inat_occ_km2"] = np.log1p(df["inat_vert_occ_per_km2"])
df["log_museum_occ_km2"] = np.log1p(df["museum_vert_occ_per_km2"])
df["log_gbif_vert_spp"] = np.log1p(df["core_gbif_vert_spp"])
df["log_inat_vert_spp"] = np.log1p(df["core_inat_vert_spp"])
df["log_museum_vert_spp"] = np.log1p(df["core_museum_vert_spp"])
df["log_gbif_threat_spp"] = np.log1p(df["core_gbif_threat_spp"])
df["log_inat_threat_spp"] = np.log1p(df["core_inat_threat_spp"])

# Completeness ratios (guarding denominators >= 1 species)
v_den = df["iucn_vertebrates_mean"].where(df["iucn_vertebrates_mean"] >= 5.0)
t_den = df["iucn_threatened_mean"].where(df["iucn_threatened_mean"] >= 1.0)
df["completeness_gbif_vert"] = df["core_gbif_vert_spp"] / v_den
df["completeness_inat_vert"] = df["core_inat_vert_spp"] / v_den
df["completeness_museum_vert"] = df["core_museum_vert_spp"] / v_den
df["completeness_gbif_threat"] = df["core_gbif_threat_spp"] / t_den
df["completeness_inat_threat"] = df["core_inat_threat_spp"] / t_den

# Taxon-specific completeness on 600-PA subpanel
for tx, iucn_c in [("mammal", "iucn_mammals_all_mean"), ("bird", "iucn_birds_all_mean"), ("amph", "iucn_amphibians_all_mean")]:
    den = df[iucn_c].where(df[iucn_c] >= 1.0)
    df[f"completeness_gbif_{tx}"] = df[f"core_gbif_{tx}_spp"] / den
    df[f"completeness_inat_{tx}"] = df[f"core_inat_{tx}_spp"] / den

# Core vs 0-5km Gateway Halo metrics (on 600-PA subpanel)
df["gw5km_gbif_occ_per_km2"] = df["gw5km_gbif_vert_occ"] / df["gateway_ring_area_km2"]
df["gw5km_inat_occ_per_km2"] = df["gw5km_inat_vert_occ"] / df["gateway_ring_area_km2"]
df["halo_gbif_logratio"] = np.log((df["gbif_vert_occ_per_km2"] + 0.01) / (df["gw5km_gbif_occ_per_km2"] + 0.01))
df["halo_inat_logratio"] = np.log((df["inat_vert_occ_per_km2"] + 0.01) / (df["gw5km_inat_occ_per_km2"] + 0.01))
df["halo_gbif_spp_retention"] = df["core_gbif_vert_spp"] / df["outer5km_gbif_vert_spp"].where(df["outer5km_gbif_vert_spp"] >= 1)
df["halo_inat_spp_retention"] = df["core_inat_vert_spp"] / df["outer5km_inat_vert_spp"].where(df["outer5km_inat_vert_spp"] >= 1)

# Standardized IUCN priority metrics
for raw, zc in [("iucn_vertebrates_mean", "z_iucn_vert"), ("iucn_threatened_mean", "z_iucn_threat"), ("iucn_endemic_mean", "z_iucn_endem")]:
    s_v = df[raw]
    df[zc] = (s_v - s_v.mean()) / s_v.std(ddof=0)
raw_cons = 0.5 * df["z_iucn_threat"] + 0.5 * df["z_iucn_endem"]
df["z_iucn_conservation_priority"] = (raw_cons - raw_cons.mean()) / raw_cons.std(ddof=0)

# Save Master Panel
panel_csv = os.path.join(OUT_DIR, "global_6continent_master_panel_1544.csv")
df.to_csv(panel_csv, index=False, encoding="utf-8-sig")
try:
    df.to_parquet(os.path.join(OUT_DIR, "global_6continent_master_panel_1544.parquet"), index=False)
except Exception:
    pass
print(f"Saved Master Panel: N={len(df)} | Continents={df['continent'].nunique()} | Countries={df['country'].nunique()}", flush=True)

# -------------------------------------------------------------------------
# TABLE B1: 6-CONTINENT x INSTITUTIONAL TIER SPECIES COMPLETENESS & CLIFFS
# -------------------------------------------------------------------------
b1_rows = []
for grp_type, grp_col, vals in [
    ("Global", None, ["ALL"]),
    ("Hemisphere", "macro_hemisphere", ["Global_North", "Global_South"]),
    ("Continent", "continent", sorted(df["continent"].unique())),
    ("Tier", "pa_tier", ["Flagship_National_Park", "Strict_Reserve_Wiki", "Strict_Reserve_NoWiki"]),
]:
    for val in vals:
        sub = df if grp_col is None else df[df[grp_col] == val]
        b1_rows.append({
            "group_type": grp_type, "group": val, "N": len(sub), "n_countries": int(sub["country"].nunique()),
            "pct_wiki": round(100 * sub["is_wiki_int"].mean(), 1),
            "med_views_2325": round(float(sub["views_2325_zero"].median()), 1),
            "med_iucn_vert": round(float(sub["iucn_vertebrates_mean"].median()), 1),
            "med_iucn_threat": round(float(sub["iucn_threatened_mean"].median()), 1),
            "med_gbif_vert_spp": round(float(sub["core_gbif_vert_spp"].median()), 1),
            "med_inat_vert_spp": round(float(sub["core_inat_vert_spp"].median()), 1),
            "med_museum_vert_spp": round(float(sub["core_museum_vert_spp"].median()), 1),
            "med_comp_gbif_vert": round(float(sub["completeness_gbif_vert"].median()), 6),
            "med_comp_inat_vert": round(float(sub["completeness_inat_vert"].median()), 6),
            "mean_comp_inat_vert": round(float(sub["completeness_inat_vert"].mean()), 6),
            "med_comp_museum_vert": round(float(sub["completeness_museum_vert"].median()), 6),
            "med_comp_gbif_threat": round(float(sub["completeness_gbif_threat"].median()), 6),
            "med_comp_inat_threat": round(float(sub["completeness_inat_threat"].median()), 6),
            "pct_inat_lt10_occ": round(float(100 * (sub["core_inat_vert_occ"].dropna() < 10).mean()), 1),
            "pct_gbif_lt10_occ": round(float(100 * (sub["core_gbif_vert_occ"].dropna() < 10).mean()), 1),
            "pct_inat_zero_threat_spp": round(float(100 * (sub["core_inat_threat_spp"].dropna() == 0).mean()), 1),
            "pct_gbif_zero_threat_spp": round(float(100 * (sub["core_gbif_threat_spp"].dropna() == 0).mean()), 1),
        })

# Within-continent Flagship NP vs Strict Reserve completeness cliffs!
cliff_rows = []
for cont in ["ALL"] + sorted(df["continent"].unique()):
    sub = df if cont == "ALL" else df[df["continent"] == cont]
    fnp = sub[sub["pa_tier"] == "Flagship_National_Park"]
    str_all = sub[sub["pa_tier"] != "Flagship_National_Park"]
    str_nw = sub[sub["pa_tier"] == "Strict_Reserve_NoWiki"]
    for metric in ["completeness_inat_vert", "completeness_gbif_vert", "completeness_inat_threat", "completeness_gbif_threat", "completeness_museum_vert", "iucn_threatened_mean"]:
        a = fnp[metric].dropna()
        b = str_all[metric].dropna()
        c = str_nw[metric].dropna()
        u_ab, p_ab = stats.mannwhitneyu(a, b) if (len(a) >= 5 and len(b) >= 5) else (np.nan, np.nan)
        u_ac, p_ac = stats.mannwhitneyu(a, c) if (len(a) >= 5 and len(c) >= 5) else (np.nan, np.nan)
        cliff_rows.append({
            "continent": cont, "metric": metric,
            "n_flagship": len(a), "n_strict_all": len(b), "n_strict_nowiki": len(c),
            "med_flagship": round(float(a.median()), 4), "med_strict_all": round(float(b.median()), 4), "med_strict_nowiki": round(float(c.median()), 4),
            "fold_flagship_vs_strict_all": round(float(a.median() / b.median()), 2) if b.median() > 0 else np.nan,
            "fold_flagship_vs_nowiki": round(float(a.median() / c.median()), 2) if c.median() > 0 else np.nan,
            "mean_fold_flagship_vs_nowiki": round(float(a.mean() / c.mean()), 2) if c.mean() > 0 else np.nan,
            "mw_p_vs_strict_all": float(p_ab), "mw_p_vs_nowiki": float(p_ac),
        })

pd.DataFrame(b1_rows).to_csv(os.path.join(OUT_DIR, "tableB1_global_6continent_completeness.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(cliff_rows).to_csv(os.path.join(OUT_DIR, "tableB1b_within_continent_brand_cliffs.csv"), index=False, encoding="utf-8-sig")

# -------------------------------------------------------------------------
# TABLE B2: PRIORITIZATION FAILURE & TOP-20% MISS RATE (OCCURRENCE vs SPECIES!)
# -------------------------------------------------------------------------
b2_rows = []
for sname, sub in [("GLOBAL_ALL", df), ("Global_North", df[df["macro_hemisphere"] == "Global_North"]), ("Global_South", df[df["macro_hemisphere"] == "Global_South"])] + [(c, df[df["continent"] == c]) for c in sorted(df["continent"].unique())]:
    s = sub.dropna(subset=["z_iucn_conservation_priority", "iucn_threatened_mean", "core_gbif_vert_spp", "core_inat_vert_spp"]).copy()
    n = len(s)
    k20 = max(10, int(round(0.20 * n)))
    top_true = set(s.nlargest(k20, "z_iucn_conservation_priority")["pa_id"])
    top_thr = set(s.nlargest(k20, "iucn_threatened_mean")["pa_id"])
    for m_nm, col in [
        ("GBIF_occ_km2", "gbif_vert_occ_per_km2"), ("iNat_occ_km2", "inat_vert_occ_per_km2"), ("Museum_occ_km2", "museum_vert_occ_per_km2"),
        ("GBIF_vert_Sobs", "core_gbif_vert_spp"), ("iNat_vert_Sobs", "core_inat_vert_spp"), ("Museum_vert_Sobs", "core_museum_vert_spp"),
        ("GBIF_threat_Sobs", "core_gbif_threat_spp"), ("iNat_threat_Sobs", "core_inat_threat_spp"),
    ]:
        s2 = s.dropna(subset=[col])
        r_v, p_v = stats.spearmanr(s2[col], s2["iucn_vertebrates_mean"])
        r_t, p_t = stats.spearmanr(s2[col], s2["iucn_threatened_mean"])
        r_e, p_e = stats.spearmanr(s2[col], s2["iucn_endemic_mean"])
        r_a, p_a = stats.spearmanr(s2[col], s2["log_views_2325"])
        top_obs = set(s2.nlargest(k20, col)["pa_id"])
        miss_cons = 1.0 - len(top_obs & top_true) / k20
        miss_thr = 1.0 - len(top_obs & top_thr) / k20
        b2_rows.append({
            "scope": sname, "N": len(s2), "k20": k20, "baseline_metric": m_nm,
            "rho_iucn_vert": round(float(r_v), 4), "p_vert": float(p_v),
            "rho_iucn_threat": round(float(r_t), 4), "p_threat": float(p_t),
            "rho_iucn_endem": round(float(r_e), 4), "p_endem": float(p_e),
            "rho_attention": round(float(r_a), 4), "p_att": float(p_a),
            "top20_miss_cons_pct": round(100 * miss_cons, 1),
            "top20_miss_threat_pct": round(100 * miss_thr, 1),
        })
pd.DataFrame(b2_rows).to_csv(os.path.join(OUT_DIR, "tableB2_prioritization_failure_6continents.csv"), index=False, encoding="utf-8-sig")

# -------------------------------------------------------------------------
# TABLE B3: FAILURE OF STANDARD SDM BIAS CORRECTION (NESTED R2 & RESIDUALIZED TEST!)
# -------------------------------------------------------------------------
base_covs = ["log_area_km2", "log_travel_time_min", "log_gdp_2022", "elev_core_mean_m", "log_elev_sd", "abs_lat", "hfp2024_core_mean"]
bio_covs = ["z_iucn_vert", "z_iucn_threat", "z_iucn_endem"]
att_covs = ["log_views_2325", "is_wiki_int", "is_flagship_np", "is_whs_harmonized", "has_cableway_core_or_gw5km", "log_tourism_core"]

b3_rows = []
for y_col, y_nm in [
    ("log_inat_occ_km2", "log_iNat_occ_km2"),
    ("log_gbif_occ_km2", "log_GBIF_occ_km2"),
    ("log_inat_vert_spp", "log_iNat_Sobs"),
    ("log_gbif_vert_spp", "log_GBIF_Sobs"),
    ("completeness_inat_vert", "iNat_Completeness"),
    ("completeness_gbif_vert", "GBIF_Completeness"),
    ("log_gbif_threat_spp", "log_GBIF_Threat_Sobs"),
    ("log_inat_threat_spp", "log_iNat_Threat_Sobs"),
    ("log_museum_vert_spp", "log_Museum_Sobs"),
]:
    for sname, sub in [("GLOBAL_ALL", df), ("Global_North", df[df["macro_hemisphere"] == "Global_North"]), ("Global_South", df[df["macro_hemisphere"] == "Global_South"])] + [(c, df[df["continent"] == c]) for c in sorted(df["continent"].unique())]:
        cols_req = [y_col, "spatial_block_5deg", "country"] + base_covs + bio_covs + att_covs
        d = sub[cols_req].dropna().copy()
        if len(d) < 50: continue
        # Country FE for countries with >= 3 observations (group rare singletons into 'OTHER' to preserve df)
        cc = d["country"].value_counts()
        d["country_fe"] = np.where(d["country"].map(cc) >= 3, d["country"], "OTHER_RARE")
        def make_X(vlist):
            X = d[vlist].astype(float).copy()
            if d["country_fe"].nunique() > 1:
                X = pd.concat([X, pd.get_dummies(d["country_fe"], drop_first=True, dtype=float)], axis=1)
            return sm.add_constant(X, has_constant="add")
        y = d[y_col].astype(float)
        m_std = sm.OLS(y, make_X(base_covs)).fit()
        m_bio = sm.OLS(y, make_X(base_covs + bio_covs)).fit()
        m_full_ols = sm.OLS(y, make_X(base_covs + bio_covs + att_covs)).fit()
        m_full_sp = sm.OLS(y, make_X(base_covs + bio_covs + att_covs)).fit(cov_type="cluster", cov_kwds={"groups": d["spatial_block_5deg"], "use_correction": True})
        f_stat, f_p, _ = m_full_ols.compare_f_test(m_bio)
        # Spatial-block clustered joint Wald F-test for the entire Attention+Brand block!
        wt = m_full_sp.wald_test(" = 0, ".join(att_covs) + " = 0", scalar=True, use_f=True)
        w_f, w_p = float(wt.fvalue), float(wt.pvalue)
        # Residualized signal test (F2C): correlate std-SDM residual with IUCN_Vert, IUCN_Threat, and Attention!
        resid_std = m_std.resid
        rv, pv = stats.spearmanr(resid_std, d["z_iucn_vert"])
        rt, pt = stats.spearmanr(resid_std, d["z_iucn_threat"])
        ra, pa = stats.spearmanr(resid_std, d["log_views_2325"])
        b3_rows.append({
            "outcome": y_nm, "scope": sname, "N": len(d), "n_blocks": int(d["spatial_block_5deg"].nunique()),
            "R2_std_sdm": round(float(m_std.rsquared), 4),
            "R2_std_plus_iucn": round(float(m_bio.rsquared), 4),
            "dR2_iucn": round(float(m_bio.rsquared - m_std.rsquared), 4),
            "R2_full_aasbc": round(float(m_full_ols.rsquared), 4),
            "dR2_attention_brand": round(float(m_full_ols.rsquared - m_bio.rsquared), 4),
            "ratio_dR2_att_over_iucn": round(float((m_full_ols.rsquared - m_bio.rsquared) / max(m_bio.rsquared - m_std.rsquared, 1e-4)), 2),
            "F_add_att_brand": round(float(f_stat), 2), "p_F_add_att_brand": float(f_p),
            "F_wald_sp_att_brand": round(w_f, 2), "p_wald_sp_att_brand": w_p,
            "beta_log_views": round(float(m_full_sp.params["log_views_2325"]), 4),
            "se_sp_log_views": round(float(m_full_sp.bse["log_views_2325"]), 4),
            "p_sp_log_views": float(m_full_sp.pvalues["log_views_2325"]),
            "beta_flagship_np": round(float(m_full_sp.params["is_flagship_np"]), 4),
            "p_sp_flagship_np": float(m_full_sp.pvalues["is_flagship_np"]),
            "beta_tourism": round(float(m_full_sp.params["log_tourism_core"]), 4),
            "p_sp_tourism": float(m_full_sp.pvalues["log_tourism_core"]),
            "resid_std_rho_iucn_vert": round(float(rv), 4), "resid_std_p_vert": float(pv),
            "resid_std_rho_iucn_threat": round(float(rt), 4), "resid_std_p_threat": float(pt),
            "resid_std_rho_attention": round(float(ra), 4), "resid_std_p_att": float(pa),
        })
pd.DataFrame(b3_rows).to_csv(os.path.join(OUT_DIR, "tableB3_sdm_bias_correction_failure.csv"), index=False, encoding="utf-8-sig")

# TABLE B3b: INTERNAL OSM ROAD + HIKING TRAIL CONTROL SENSITIVITY (N = 1,430 EXACT OSM RELATIONS)
# & TABLE B3c: ATTENTION DEFINITION SENSITIVITY (PRE-COVID 2019 & LOCAL-LANGUAGE-ONLY!)
b3_sens_rows = []
for sens_name, extra_base, att_replace in [
    ("Add_Internal_OSM_Road_and_Trail_km", ["log_road_km", "log_trail_km"], None),
    ("PreCOVID_2019_Attention_Only", [], ("log_views_2325", "log_views_2019")),
    ("Local_Home_Language_Attention_Only", [], ("log_views_2325", "log_local_views")),
    ("No_Tourism_POI_Pure_AttentionBrand", [], "drop_tourism"),
]:
    b_cov = base_covs + extra_base
    if att_replace is None:
        a_cov = list(att_covs)
    elif att_replace == "drop_tourism":
        a_cov = [c for c in att_covs if c not in ("log_tourism_core", "has_cableway_core_or_gw5km")]
    else:
        a_cov = [att_replace[1] if c == att_replace[0] else c for c in att_covs]
    att_lead = a_cov[0]
    for y_col, y_nm in [("log_inat_vert_spp", "log_iNat_Sobs"), ("log_gbif_vert_spp", "log_GBIF_Sobs"), ("completeness_inat_vert", "iNat_Completeness"), ("completeness_gbif_vert", "GBIF_Completeness"), ("log_inat_threat_spp", "log_iNat_Threat_Sobs"), ("log_gbif_threat_spp", "log_GBIF_Threat_Sobs")]:
        cols_req = [y_col, "spatial_block_5deg", "country"] + b_cov + bio_covs + a_cov
        d = df[cols_req].dropna().copy()
        cc = d["country"].value_counts()
        d["country_fe"] = np.where(d["country"].map(cc) >= 3, d["country"], "OTHER_RARE")
        def mkX(vl):
            X = d[vl].astype(float).copy()
            if d["country_fe"].nunique() > 1:
                X = pd.concat([X, pd.get_dummies(d["country_fe"], drop_first=True, dtype=float)], axis=1)
            return sm.add_constant(X, has_constant="add")
        y = d[y_col].astype(float)
        m0 = sm.OLS(y, mkX(b_cov)).fit()
        m1 = sm.OLS(y, mkX(b_cov + bio_covs)).fit()
        m2 = sm.OLS(y, mkX(b_cov + bio_covs + a_cov)).fit()
        m2_sp = sm.OLS(y, mkX(b_cov + bio_covs + a_cov)).fit(cov_type="cluster", cov_kwds={"groups": d["spatial_block_5deg"], "use_correction": True})
        fs, fp, _ = m2.compare_f_test(m1)
        wt_s = m2_sp.wald_test(" = 0, ".join(a_cov) + " = 0", scalar=True, use_f=True)
        b3_sens_rows.append({
            "sensitivity": sens_name, "outcome": y_nm, "N": len(d),
            "R2_std": round(float(m0.rsquared), 4),
            "dR2_iucn": round(float(m1.rsquared - m0.rsquared), 4),
            "dR2_att_brand": round(float(m2.rsquared - m1.rsquared), 4),
            "ratio_att_over_iucn": round(float((m2.rsquared - m1.rsquared) / max(m1.rsquared - m0.rsquared, 1e-4)), 2),
            "F_add_att_brand": round(float(fs), 2), "p_F": float(fp),
            "F_wald_sp_att_brand": round(float(wt_s.fvalue), 2), "p_wald_sp": float(wt_s.pvalue),
            "lead_att_term": att_lead, "beta_lead_att": round(float(m2_sp.params[att_lead]), 4), "p_sp_lead_att": float(m2_sp.pvalues[att_lead]),
        })
pd.DataFrame(b3_sens_rows).to_csv(os.path.join(OUT_DIR, "tableB3b_sdm_failure_sensitivity.csv"), index=False, encoding="utf-8-sig")

# -------------------------------------------------------------------------
# TABLE B4: 6-CONTINENT CORE vs 0-5 KM GATEWAY BOUNDARY HALO (N ~ 600 PANEL)
# -------------------------------------------------------------------------
sub_col = "in_halo_taxon_subpanel" if "in_halo_taxon_subpanel" in df.columns else "in_600_subpanel"
sub600 = df[df[sub_col] == 1].copy()
b4_rows = []
for cont in ["ALL"] + sorted(sub600["continent"].unique()):
    s = sub600 if cont == "ALL" else sub600[sub600["continent"] == cont]
    sg = s.dropna(subset=["halo_gbif_logratio"])
    si = s.dropna(subset=["halo_inat_logratio"])
    sh = s.dropna(subset=["hfp2024_edge_gradient"])
    b4_rows.append({
        "continent": cont, "N_gbif": len(sg), "N_inat": len(si),
        "gbif_core_over_gw_med_fold": round(float(np.exp(sg["halo_gbif_logratio"].median())), 2),
        "gbif_pct_core_gt_gw": round(float(100 * (sg["gbif_vert_occ_per_km2"] > sg["gw5km_gbif_occ_per_km2"]).mean()), 1),
        "inat_core_over_gw_med_fold": round(float(np.exp(si["halo_inat_logratio"].median())), 2),
        "inat_pct_core_gt_gw": round(float(100 * (si["inat_vert_occ_per_km2"] > si["gw5km_inat_occ_per_km2"]).mean()), 1),
        "hfp_edge_gradient_mean": round(float(sh["hfp2024_edge_gradient"].mean()), 3),
        "hfp_pct_gw_gt_core": round(float(100 * (sh["hfp2024_edge_gradient"] > 0).mean()), 1),
        "gbif_core_spp_share_of_outer5km": round(float(sg["halo_gbif_spp_retention"].median()), 3),
        "inat_core_spp_share_of_outer5km": round(float(si["halo_inat_spp_retention"].median()), 3),
    })
pd.DataFrame(b4_rows).to_csv(os.path.join(OUT_DIR, "tableB4_core_vs_gateway_boundary_halo.csv"), index=False, encoding="utf-8-sig")

# Halo mechanism regression (Attention + Brand vs Physical Habitat Contrast HFP edge gradient!)
b4_reg = []
for y_col, y_nm in [("halo_gbif_logratio", "log(Core/GW GBIF)"), ("halo_inat_logratio", "log(Core/GW iNat)")]:
    covs = ["log_views_2325", "is_flagship_np", "hfp2024_edge_gradient", "hfp2024_core_mean", "log_area_km2", "log_travel_time_min", "log_gdp_2022", "log_tourism_core"]
    d = sub600[[y_col, "spatial_block_5deg", "continent"] + covs].dropna().copy()
    X = pd.concat([d[covs].astype(float), pd.get_dummies(d["continent"], drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X, has_constant="add")
    m = sm.OLS(d[y_col].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": d["spatial_block_5deg"], "use_correction": True})
    for t in covs:
        b4_reg.append({"outcome": y_nm, "N": len(d), "R2": round(float(m.rsquared), 4), "term": t, "beta": round(float(m.params[t]), 4), "se_sp": round(float(m.bse[t]), 4), "p_sp": float(m.pvalues[t])})
pd.DataFrame(b4_reg).to_csv(os.path.join(OUT_DIR, "tableB4b_halo_mechanism_regression.csv"), index=False, encoding="utf-8-sig")

# -------------------------------------------------------------------------
# TABLE B6: TAXON COMPLETENESS ASYMMETRY (MAMMALS vs BIRDS vs AMPHIBIANS, N=600)
# -------------------------------------------------------------------------
b6_rows = []
for cont in ["ALL"] + sorted(sub600["continent"].unique()):
    s = sub600 if cont == "ALL" else sub600[sub600["continent"] == cont]
    for db in ("gbif", "inat"):
        for tx in ("mammal", "bird", "amph"):
            col = f"completeness_{db}_{tx}"
            v = s[col].dropna()
            r_att, p_att = stats.spearmanr(s.loc[v.index, col], s.loc[v.index, "log_views_2325"]) if len(v) >= 15 else (np.nan, np.nan)
            b6_rows.append({
                "continent": cont, "database": db, "taxon": tx, "N": len(v),
                "median_completeness": round(float(v.median()), 4),
                "mean_completeness": round(float(v.mean()), 4),
                "pct_zero_species": round(float(100 * (s.loc[v.index, f"core_{db}_{tx}_spp"] == 0).mean()), 1),
                "rho_with_attention": round(float(r_att), 4), "p_att": float(p_att),
            })
pd.DataFrame(b6_rows).to_csv(os.path.join(OUT_DIR, "tableB6_taxon_completeness_asymmetry_subpanel.csv"), index=False, encoding="utf-8-sig")

# -------------------------------------------------------------------------
# TABLE B5: ATTENTION-AWARE SPATIAL BIAS CORRECTION (AASBC) CV BENCHMARK & SAFE OPERATING SPACE!
# -------------------------------------------------------------------------
# Benchmark 1: Out-of-Spatial-Block (5°x5° GroupKFold) & Leave-One-Continent-Out (LOCO) prediction of:
#   (a) Objective log1p(IUCN Vertebrates) and log1p(IUCN Threatened) from Citizen Science under:
#       B0: Raw Citizen Science S_obs only (log_gbif_vert_spp, log_inat_vert_spp)
#       B1: Citizen Science + Standard SDM Bias Covariates (area, travel_time, ADM2 GDP, HFP, elev, ruggedness, abs_lat)
#       B2: AASBC = B1 + Explicit Attention & Infrastructure Effort Deconfounding (log_views_2325, is_wiki, is_flagship_np, is_whs, cableway, tourism)
#   (b) AND Inverse-Effort Deconfounded Biodiversity Ranking (evaluating Top-20% Conservation Priority AUROC & Spearman rho!)
#       Specifically: Predict S_obs using ONLY effort/bias covariates (M_effort_std vs M_effort_AASBC), take the Effort-Adjusted Residual
#       R = log(S_obs) - E[log(S_obs) | Effort], and test how much AASBC improves residual rank correlation & AUROC with TRUE IUCN biodiversity!
cv_cols = ["pa_id", "continent", "country", "spatial_block_5deg", "iucn_vertebrates_mean", "iucn_threatened_mean", "z_iucn_conservation_priority",
           "log_gbif_vert_spp", "log_inat_vert_spp", "log_gbif_occ_km2", "log_inat_occ_km2", "log_gbif_threat_spp", "log_inat_threat_spp"] + base_covs + att_covs
dcv = df[cv_cols].dropna().reset_index(drop=True)
y_top20_cons = (dcv["z_iucn_conservation_priority"] >= dcv["z_iucn_conservation_priority"].quantile(0.80)).astype(int).to_numpy()
y_top20_thr = (dcv["iucn_threatened_mean"] >= dcv["iucn_threatened_mean"].quantile(0.80)).astype(int).to_numpy()

b5_cv_rows = []
for cv_scheme, grp_col in [("SpatialBlock_5deg_5Fold", "spatial_block_5deg"), ("LeaveOneContinentOut_6Fold", "continent")]:
    groups = dcv[grp_col].to_numpy()
    n_splits = 6 if cv_scheme.startswith("LeaveOne") else 5
    gkf = GroupKFold(n_splits=n_splits)

    for target_col, target_nm, top20_bin in [
        ("iucn_vertebrates_mean", "log_IUCN_Vertebrates", y_top20_cons),
        ("iucn_threatened_mean", "log_IUCN_Threatened", y_top20_thr),
    ]:
        y_true = np.log1p(dcv[target_col].to_numpy())
        cs_feats = ["log_gbif_vert_spp", "log_inat_vert_spp", "log_gbif_occ_km2", "log_inat_occ_km2", "log_gbif_threat_spp", "log_inat_threat_spp"]
        protocols = [
            ("B0_Raw_iNat_Sobs", ["log_inat_vert_spp"], "ridge"),
            ("B0_Raw_GBIF_Sobs", ["log_gbif_vert_spp"], "ridge"),
            ("B0_Raw_CS_All6", cs_feats, "ridge"),
            ("B1_CS_plus_StdSDM_Bias_Ridge", cs_feats + base_covs, "ridge"),
            ("B2_AASBC_CS_plus_AttentionBrand_Ridge", cs_feats + base_covs + att_covs, "ridge"),
            ("B1_CS_plus_StdSDM_Bias_HGB", cs_feats + base_covs, "hgb"),
            ("B2_AASBC_CS_plus_AttentionBrand_HGB", cs_feats + base_covs + att_covs, "hgb"),
        ]
        for pname, flist, mtype in protocols:
            oof = np.zeros(len(dcv))
            X_all = dcv[flist].to_numpy(dtype=float)
            for tr, te in gkf.split(X_all, y_true, groups):
                mu = X_all[tr].mean(axis=0); sd = np.where(X_all[tr].std(axis=0) > 1e-9, X_all[tr].std(axis=0), 1.0)
                if mtype == "ridge":
                    clf = Ridge(alpha=5.0)
                    clf.fit((X_all[tr] - mu) / sd, y_true[tr])
                    oof[te] = clf.predict((X_all[te] - mu) / sd)
                else:
                    clf = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=150, l2_regularization=2.0, random_state=SEED)
                    clf.fit(X_all[tr], y_true[tr])
                    oof[te] = clf.predict(X_all[te])
            rho, p_r = stats.spearmanr(oof, y_true)
            r2 = r2_score(y_true, oof)
            rmse = float(np.sqrt(np.mean((oof - y_true) ** 2)))
            auroc = roc_auc_score(top20_bin, oof)
            k20 = int(round(0.20 * len(dcv)))
            top_pred = set(np.argsort(oof)[-k20:])
            top_act = set(np.argsort(y_true)[-k20:])
            miss20 = 100.0 * (1.0 - len(top_pred & top_act) / k20)
            b5_cv_rows.append({
                "cv_scheme": cv_scheme, "target": target_nm, "protocol": pname, "model_family": mtype, "N": len(dcv),
                "oof_R2": round(float(r2), 4), "oof_RMSE": round(rmse, 4),
                "oof_spearman_rho": round(float(rho), 4), "oof_top20_AUROC": round(float(auroc), 4),
                "oof_top20_miss_pct": round(miss20, 1),
            })

pd.DataFrame(b5_cv_rows).to_csv(os.path.join(OUT_DIR, "tableB5_aasbc_spatial_cv_benchmark.csv"), index=False, encoding="utf-8-sig")

# Dedicated Table B5c: Out-of-Fold Effort-Residualization Deconfounding (Clean explicit columns!)
b5c_rows = []
for cv_scheme, grp_col, n_splits in [("SpatialBlock_5deg_5Fold", "spatial_block_5deg", 5), ("LeaveOneContinentOut_6Fold", "continent", 6)]:
    groups = dcv[grp_col].to_numpy()
    gkf = GroupKFold(n_splits=n_splits)
    for db_col, db_nm in [
        ("log_inat_vert_spp", "iNat_Sobs"),
        ("log_gbif_vert_spp", "GBIF_Sobs"),
        ("log_inat_threat_spp", "iNat_Threat_Sobs"),
        ("log_gbif_threat_spp", "GBIF_Threat_Sobs"),
        ("log_inat_occ_km2", "iNat_Occ_km2"),
        ("log_gbif_occ_km2", "GBIF_Occ_km2"),
    ]:
        y_db = dcv[db_col].to_numpy()
        for p_nm, eff_cols in [("B0_Raw_Unadjusted", []), ("B1_EffortResid_StdSDM", base_covs), ("B2_EffortResid_AASBC", base_covs + att_covs)]:
            if not eff_cols:
                resid_oof = y_db.copy()
                r2_eff = 0.0
            else:
                resid_oof = np.zeros(len(dcv))
                X_e = dcv[eff_cols].to_numpy(dtype=float)
                for tr, te in gkf.split(X_e, y_db, groups):
                    mu = X_e[tr].mean(axis=0); sd = np.where(X_e[tr].std(axis=0) > 1e-9, X_e[tr].std(axis=0), 1.0)
                    clf = Ridge(alpha=5.0).fit((X_e[tr] - mu) / sd, y_db[tr])
                    resid_oof[te] = y_db[te] - clf.predict((X_e[te] - mu) / sd)
                r2_eff = r2_score(y_db, y_db - resid_oof)
            r_v, p_v = stats.spearmanr(resid_oof, dcv["iucn_vertebrates_mean"])
            r_t, p_t = stats.spearmanr(resid_oof, dcv["iucn_threatened_mean"])
            r_c, p_c = stats.spearmanr(resid_oof, dcv["z_iucn_conservation_priority"])
            r_a, p_a = stats.spearmanr(resid_oof, dcv["log_views_2325"])
            auroc_t = roc_auc_score(y_top20_thr, resid_oof)
            b5c_rows.append({
                "cv_scheme": cv_scheme, "database_metric": db_nm, "protocol": p_nm, "N": len(dcv),
                "effort_model_oof_R2": round(float(r2_eff), 4),
                "oof_resid_rho_iucn_vert": round(float(r_v), 4), "p_vert": float(p_v),
                "oof_resid_rho_iucn_threat": round(float(r_t), 4), "p_threat": float(p_t),
                "oof_resid_rho_cons_priority": round(float(r_c), 4), "p_cons": float(p_c),
                "oof_resid_rho_attention_leak": round(float(r_a), 4), "p_att_leak": float(p_a),
                "oof_resid_top20_threat_AUROC": round(float(auroc_t), 4),
            })
pd.DataFrame(b5c_rows).to_csv(os.path.join(OUT_DIR, "tableB5c_effort_residualization_oof_benchmark.csv"), index=False, encoding="utf-8-sig")

# Benchmark 2: SAFE OPERATING SPACE COVERAGE-THRESHOLD CURVE (B3: Records/km2 bins!)
bins = [-1e-9, 0.01, 0.1, 1.0, 10.0, 100.0, 1e9]
labels = ["<0.01", "0.01-0.1", "0.1-1", "1-10", "10-100", ">100"]
df["gbif_density_bin"] = pd.cut(df["gbif_vert_occ_per_km2"], bins=bins, labels=labels)
df["inat_density_bin"] = pd.cut(df["inat_vert_occ_per_km2"], bins=bins, labels=labels)

sos_rows = []
top20_global_ids = set(df.dropna(subset=["z_iucn_conservation_priority"]).nlargest(int(round(0.20 * df["z_iucn_conservation_priority"].notna().sum())), "z_iucn_conservation_priority")["pa_id"])
for db, bcol, c_vert, c_thr, s_col in [
    ("GBIF", "gbif_density_bin", "completeness_gbif_vert", "completeness_gbif_threat", "core_gbif_vert_spp"),
    ("iNaturalist", "inat_density_bin", "completeness_inat_vert", "completeness_inat_threat", "core_inat_vert_spp"),
]:
    for lb in labels:
        sub = df[df[bcol] == lb]
        s2 = sub.dropna(subset=[s_col, "iucn_vertebrates_mean", "iucn_threatened_mean"])
        r_v = float(stats.spearmanr(s2[s_col], s2["iucn_vertebrates_mean"])[0]) if len(s2) >= 15 else np.nan
        r_t = float(stats.spearmanr(s2[s_col], s2["iucn_threatened_mean"])[0]) if len(s2) >= 15 else np.nan
        n_hot = int(sub["pa_id"].isin(top20_global_ids).sum())
        cv_non = sub[c_vert].dropna()
        n_ge75_v = int((cv_non >= 0.75).sum())
        sos_rows.append({
            "database": db, "records_per_km2_bin": lb, "N": len(sub),
            "pct_of_all_PAs": round(100 * len(sub) / len(df), 1),
            "n_global_top20_hotspots": n_hot,
            "pct_of_top20_hotspots": round(100 * n_hot / max(1, len(top20_global_ids)), 1),
            "median_vert_completeness": round(float(cv_non.median()), 4),
            "n_vert_ge_75pct": n_ge75_v,
            "pct_vert_ge_75pct": round(100 * n_ge75_v / max(1, len(cv_non)), 1),
            "median_threat_completeness": round(float(sub[c_thr].median()), 4),
            "within_bin_rho_Sobs_vs_IUCN_vert": round(r_v, 3) if np.isfinite(r_v) else np.nan,
            "within_bin_rho_Sobs_vs_IUCN_threat": round(r_t, 3) if np.isfinite(r_t) else np.nan,
        })
pd.DataFrame(sos_rows).to_csv(os.path.join(OUT_DIR, "tableB5b_safe_operating_space_thresholds.csv"), index=False, encoding="utf-8-sig")

# Benchmark 3: AASBC Effort-Residualization Split by Density Regime (Safe Operating Space >= 10/km2 vs Data-Sparse < 10/km2!)
b5d_rows = []
for db_col, dens_col, db_nm, thresh in [
    ("log_gbif_vert_spp", "gbif_vert_occ_per_km2", "GBIF_Sobs", 10.0),
    ("log_gbif_threat_spp", "gbif_vert_occ_per_km2", "GBIF_Threat_Sobs", 10.0),
    ("log_inat_vert_spp", "inat_vert_occ_per_km2", "iNat_Sobs", 1.0),
    ("log_inat_threat_spp", "inat_vert_occ_per_km2", "iNat_Threat_Sobs", 1.0),
]:
    d_sub_cols = list(dict.fromkeys(["pa_id", "spatial_block_5deg", "iucn_vertebrates_mean", "iucn_threatened_mean", "log_views_2325", db_col, dens_col] + base_covs + att_covs))
    d_sub_base = df[d_sub_cols].dropna().reset_index(drop=True)
    for reg_nm, mask in [("Below_Threshold_Sparse", d_sub_base[dens_col] < thresh), ("Above_Threshold_Dense", d_sub_base[dens_col] >= thresh)]:
        ds = d_sub_base[mask].reset_index(drop=True)
        if len(ds) < 60: continue
        groups = ds["spatial_block_5deg"].to_numpy()
        gkf = GroupKFold(n_splits=5)
        y_db = ds[db_col].to_numpy()
        for p_nm, eff_cols in [("B0_Raw", []), ("B1_StdSDM_Resid", base_covs), ("B2_AASBC_Resid", base_covs + att_covs)]:
            if not eff_cols:
                resid = y_db.copy(); r2_e = 0.0
            else:
                resid = np.zeros(len(ds))
                X_e = ds[eff_cols].to_numpy(dtype=float)
                for tr, te in gkf.split(X_e, y_db, groups):
                    mu = X_e[tr].mean(axis=0); sd = np.where(X_e[tr].std(axis=0) > 1e-9, X_e[tr].std(axis=0), 1.0)
                    clf = Ridge(alpha=5.0).fit((X_e[tr] - mu) / sd, y_db[tr])
                    resid[te] = y_db[te] - clf.predict((X_e[te] - mu) / sd)
                r2_e = r2_score(y_db, y_db - resid)
            rv, _ = stats.spearmanr(resid, ds["iucn_vertebrates_mean"])
            rt, _ = stats.spearmanr(resid, ds["iucn_threatened_mean"])
            ra, pa = stats.spearmanr(resid, ds["log_views_2325"])
            b5d_rows.append({
                "database_metric": db_nm, "threshold_rec_km2": thresh, "density_regime": reg_nm,
                "protocol": p_nm, "N": len(ds), "effort_oof_R2": round(float(r2_e), 4),
                "rho_iucn_vert": round(float(rv), 4), "rho_iucn_threat": round(float(rt), 4),
                "rho_attention_leak": round(float(ra), 4), "p_att_leak": float(pa),
            })
pd.DataFrame(b5d_rows).to_csv(os.path.join(OUT_DIR, "tableB5d_aasbc_by_density_regime.csv"), index=False, encoding="utf-8-sig")

# Save concise machine-readable summary JSON
summary = {
    "N_total": len(df), "n_continents": int(df["continent"].nunique()), "n_countries": int(df["country"].nunique()),
    "n_wiki": int(df["is_wiki_int"].sum()), "n_nowiki": int((df["is_wiki_int"] == 0).sum()),
    "tableB1_summary": b1_rows, "tableB1b_cliffs": cliff_rows, "tableB2_prioritization": b2_rows,
    "tableB3_sdm_failure": b3_rows, "tableB3b_sdm_sens": b3_sens_rows, "tableB4_halo": b4_rows, "tableB4b_halo_reg": b4_reg,
    "tableB5_cv": b5_cv_rows, "tableB5b_sos": sos_rows, "tableB5c_effort_resid": b5c_rows, "tableB5d_density_regime": b5d_rows, "tableB6_taxon": b6_rows,
}
with open(os.path.join(OUT_DIR, "summary_global_cs_metrics.json"), "w", encoding="utf-8") as fp:
    json.dump(summary, fp, ensure_ascii=False, indent=2)

print("\n=== STEP B4 COMPLETE! KEY HEADLINES ===")
print("\n[B1] Median Completeness by Continent & Tier:")
print(pd.DataFrame(b1_rows)[["group_type", "group", "N", "med_iucn_vert", "med_comp_gbif_vert", "med_comp_inat_vert", "med_comp_gbif_threat", "med_comp_inat_threat", "pct_inat_zero_threat_spp"]].to_string(index=False))
print("\n[B5b] Safe Operating Space (Records/km2 Bins vs Completeness & % of Global Top-20% Threatened Hotspots):")
print(pd.DataFrame(sos_rows).to_string(index=False))
print("\n[B5] Spatial-Block & LOCO CV Benchmark (AASBC vs Raw vs StdSDM):")
print(pd.DataFrame(b5_cv_rows).to_string(index=False))
print("\n[B5c] Out-of-Fold Effort-Residualization Deconfounding:")
print(pd.DataFrame(b5c_rows)[pd.DataFrame(b5c_rows)["cv_scheme"] == "SpatialBlock_5deg_5Fold"].to_string(index=False))
print("\n[B6] Taxon Asymmetry (ALL 600):")
print(pd.DataFrame(b6_rows)[pd.DataFrame(b6_rows)["continent"] == "ALL"].to_string(index=False))
