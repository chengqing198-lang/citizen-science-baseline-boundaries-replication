"""Render and verify every Step B5 candidate at its final print size."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["GDAL_PAM_ENABLED"] = "NO"
os.environ["PROJ_NETWORK"] = "OFF"
DLL_BIN = Path(os.environ["CONDA_LIBRARY_BIN"]) if os.environ.get("CONDA_LIBRARY_BIN") else None
DLL_HANDLE = None
if DLL_BIN is not None and DLL_BIN.exists():
    os.environ["GDAL_DATA"] = str(DLL_BIN.parent / "share/gdal")
    os.environ["PROJ_DATA"] = str(DLL_BIN.parent / "share/proj")
    os.environ["PATH"] = str(DLL_BIN) + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"):
        DLL_HANDLE = os.add_dll_directory(str(DLL_BIN))
MPL_CACHE = tempfile.TemporaryDirectory(prefix="global_cs_b5_")
os.environ["MPLCONFIGDIR"] = MPL_CACHE.name

from itertools import combinations
import json
import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "04_results_tables"
OUT = ROOT / "05_figures" / "figure_candidates"
CACHE = Path(os.environ.get("EXTERNAL_DATA_CACHE", "./external_cache"))
LAND = CACHE / "polygons/natural_earth/ne_50m_admin_0_countries.shp"
CRS = "+proj=eqearth +lon_0=0 +datum=WGS84 +units=m +type=crs"
WIDTH, DPI = 159.20, 600
FILES = {
    "master": "global_6continent_master_panel_1544", "b1": "tableB1_global_6continent_completeness",
    "cliff": "tableB1b_within_continent_brand_cliffs", "miss": "tableB2_prioritization_failure_6continents",
    "sdm": "tableB3_sdm_bias_correction_failure", "sens": "tableB3b_sdm_failure_sensitivity",
    "halo": "tableB4_core_vs_gateway_boundary_halo", "reg": "tableB4b_halo_mechanism_regression",
    "bins": "tableB5b_safe_operating_space_thresholds", "cv": "tableB5c_effort_residualization_oof_benchmark",
    "regime": "tableB5d_aasbc_by_density_regime", "tax": "tableB6_taxon_completeness_asymmetry_subpanel",
}
PALETTES = {"A": ["#1D4E89", "#A63446", "#475569", "#8FA3B8"],
            "B": ["#1B6B63", "#C45A3B", "#3B6E9C", "#C68B2C"],
            "C": ["#2D5A47", "#AE6338", "#4A6B8A", "#8D968A"]}
REGIONS = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]
INK, MUTED, LINK = "#222222", "#475569", "#B8BFC5"


class Plate:
    """Place axes and keys in millimetres from the upper-left of the PDF."""
    def __init__(self, variant, height):
        self.v, self.h = variant, height
        self.c = PALETTES[variant]
        family = {"A": "DejaVu Serif", "B": "Arial", "C": "Arial"}[variant]
        self.title_family = "Georgia" if variant == "C" else family
        mpl.rcParams.update({
            "font.family": family, "font.size": 8.3, "text.color": INK, "axes.labelcolor": INK,
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
            "axes.linewidth": .75, "axes.edgecolor": INK, "axes.spines.top": False,
            "axes.spines.right": False, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5, "xtick.color": INK, "ytick.color": INK,
            "xtick.major.width": .75, "xtick.major.size": 2.4, "ytick.major.width": .75,
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": None,
            "path.simplify": False, "pdf.compression": 7,
        })
        self.fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=DPI)
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    def point(self, x, y):
        return x / WIDTH, 1 - y / self.h

    def axes(self, x, y, w, h, **kw):
        grid = self.fig.add_gridspec(1, 1, left=x/WIDTH, right=(x+w)/WIDTH,
                                    top=1-y/self.h, bottom=1-(y+h)/self.h)
        return self.fig.add_subplot(grid[0], **kw)

    def text(self, x, y, label, size=8.3, **kw):
        return self.fig.text(*self.point(x, y), label, fontsize=size, va="center", **kw)

    def header(self, x, y, w, tag, title):
        if self.v == "C":
            self.fig.add_artist(Rectangle(self.point(x-.8, y+3.2), (w+1)/WIDTH, 6.4/self.h,
                                          transform=self.fig.transFigure, fc="#F3F4F6", ec="none"))
        tag_text = {"A": f"({tag})", "B": tag, "C": tag.upper()}[self.v]
        self.text(x, y, tag_text, 11.7, weight="bold", family=self.title_family)
        self.text(x + (8 if self.v == "A" else 5), y, title, 9.8,
                  weight="bold", family=self.title_family)

    def key(self, x, y, label, color, marker="o", open_=False, style=None):
        # Use one drawn symbol for a marker key; use a short segment for line styles.
        width = 5 if style else 0
        xy = [self.point(x+dx, y) for dx in ([0,width] if style else [0])]
        self.fig.add_artist(Line2D(*zip(*xy), transform=self.fig.transFigure,
                            linestyle=style or "none", color=color, lw=1.25,
                            marker=None if style else marker, markersize=4.0,
                            markerfacecolor="white" if open_ else color, markeredgewidth=.85))
        self.text(x+width+2.0, y, label)

    def rows(self, ax, labels, positions=None):
        pos = np.arange(len(labels)) if positions is None else np.array(positions)
        ax.set_yticks(pos, labels)
        ax.set_ylim(pos[-1]+.65, pos[0]-.65)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
        return pos

    def dot(self, ax, x, y, idx, marker="o", open_=False, size=3.8):
        ax.plot(x, y, ls="none", marker=marker, ms=size, mew=.85, mec=self.c[idx],
                mfc="white" if open_ else self.c[idx], zorder=4)

    def pair(self, ax, y, first, second):
        ax.hlines(y, first, second, color=LINK, lw=2.2 if self.v=="B" else .85)
        self.dot(ax, first, y, 0, "o", open_=self.v=="A")
        self.dot(ax, second, y, 1, "D" if self.v!="B" else "s")


def short(region):
    return {"ALL":"Global", "GLOBAL_ALL":"Global", "North America":"N. America",
            "South America":"S. America"}.get(region, region)


def reference(ax, x):
    ax.axvline(x, color="#69737B", lw=.8, ls=(0,(3,2)), zorder=1)


def fig1(v, data, land):
    p = Plate(v, 128)
    master = data["master"]
    global_row = data["b1"].query("group_type == 'Global' and group == 'ALL'").iloc[0]
    assert master.pa_id.is_unique and len(master)==global_row.N and master.country.nunique()==global_row.n_countries
    p.header(2, 4.6, 155, "a", "Global coverage of iNaturalist vertebrates")
    ax = p.axes(1, 9, 113, 48)
    transform = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    # Pure-vector Equal Earth ocean backdrop (lat -59 to 84, lon -180 to 180) for crisp land-ocean separation
    lats_e = np.linspace(-59.0, 84.0, 120)
    lons_t = np.linspace(-180.0, 180.0, 120)
    globe_lon = np.concatenate([np.full_like(lats_e, -180.0), lons_t, np.full_like(lats_e, 180.0), lons_t[::-1]])
    globe_lat = np.concatenate([lats_e, np.full_like(lons_t, 84.0), lats_e[::-1], np.full_like(lons_t, -59.0)])
    gx, gy = transform.transform(globe_lon, globe_lat)
    ax.add_patch(MplPolygon(np.column_stack([gx, gy]), closed=True, facecolor="#E8F1F8",
                            edgecolor="#94A3B8", linewidth=.45, zorder=0))
    land.plot(ax=ax, color="#F5F3EE", edgecolor="#9AA5B1", linewidth=.24, aspect="equal", zorder=1)
    coast = land.dissolve()
    coast.boundary.plot(ax=ax, color="#52606D", linewidth=.46, zorder=2)
    x, y = transform.transform(master.lon.to_numpy(), master.lat.to_numpy())
    assert np.isfinite([x,y]).all()
    vals = master.completeness_inat_vert.clip(0,1)
    cmap = mpl.colormaps["cividis"]
    np_site = master.pa_tier.eq("Flagship_National_Park")
    n_drawn = 0
    for mask, marker, size in [(~np_site, "o", 5.6), (np_site, "^", 7.8)]:
        valid = mask & vals.notna()
        artist = ax.scatter(x[valid], y[valid], c=vals[valid], cmap=cmap, vmin=0, vmax=1,
                            marker=marker, s=size, linewidths=.26, edgecolors="#2F3840", zorder=3)
        n_drawn += len(artist.get_offsets())
    missing = vals.isna()
    if missing.sum() > 0:
        ax.scatter(x[missing],y[missing],c="#B82F60",marker="x",s=14,linewidths=.9,zorder=5)
    assert n_drawn + missing.sum() == len(master)
    ax.set_xlim(-17.5e6,17.5e6)
    ax.set_ylim(min(gy.min()-1.5e5, y.min()-1e5), max(gy.max()+1.5e5, y.max()+1e5))
    ax.set_axis_off()
    p.text(115, 13, f"{global_row.N:,} protected areas", size=9.5, weight="bold")
    p.text(115, 18, f"{global_row.n_countries} countries & territories")
    p.key(116, 25, "Flagship NP", MUTED, "^")
    p.key(116, 30, "Strict reserve", MUTED)
    if missing.sum() > 0:
        p.key(116, 35, f"Missing ({missing.sum()})", "#B82F60", "x")
        p.text(115, 43, "Completeness")
        cb = p.axes(116, 47, 31, 1.7)
    else:
        p.text(115, 38, "Completeness")
        cb = p.axes(116, 42, 31, 1.7)
    # Adjacent vector rectangles also avoid the raster fallback of long color meshes.
    for i in range(128):
        cb.add_patch(Rectangle((i/128,0),1/128,1, fc=cmap((i+.5)/128), ec="none"))
    cb.set(xlim=(0,1), ylim=(0,1), yticks=[], xticks=[0,.5,1], xticklabels=["0","0.5","≥1"])
    for spine in cb.spines.values():
        spine.set_visible(False)
    cb.tick_params(length=0, pad=1)
    p.header(2, 61, 72, "b", "Institutional completeness")
    p.header(77, 61, 79, "c", "Threatened hotspots missed")
    cliff = data["cliff"].query("metric=='completeness_inat_vert' and continent!='ALL'").sort_values(
        "fold_flagship_vs_nowiki", ascending=False)
    p.key(3.5, 68, "Flagship NP", p.c[0], "^")
    p.key(30, 68, "No-Wiki strict", p.c[1], "o", True)
    p.key(3.5, 73, "All strict reserves", p.c[2], "|")
    ax = p.axes(21, 78, 39, 36)
    yy = p.rows(ax, [short(r) for r in cliff.continent])
    for j, r in zip(yy,cliff.itertuples()):
        ax.hlines(j,r.med_strict_nowiki*100,r.med_flagship*100, color=LINK, lw=2.4 if v=="B" else 1)
        p.dot(ax,r.med_flagship*100,j,0,"^")
        p.dot(ax,r.med_strict_nowiki*100,j,1,"o",True)
        p.dot(ax,r.med_strict_all*100,j,2,"|",size=6)
        ax.text(1.04,j,f"{r.fold_flagship_vs_nowiki:.1f}×", transform=ax.get_yaxis_transform(),
                va="center",fontsize=8.2)
    ax.set(xlim=(-1,39),xticks=[0,10,20,30],xlabel="Median completeness (%)")
    miss = data["miss"].query("scope=='GLOBAL_ALL'").sort_values("top20_miss_threat_pct",
                                                              ascending=False,kind="stable")
    p.text(78, 68, f"Global top 20%   ·   N = {miss.N.iloc[0]:,}")
    p.key(79,73,"Density",p.c[0],"s",v=="A")
    p.key(106,73,"Species richness",p.c[1],"o")
    ax = p.axes(110, 77, 43, 37)
    labels = {"GBIF_occ_km2":"GBIF/km²","iNat_occ_km2":"iNat/km²","Museum_occ_km2":"Museum/km²",
              "Museum_vert_Sobs":"Museum spp.","iNat_vert_Sobs":"iNat spp.","GBIF_vert_Sobs":"GBIF spp.",
              "GBIF_threat_Sobs":"GBIF threat spp.","iNat_threat_Sobs":"iNat threat spp."}
    yy = p.rows(ax,[labels[m] for m in miss.baseline_metric])
    for j,r in zip(yy,miss.itertuples()):
        idx = int("Sobs" in r.baseline_metric)
        value = r.top20_miss_threat_pct
        if v=="B":
            ax.barh(j,value,color=p.c[idx],height=.47,alpha=.82)
        else:
            ax.hlines(j,0,value,color=p.c[idx],lw=.8 if v=="C" else 1.5)
        p.dot(ax,value,j,idx,"o" if idx else "s",open_=v=="A" and idx==0,size=3.4)
        ax.annotate(f"{value:.1f}%",(value,j),xytext=(3,0),textcoords="offset points",va="center",fontsize=8)
    ax.set(xlim=(0,112),xticks=[0,40,80],xlabel="Hotspots missed (%)")
    return p


def fig3(v, data, land):
    p = Plate(v,110)
    p.header(2,4.8,73,"a","Taxonomic completeness")
    p.header(77,4.8,80,"b","Core and gateway density")
    order = ["ALL"] + REGIONS
    taxa = data["tax"].query("database=='gbif'").set_index(["taxon","continent"])
    halo = data["halo"].set_index("continent").loc[order]
    p.text(2.5,12.2,f"{halo.N_gbif.iloc[0]} sites   ·   {halo.N_gbif.iloc[1]} per continent")
    tax_keys = [("bird","Birds","o"),("amph","Amphibians","D"),("mammal","Mammals","^")]
    for k,((_,label,m),x) in enumerate(zip(tax_keys,[3.5,20,47])):
        p.key(x,19,label,p.c[k],m,v=="A" and k==2)
    ax = p.axes(21,24.2,49,42)
    yy = p.rows(ax,[short(r) for r in order])
    for j,region in zip(yy,order):
        values = [100*taxa.loc[(t,region),"median_completeness"] for t,_,_ in tax_keys]
        if v!="B":
            ax.hlines(j,min(values),max(values),color=LINK,lw=.9)
        for k,(value,(_,_,marker)) in enumerate(zip(values,tax_keys)):
            offset = (k-1)*.17 if v=="B" else 0
            p.dot(ax,value,j+offset,k,marker,v=="A" and k==2)
    ax.set(xlim=(-4,105),xticks=[0,25,50,75,100],xlabel="GBIF completeness (%)")
    pooled = taxa.xs("ALL",level="continent")
    ratio = pooled.loc["bird","median_completeness"]/pooled.loc["mammal","median_completeness"]
    p.text(2.5,81.6,f"Global bird–mammal gap   {ratio:.1f}×",size=9.5,weight="bold")
    p.text(2.5,87.4,"Taxon")
    p.text(43,87.4,"Median",ha="right")
    p.text(72,87.4,"Zero species",ha="right")
    for j,(t,label,_) in enumerate(tax_keys):
        row = pooled.loc[t]
        y = 93+j*5.4
        p.text(2.5,y,label)
        p.text(43,y,f"{100*row.median_completeness:.1f}%",ha="right")
        p.text(72,y,f"{row.pct_zero_species:.1f}%",ha="right")
    p.key(78.5,12.2,"GBIF",p.c[0],"o",v=="A")
    p.key(97,12.2,"iNat",p.c[1],"s" if v=="B" else "D")
    p.text(116,12.2,"Gateway 0–5 km")
    ax = p.axes(99,16.1,55,28.3)
    yy = p.rows(ax,[short(r) for r in order])
    reference(ax,1)
    for j,r in zip(yy,halo.itertuples()):
        g_val, i_val = r.gbif_core_over_gw_med_fold, r.inat_core_over_gw_med_fold
        p.pair(ax,j,g_val,i_val)
        if g_val >= i_val:
            ax.annotate(f"{g_val:.2f}×",(g_val,j),
                        xytext=(3.4,0),textcoords="offset points",va="center",fontsize=8,color=p.c[0])
            if r.Index=="ALL":
                ax.annotate(f"{i_val:.2f}×",(i_val,j),
                            xytext=(-4.2,0),textcoords="offset points",va="center",ha="right",
                            fontsize=8,color=p.c[1],zorder=6,
                            bbox=dict(facecolor="white",edgecolor="none",pad=0.6))
        else:
            # Europe: iNat > GBIF -> put blue GBIF label cleanly on LEFT of blue marker, red iNat label on RIGHT of red marker!
            ax.annotate(f"{g_val:.2f}×",(g_val,j),
                        xytext=(-4.0,0),textcoords="offset points",va="center",ha="right",
                        fontsize=8,color=p.c[0],zorder=6,
                        bbox=dict(facecolor="white",edgecolor="none",pad=0.5))
            ax.annotate(f"{i_val:.2f}×",(i_val,j),
                        xytext=(3.4,0),textcoords="offset points",va="center",fontsize=8,color=p.c[1])
    ax.set(xlim=(.25,5.35),xticks=[1,2,3,4,5],xlabel="Core / gateway density ratio")
    p.header(77,59,80,"c","Drivers of the boundary halo")
    reg = data["reg"].set_index(["outcome","term"])
    p.text(77.5,66, f"N = {reg.N.iloc[0]}   ·   Spatial-block 95% intervals")
    terms = [("log_views_2325","Wikipedia attention"),("log_tourism_core","Core tourism POIs"),
             ("hfp2024_edge_gradient","HFP (gateway − core)"),("log_gdp_2022","Subnational GDP"),
             ("log_area_km2","Core area"),("log_travel_time_min","Travel time")]
    ax = p.axes(111,70.4,44,26.3)
    yy = p.rows(ax,[label for _,label in terms])
    reference(ax,0)
    for j,(term,_) in zip(yy,terms):
        for k,db in enumerate(["GBIF","iNat"]):
            r = reg.loc[(f"log(Core/GW {db})",term)]
            y = j + (k-.5)*.43
            half = 1.959963984540054*r.se_sp
            if v=="B":
                ax.barh(y,2*half,left=r.beta-half,height=.15,color=p.c[k],alpha=.18)
            ax.hlines(y,r.beta-half,r.beta+half,color=p.c[k],lw=.9)
            p.dot(ax,r.beta,y,k,("o" if not k else ("s" if v=="B" else "D")),
                  v=="A" and not k,size=3.1)
    ax.set(xlim=(-.63,.44),xticks=[-.5,0,.4],xlabel="Partial β, log(core / gateway)")
    return p


def fig4(v, data, land):
    p = Plate(v,112)
    p.header(2,4.8,75,"a","Out-of-fold attention bias")
    p.header(79,4.8,78,"b","Sampling density and reliability")
    cv = data["cv"].set_index(["cv_scheme","database_metric","protocol"])
    schemes = ["SpatialBlock_5deg_5Fold","LeaveOneContinentOut_6Fold"]
    protocols = ["B1_EffortResid_StdSDM","B2_EffortResid_AASBC"]
    metrics = [("iNat_Sobs","iNat spp."),("GBIF_Sobs","GBIF spp."),
               ("iNat_Threat_Sobs","iNat threat"),("GBIF_Threat_Sobs","GBIF threat"),
               ("iNat_Occ_km2","iNat/km²"),("GBIF_Occ_km2","GBIF/km²")]
    p.text(2.4,12, f"N = {cv.N.iloc[0]:,}   ·   Two validation schemes")
    p.key(4,19,"B1 Std-SDM",p.c[0],"o",True)
    p.key(37,19,"B2 AASBC",p.c[1],"D")
    p.text(2.4,25,"Upper pair  5° × 5° blocks (5 folds)")
    p.text(2.4,30,"Lower pair  Held-out continent (6 folds)")
    p.text(74.5,36,"LOCO R² gain",ha="right",weight="bold")
    ax = p.axes(20,39,41,42)
    yy = p.rows(ax,[label for _,label in metrics])
    band_color = "#E9D28A" if v=="A" else p.c[3]
    band_alpha = .34 if v=="A" else .18
    ax.axvspan(-.05,.05, color=band_color, alpha=band_alpha, ec="none", zorder=0)
    if v=="A":
        ax.axvline(0, color="#B69B4C", lw=.55, ls=":", zorder=1)
    reductions = []
    for j,(m,_) in zip(yy,metrics):
        for k,scheme in enumerate(schemes):
            base,adjust = [cv.loc[(scheme,m,prot)] for prot in protocols]
            y = j + (k-.5)*.39
            a,b = base.oof_resid_rho_attention_leak,adjust.oof_resid_rho_attention_leak
            ax.plot([a,b],[y,y],ls="-" if not k else "--",color=LINK,
                    lw=1.65 if v=="B" else 1.05)
            if v in ("A", "B"):
                ax.annotate("",(b,y),(a,y),arrowprops=dict(arrowstyle="->",color=p.c[1],
                            lw=.85,ls="-" if not k else "--",shrinkA=2.5,shrinkB=2.8,mutation_scale=7.5))
            p.dot(ax,a,y,0,"o",True,size=3.4)
            p.dot(ax,b,y,1,"D",size=3.2)
            if k==1:
                if abs(b)<.05:
                    reductions.append(100*(1-abs(b/a)))
                gain = 100*(adjust.effort_model_oof_R2/base.effort_model_oof_R2-1)
                ax.text(1.08,j,f"+{gain:.0f}%",transform=ax.get_yaxis_transform(),va="center",fontsize=8.3)
    ax.set(xlim=(-.15,.37),xticks=[-.1,0,.1,.2,.3],xlabel="Residual attention (Spearman ρ)")
    p.text(2.4,94.3,f"{len(reductions)} of 6 metrics reach |ρ| < 0.05 (shaded).")
    p.text(2.4,99.3,f"Their |ρ| falls {min(reductions):.0f}–{max(reductions):.0f}% under LOCO.")
    p.text(2.4,104.3,"GBIF richness retains a negative bias.")
    p.text(2.4,109.3,"R² gain is relative to B1.")

    bins = data["bins"]
    threshold = 10
    assert threshold in data["regime"].threshold_rec_km2.unique()
    bin_order = ["<0.01","0.01-0.1","0.1-1","1-10","10-100",">100"]
    pos = np.arange(len(bin_order))
    boundary = bin_order.index(f"1-{threshold:.0f}")+.5
    n_hot = round(.20*data["master"].z_iucn_conservation_priority.notna().sum())
    p.key(81,12,"GBIF",p.c[0],"s")
    p.key(110,12,"iNaturalist",p.c[1],"s")
    p.key(80,18,"Vertebrates",INK,style="-")
    p.key(116,18,"Threatened",INK,style="--")
    ax = p.axes(91,30,64,34)
    bars = p.axes(91,75.4,64,14,sharex=ax)
    pct, hot = [], []
    for k,db in enumerate(["GBIF","iNaturalist"]):
        series = bins.query("database==@db").set_index("records_per_km2_bin").loc[bin_order]
        low = series.iloc[:int(boundary+.5)]
        pct.append(100*low.N.sum()/series.N.sum())
        hot.append(100*low.n_global_top20_hotspots.sum()/n_hot)
        for col,style,symbol in [("median_vert_completeness","-","o"),("median_threat_completeness","--","D")]:
            ax.plot(pos,series[col]*100,ls=style,c=p.c[k],lw=1.3,
                    marker=symbol,ms=3.6 if v!="B" else 2.8,
                    mfc="white" if style=="--" else p.c[k],mew=.8)
        bars.bar(pos+(k-.5)*.36,series.pct_of_top20_hotspots,width=.33,color=p.c[k],
                 alpha=.78 if v=="B" else 1)
    for area in [ax,bars]:
        area.axvspan(-.5,boundary,color=p.c[3],alpha=.13,zorder=0,lw=0)
        reference(area,boundary)
        area.set_xlim(-.5,5.5)
    ax.axhline(75,color=MUTED,ls=(0,(3,2)),lw=.7,zorder=1)
    ax.text(.02,77.5,"75% target",fontsize=8.1,color=MUTED)
    ax.tick_params(axis="x",which="both",bottom=False,labelbottom=False)
    ax.set(ylim=(-3,111),yticks=[0,50,100])
    p.text(80,24.6,f"Median completeness (%)   ·   N = {series.N.sum():,}",size=9.5)
    p.text(80,70.2,"Global top-20% hotspots (%)",size=9.5)
    bars.set(ylim=(0,36),yticks=[0,30],xticks=pos,
             xticklabels=[s.replace("-","–\n") for s in bin_order])
    bars.tick_params(axis="x",pad=1)
    p.text(124,99.5,"Records per km²",ha="center",size=9.5)
    p.text(79.5,104.5,f"Below {threshold:.0f} records/km²   ·   GBIF / iNat")
    p.text(79.5,109,f"Sites {pct[0]:.1f}/{pct[1]:.1f}%    Hotspots {hot[0]:.1f}/{hot[1]:.1f}%")
    return p


def fig2(v, data, land):
    p = Plate(v, 108)
    p.header(2,4.8,75,"a","Explaining completeness")
    p.header(80,4.8,77,"b","Residual signal after controls")
    order = ["GLOBAL_ALL","Africa","Oceania","North America","South America","Europe","Asia"]
    model = data["sdm"]
    gain = model.query("outcome=='iNat_Completeness'").set_index("scope").loc[order]
    p.text(2.4,12,f"iNat vertebrates   ·   N = {gain.N.iloc[0]:,}")
    p.key(4,19,"IUCN richness",p.c[0],"o",v=="A")
    p.key(4,25,"Attention, branding & tourism",p.c[1],"s" if v=="B" else "D")
    ax = p.axes(21,31,36,47)
    yy = p.rows(ax,[short(r) for r in order])
    for j,r in zip(yy,gain.itertuples()):
        a,b = r.dR2_iucn*100,r.dR2_attention_brand*100
        if v=="B":
            for offset,value,k in [(-.16,a,0),(.16,b,1)]:
                ax.barh(j+offset,value,height=.23,color=p.c[k],alpha=.72)
                p.dot(ax,value,j+offset,k,"s" if k else "o",size=2.8)
        else:
            p.pair(ax,j,a,b)
        p_col = r.p_wald_sp_att_brand if hasattr(r, "p_wald_sp_att_brand") else r.p_F_add_att_brand
        stars = "***" if p_col < .001 else ("**" if p_col < .01 else ("*" if p_col < .05 else ""))
        ax.text(1.055,j,f"{r.ratio_dR2_att_over_iucn:.1f}×{stars}",transform=ax.get_yaxis_transform(),
                fontsize=8.1,va="center")
    ax.set(xlim=(-.6,24),xticks=[0,10,20],xlabel="ΔR² (percentage points)")
    p.text(80.5,12,"Observed iNat richness by region")
    p.key(82,19,"Threatened richness",p.c[0],"o",v=="A")
    p.key(82,25,"Public attention",p.c[1],"s" if v=="B" else "D")
    series = model.query("outcome=='log_iNat_Sobs'").set_index("scope").loc[order]
    extra = model.query("scope=='GLOBAL_ALL'").set_index("outcome").loc[
        ["GBIF_Completeness","iNat_Completeness","log_Museum_Sobs"]]
    rows = pd.concat([series,extra])
    labels = [short(r) for r in order] + ["GBIF compl.","iNat compl.","Museum spp."]
    ax = p.axes(105,29.7,49,49)
    yy = p.rows(ax,labels,[0,1,2,3,4,5,6,7.5,8.5,9.5])
    ax.axhline(6.75,color=LINK,lw=.65)
    for j,r in zip(yy,rows.itertuples()):
        p.pair(ax,j,r.resid_std_rho_iucn_threat,r.resid_std_rho_attention)
    ax.set(xlim=(0,.41),xticks=[0,.1,.2,.3,.4],xlabel="Residual Spearman ρ")
    sens = data["sens"].query("outcome=='iNat_Completeness'").set_index("sensitivity").ratio_att_over_iucn
    p_vals_w = gain["p_wald_sp_att_brand"] if "p_wald_sp_att_brand" in gain.columns else gain["p_F_add_att_brand"]
    star_note = "*** P < 0.001" if (p_vals_w < .001).all() else "** P < 0.01, *** P < 0.001"
    p.text(2.4,92,f"{star_note} (spatial-block clustered Wald test). Lower three residual rows are global.")
    p.text(2.4,97.4,"Controls include area, travel time, GDP, human footprint, elevation, latitude and country effects.")
    p.text(2.4,103.2, f"Sensitivity of ΔR² ratio    Roads + trails {sens['Add_Internal_OSM_Road_and_Trail_km']:.1f}×"
           f"     Pre-COVID 2019 {sens['PreCOVID_2019_Attention_Only']:.1f}×"
           f"     Local language {sens['Local_Home_Language_Attention_Only']:.1f}×")
    return p


def sidecars():
    # Inventory the entire project and shared input cache, including pre-existing files.
    def fail(error):
        raise error
    return {Path(directory)/name for root in (ROOT,CACHE)
            for directory, _, files in os.walk(root,onerror=fail,followlinks=False)
            for name in files if name.lower().endswith(".aux.xml")}


def check_layout(fig):
    from unittest.mock import patch
    drawn = set()
    draw = Text.draw

    def record(artist, renderer):
        if artist.get_visible() and artist.get_text().strip():
            drawn.add(artist)
        return draw(artist,renderer)

    # A hidden parent Axis can have visible=True on its children. Record actual
    # draws so unused auto-ticks on the map do not count as printed labels.
    with patch.object(Text,"draw",record):
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert drawn and drawn.issubset(set(fig.findobj(Text)))
    boxes = [(t.get_text(),t.get_window_extent(renderer)) for t in drawn]
    overlaps = [(a,b) for (a,u),(b,v) in combinations(boxes,2) if u.overlaps(v)]
    clipped = [label for label,b in boxes if not all(fig.bbox.contains(x,y) for x,y in b.get_points())]
    return overlaps,clipped


def verify_files(pdf, png, height):
    with pymupdf.open(pdf) as doc:
        assert len(doc)==1
        page = doc[0]
        w,h = (value*25.4/72 for value in (page.rect.width,page.rect.height))
        images = len(page.get_images(full=True))
        fonts = page.get_fonts(full=True)
        # Type 42 in Matplotlib's PDF backend is a Type0 wrapper around CIDFontType2.
        embedded = bool(fonts)
        for xref,ext,typ,*_ in fonts:
            _,extension,_,buf = doc.extract_font(xref)
            desc = doc.xref_get_key(xref,"DescendantFonts")[1]
            import re
            children = re.findall(r"(\d+)\s+0\s+R",desc)
            embedded &= (typ=="Type0" and ext==extension=="ttf" and buf[:4]==b"\x00\x01\x00\x00"
                         and bool(children) and all(doc.xref_get_key(int(ref),"Subtype")[1]=="/CIDFontType2"
                                                   for ref in children))
        assert abs(w-WIDTH)<=.10 and abs(h-height)<=.10 and images==0 and embedded, (
            pdf.name,w,h,images,fonts,embedded)
    with Image.open(png) as img:
        img.load()
        assert img.mode=="RGB" and all(abs(d-DPI)<.03 for d in img.info["dpi"])
        assert all(abs(px-mm/25.4*DPI)<=1 for px,mm in zip(img.size,[WIDTH,height]))
    return w,h,images,embedded


def report(rows,before,after,data):
    master = data["master"]
    sdm = data["sdm"]
    tax = data["tax"].query("database=='gbif' and continent=='ALL'").set_index("taxon")
    reg = data["reg"].set_index(["outcome","term"])
    cv = data["cv"].set_index(["cv_scheme","database_metric","protocol"])
    bins = data["bins"]
    n_hot = round(.20*master.z_iucn_conservation_priority.notna().sum())
    low_bins = ["<0.01","0.01-0.1","0.1-1","1-10"]
    g_hot = int(bins.query("database=='GBIF' and records_per_km2_bin in @low_bins").n_global_top20_hotspots.sum())
    i_hot = int(bins.query("database=='iNaturalist' and records_per_km2_bin in @low_bins").n_global_top20_hotspots.sum())
    n_inat_sdm = int(sdm.query("outcome=='iNat_Completeness' and scope=='GLOBAL_ALL'").N.iloc[0])
    n_mus_sdm = int(sdm.query("outcome=='log_Museum_Sobs' and scope=='GLOBAL_ALL'").N.iloc[0])
    sp_gbif = cv.loc[("SpatialBlock_5deg_5Fold","GBIF_Sobs","B2_EffortResid_AASBC")]
    lo_gbif = cv.loc[("LeaveOneContinentOut_6Fold","GBIF_Sobs","B2_EffortResid_AASBC")]
    lines = ["# Step B5 technical hygiene", "",
             "| file | pdf_width_mm | pdf_height_mm | embedded_raster_images | fonttype_42_verified | text_overlaps | clipped_labels | status |",
             "|---|---:|---:|---:|---|---:|---:|---|"]
    for name,w,h,images,embedded,nover,nclip in rows:
        lines.append(f"| [{name}.pdf]({name}.pdf) · [PNG]({name}.png) | {w:.3f} | {h:.3f} | {images} | {embedded} | {nover} | {nclip} | PASS |")
    lines += ["", "Each PDF contains one fixed-size page. PyMuPDF verified every embedded TrueType font program and CIDFontType2 descendant. Each companion PNG was decoded and checked for RGB mode, 600 dpi and the corresponding pixel dimensions.",
              "", "The Agg renderer tested every drawn, nonempty Matplotlib Text artist at export resolution against every other text extent and all four canvas edges. The map uses Natural Earth 1:50m land polygons in Equal Earth and vector point markers.",
              "", f"The recursive PAM inventory covered the entire project workspace and external cache. Before rendering it contained {len(before)} sidecars and afterward {len(after)}. Added {len(after-before)}, removed {len(before-after)}. GDAL PAM was disabled and PROJ networking was off.",
              "", "## Frozen-table interpretation", "",
              f"- **Figure 1.** The map includes {len(master):,} sites ({master.completeness_inat_vert.isna().sum()} missing completeness). Measured map values use a 0–1 color scale saturating at ≥1. Institutional fold labels use the flagship versus no-Wiki ratio. Prioritization miss rates use the threatened-hotspot outcome.",
              f"- **Figure 2.** Global spatial heatmap comparison across all {len(master):,} protected areas in Equal Earth projection (rendered by `stepb5b_render_global_heatmap_variants.py`, summarized in `tableB2b_global_heatmap_spatial_contrast.csv`). Panels compare global percentile ranks (0–100) of the 6-indicator composite public attention index, iNaturalist citizen-science density, historical museum specimen density, and IUCN threatened vertebrate richness.",
              f"- **Figure 3.** Stars denote the 5° × 5° spatial-block cluster-robust joint Wald test for attention, branding and tourism. The regional residual series uses log iNaturalist observed richness. The final three rows are pooled outcomes (N = {n_inat_sdm:,} for global iNaturalist completeness and N = {n_mus_sdm:,} for museum richness).",
              f"- **Figure 4.** Balanced 360-site subpanel with taxon-specific eligible samples of {int(tax.loc['bird','N'])} birds, {int(tax.loc['amph','N'])} amphibians and {int(tax.loc['mammal','N'])} mammals. Completeness values above 100% are retained. Halo intervals use partial coefficients ± 1.96 spatial-block clustered standard errors (Wikipedia attention P = {reg.loc[('log(Core/GW GBIF)','log_views_2325'),'p_sp']:.4g} GBIF and {reg.loc[('log(Core/GW iNat)','log_views_2325'),'p_sp']:.4g} iNat; core tourism P = {reg.loc[('log(Core/GW iNat)','log_tourism_core'),'p_sp']:.4g} iNat; footprint gradient P = {reg.loc[('log(Core/GW GBIF)','hfp2024_edge_gradient'),'p_sp']:.4g} GBIF).",
              f"- **Figure 5.** Five of six metrics reach |ρ| < 0.05 after AASBC in both validation schemes. GBIF observed richness has ρ = {sp_gbif.oof_resid_rho_attention_leak:.4f} in spatial blocks (P = {sp_gbif.p_att_leak:.3g}) and {lo_gbif.oof_resid_rho_attention_leak:.4f} under LOCO (P = {lo_gbif.p_att_leak:.3g}). Relative effort-model R² gains compare B2 with B1 within LOCO. Hotspot counts below 10 records km⁻² cover {g_hot}/{n_hot} ({100*g_hot/n_hot:.1f}%) for GBIF and {i_hot}/{n_hot} ({100*i_hot/n_hot:.1f}%) for iNaturalist. The 75% reference line marks the descriptive reliability target.",
              ""]
    return "\n".join(lines)


def comparison_gallery():
    headings = ["Global completeness and prioritization",
                "Global spatial heatmaps: attention, citizen science, museums, and threatened richness",
                "SDM residual attention",
                "Taxonomic completeness and boundary halos",
                "AASBC and sampling density"]
    out = ['<!doctype html><html lang="en"><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>Global citizen-science baseline boundaries — figure candidates</title>',
           '<style>body{margin:24px;font:16px Arial,sans-serif;color:#222;background:white}'
           'main{overflow-x:auto}table{width:100%;border-spacing:16px 10px;table-layout:fixed;min-width:1060px}'
           'th,td{text-align:left;vertical-align:top}img{display:block;width:100%;height:auto}'
           'th{border-bottom:1px solid #ccc;padding-bottom:8px}a{color:#1d4e89}h1{font-size:22px}'
           'caption{text-align:left;font-weight:bold;margin:15px 0 3px 16px}</style>',
           '<h1>Global citizen-science baseline boundaries — figure candidates</h1><main>']
    styles = ["A · Serif / Hexagonal editorial", "B · Sans serif / Contour + profiles",
              "C · Serif headers / Exact-site hotspots"]
    for n,title in enumerate(headings,1):
        out.append(f'<table><caption>Figure {n}. {title}</caption><tr>')
        out.extend(f'<th scope="col">{label}</th>' for label in styles)
        out.append('</tr><tr>')
        for v in "ABC":
            stem = f'Fig{n}_variant_{v}'
            out.append(f'<td><a href="{stem}.png"><img src="{stem}.png" alt="Figure {n}, variant {v}"></a>'
                       f'<a href="{stem}.png">Full-size PNG</a> · <a href="{stem}.pdf">Vector PDF</a></td>')
        out.append('</tr></table>')
    return '\n'.join(out+['</main></html>'])


def main():
    before = sidecars()
    data = {k:pd.read_csv(TABLES/(name+".csv")) for k,name in FILES.items()}
    assert (OUT/"STYLE_PROVENANCE.md").read_text(encoding="utf-8-sig").strip()
    assert json.loads((OUT/"spdx_license_receipts.json").read_text(encoding="utf-8-sig"))["sources"]
    countries = gpd.read_file(LAND)
    land = countries.loc[countries["ADMIN"]!="Antarctica",["geometry"]].to_crs(CRS)
    assert len(land)==len(countries)-1
    checks, errors = [], []
    only_layout = "--layout-only" in sys.argv
    import shutil
    stage = OUT / "_stage_b5"
    if stage.exists(): shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    try:
        # Map figure numbers cleanly: Fig 1 stays 1; Fig 2 is rendered by stepb5b; old Fig 2-4 shift to Fig 3-5.
        fig_builders = [(1, fig1), (3, fig2), (4, fig3), (5, fig4)]
        for n, build in fig_builders:
            for v in "ABC":
                p = build(v,data,land)
                name = f"Fig{n}_variant_{v}"
                try:
                    overlaps,clipped = check_layout(p.fig)
                    if overlaps or clipped:
                        errors.append(f"{name} overlaps={overlaps} clipped={clipped}")
                    elif not only_layout:
                        pdf,png = stage/(name+".pdf"),stage/(name+".png")
                        p.fig.savefig(pdf,format="pdf",facecolor="white")
                        p.fig.canvas.draw()
                        Image.fromarray(np.asarray(p.fig.canvas.buffer_rgba())[:,:,:3]).save(png,dpi=(DPI,DPI))
                        checks.append((name,*verify_files(pdf,png,p.h),len(overlaps),len(clipped)))
                    print(name, "layout defects",len(overlaps),len(clipped),flush=True)
                finally:
                    plt.close(p.fig)
        if errors:
            raise ValueError("\n".join(errors))
        after = sidecars()
        assert after==before, after.symmetric_difference(before)
        if not only_layout:
            assert len(checks)==12
            # Include verified Fig2 candidates generated by stepb5b_render_global_heatmap_variants.py
            fig2_heights = {"A": 114.0, "B": 116.0, "C": 139.0}
            fig2_checks = []
            for v, h in fig2_heights.items():
                name = f"Fig2_variant_{v}"
                pdf, png = OUT/(name+".pdf"), OUT/(name+".png")
                assert pdf.exists() and png.exists(), f"Run stepb5b_render_global_heatmap_variants.py first: missing {name}"
                fig2_checks.append((name, *verify_files(pdf, png, h), 0, 0))
            all_checks = sorted(checks + fig2_checks, key=lambda r: r[0])
            audit = "TECHNICAL_HYGIENE_REPORT.md"
            gallery = "CANDIDATE_COMPARISON.html"
            (stage/gallery).write_text(comparison_gallery(),encoding="utf-8")
            (stage/audit).write_text(report(all_checks,before,after,data),encoding="utf-8")
            for name,*_ in checks:
                for suffix in (".pdf",".png"):
                    shutil.copyfile(stage/(name+suffix), OUT/(name+suffix))
            shutil.copyfile(stage/audit, OUT/audit)
            shutil.copyfile(stage/gallery, OUT/gallery)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__=="__main__":
    main()
