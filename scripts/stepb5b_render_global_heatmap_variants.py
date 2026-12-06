"""Render three global heatmap candidates from the frozen Step B master panel.

Use --layout-only to draw at print resolution and audit text without exporting.
The default run verifies the staged PDF/PNG pairs before publishing candidates.
"""
import argparse
import os
import re
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

# Set up native geospatial libraries and isolate the font cache before imports.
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
MPL_CACHE = tempfile.TemporaryDirectory(prefix="global_cs_b5b_")
os.environ["MPLCONFIGDIR"] = MPL_CACHE.name

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
import shapely
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from PIL import Image
from pyproj import Transformer
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr, zscore
from shapely.geometry.polygon import orient


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "04_results_tables/global_6continent_master_panel_1544.csv"
SUMMARY_CSV = ROOT / "04_results_tables/tableB2b_global_heatmap_spatial_contrast.csv"
OUT = ROOT / "05_figures/figure_candidates"
CACHE = Path(os.environ.get("EXTERNAL_DATA_CACHE", "./external_cache"))
LAND = CACHE / "polygons/natural_earth/ne_50m_admin_0_countries.shp"
CRS = "+proj=eqearth +lon_0=0 +datum=WGS84 +units=m +type=crs"
WIDTH, DPI = 159.20, 600
HEIGHT = {"A": 114.0, "B": 116.0, "C": 139.0}
INK, MUTED = "#1F2937", "#475569"
PALETTES = {
    "A": ["#FBF0C4", "#F5BE58", "#E3773B", "#B72D44", "#540E39"],
    "B": ["#FCE9B8", "#F3A357", "#D44D49", "#871C4E", "#2C1040"],
    "C": ["#FDE98C", "#F4A33A", "#D84D65", "#8E2288", "#2E0C61"],
}
ATTENTION = ["log_views_2325", "is_wiki_int", "is_flagship_np", "is_whs_harmonized",
             "has_cableway_core_or_gw5km", "log_tourism_core"]
OUTCOMES = ["log_inat_occ_km2", "log_museum_occ_km2", "iucn_threatened_mean"]
TITLES = ["Composite public attention", "Citizen-science density (iNaturalist)",
          "Historical museum specimen density", "IUCN threatened vertebrate richness"]
REGIONS = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]


@dataclass
class Sites:
    xy: np.ndarray
    lat: np.ndarray
    pct: np.ndarray             # rows are sites, columns follow TITLES
    rho: np.ndarray             # raw-value Spearman correlation matrix
    pval: np.ndarray            # raw-value Spearman p-value matrix
    latitude_medians: tuple
    continent_medians: np.ndarray
    summary_rows: list


def read_sites(project):
    columns = ["pa_id", "continent", "lat", "lon", *ATTENTION, *OUTCOMES]
    master = pd.read_csv(MASTER, usecols=columns, float_precision="round_trip")
    assert len(master) == 1544 and master.pa_id.is_unique and master.notna().all().all()
    assert set(master.continent) == set(REGIONS)
    assert np.isfinite(master[columns[2:]].to_numpy()).all()
    lat = master.lat.to_numpy()
    assert np.all(np.abs(master.lon) <= 180) and np.all((-59 <= lat) & (lat <= 84))
    xy = np.column_stack(project.transform(master.lon, lat))
    att = zscore(master[ATTENTION].to_numpy(), axis=0, ddof=0).mean(axis=1)
    raw = np.column_stack((att, master[OUTCOMES].to_numpy()))
    pct = (rankdata(raw, method="min", axis=0) - 1.0) / (len(raw) - 1.0) * 100.0
    assert pct.shape == (1544, 4) and np.isfinite(xy).all() and np.isfinite(raw).all()
    assert np.all((pct >= 0) & (pct <= 100))
    sp = spearmanr(raw, axis=0)
    rho, pval = sp.statistic, sp.pvalue
    assert np.isfinite(rho).all() and np.isfinite(pval).all()
    np.testing.assert_allclose(spearmanr(pct, axis=0).statistic, rho, atol=1e-12, rtol=0)
    lat_groups = (np.abs(lat) <= 23.5, (23.5 < lat) & (lat <= 60))
    latitude_medians = tuple(np.median(pct[mask, 3]) for mask in lat_groups)
    medians = np.stack([np.median(pct[master.continent.eq(r)], axis=0) for r in REGIONS])

    trop = np.abs(lat) <= 23.5
    ntemp = (23.5 < lat) & (lat <= 60.0)
    stemp = lat < -23.5
    groups = [
        ("Global", "ALL", np.ones(len(master), dtype=bool)),
        ("Latitudinal_Band", "Tropics_absLat_le_23.5", trop),
        ("Latitudinal_Band", "N_Temperate_23.5_to_60", ntemp),
        ("Latitudinal_Band", "S_Temperate_lt_neg23.5", stemp),
        *[("Continent", reg, master.continent.eq(reg).to_numpy()) for reg in REGIONS],
    ]
    summary_rows = []
    for gtype, gname, mask in groups:
        sub_r, sub_p = raw[mask], pct[mask]
        def _sp(a, b):
            res = spearmanr(sub_r[:, a], sub_r[:, b])
            return round(float(res.statistic), 4), f"{float(res.pvalue):.3e}"
        r_ai, p_ai = _sp(0, 1)
        r_am, p_am = _sp(0, 2)
        r_au, p_au = _sp(0, 3)
        r_iu, p_iu = _sp(1, 3)
        r_mu, p_mu = _sp(2, 3)
        r_im, p_im = _sp(1, 2)
        summary_rows.append({
            "group_type": gtype,
            "group": gname,
            "N": int(mask.sum()),
            "med_pct_attention": round(float(np.median(sub_p[:, 0])), 2),
            "med_pct_inat": round(float(np.median(sub_p[:, 1])), 2),
            "med_pct_museum": round(float(np.median(sub_p[:, 2])), 2),
            "med_pct_iucn_threat": round(float(np.median(sub_p[:, 3])), 2),
            "pct_zero_inat": round(float((sub_r[:, 1] == 0).mean() * 100.0), 2),
            "pct_zero_museum": round(float((sub_r[:, 2] == 0).mean() * 100.0), 2),
            "rho_att_inat": r_ai, "p_att_inat": p_ai,
            "rho_att_museum": r_am, "p_att_museum": p_am,
            "rho_att_iucn": r_au, "p_att_iucn": p_au,
            "rho_inat_iucn": r_iu, "p_inat_iucn": p_iu,
            "rho_museum_iucn": r_mu, "p_museum_iucn": p_mu,
            "rho_inat_museum": r_im, "p_inat_museum": p_im,
        })
    return Sites(xy, lat, pct, rho, pval, latitude_medians, medians, summary_rows)


def polygons(geometry):
    """Yield polygonal parts, ignoring line remnants of geometry repair."""
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from polygons(part)


def polygon_path(geometries):
    """Use opposite ring windings so land fills and clip paths preserve lakes."""
    rings = []
    for geometry in geometries:
        for poly in polygons(geometry):
            poly = orient(poly, sign=1)
            for ring in (poly.exterior, *poly.interiors):
                vertices = np.asarray(ring.coords)[:, :2]
                rings.append(MplPath(vertices, closed=True))
    return MplPath.make_compound_path(*rings)


class Basemap:
    def __init__(self, project):
        self.project = project
        countries = gpd.read_file(LAND, columns=["ADMIN"])
        land = countries.loc[countries.ADMIN.ne("Antarctica")].to_crs(CRS)
        assert len(land) == len(countries) - 1
        parts = [p for g in land.geometry for p in polygons(shapely.make_valid(g))]
        coast = shapely.union_all(parts)
        # 8-12 km generalization equals ~0.015 mm on a 65 mm global panel,
        # keeping 4 repeated maps and clipped contour bands razor-sharp yet compact.
        coast_disp = coast.simplify(6000, preserve_topology=True)
        self.heat_clip = polygon_path([coast.simplify(12000, preserve_topology=True)])
        self.coast = polygon_path([coast_disp])
        self.countries = polygon_path([g.simplify(6000, preserve_topology=True) for g in parts])

        lat = np.linspace(-59, 84, 241)
        lon = np.linspace(-180, 180, 361)
        frame_lon = np.r_[np.full(lat.size, -180), lon, np.full(lat.size, 180), lon[::-1]]
        frame_lat = np.r_[lat, np.full(lon.size, 84), lat[::-1], np.full(lon.size, -59)]
        self.frame = np.column_stack(project.transform(frame_lon, frame_lat))
        self.xlim = tuple(project.transform([-180, 180], [0, 0])[0])
        self.ylim = tuple(self.y_at([-59, 84]))
        self.tropics = [project.transform(lon, np.full(lon.size, deg)) for deg in (-23.5, 23.5)]

    def y_at(self, lat):
        return np.asarray(self.project.transform(np.zeros_like(lat), lat)[1])

    def draw(self, ax, contour=False):
        ax.set(xlim=self.xlim, ylim=self.ylim, aspect="equal")
        ax.set_axis_off()
        ocean = Polygon(self.frame, closed=True, fc="#E8F1F8", ec="#94A3B8",
                        lw=0.38, zorder=0, clip_on=False)
        ax.add_patch(ocean)
        for path, face, edge, width, order in [
            (self.coast, "#F5F3EE", "none", 0, 1),
            (self.countries, "#F5F3EE", "#B4BEC8", 0.18, 1),
            (self.coast, "none", "#52606D", 0.40, 3 if contour else 2),
        ]:
            layer = PathPatch(path, fc=face, ec=edge, lw=width, zorder=order,
                              joinstyle="round")
            ax.add_patch(layer)
            layer.set_clip_path(ocean)
        for x, y in self.tropics:
            line, = ax.plot(x, y, color="#64748B", alpha=0.45, lw=0.35,
                            ls=(0, (3, 2)), zorder=2.5)
            line.set_clip_path(ocean)


class Plate:
    """Place axes and labels in millimetres from the top-left page corner."""
    def __init__(self, variant):
        self.variant, self.height = variant, HEIGHT[variant]
        self.cmap = LinearSegmentedColormap.from_list("heat_" + variant, PALETTES[variant])
        family = "DejaVu Serif" if variant == "A" else "Arial"
        self.title_family = "Georgia" if variant == "C" else family
        mpl.rcParams.update({
            "font.family": family, "font.size": 7.5, "text.color": INK,
            "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.45,
            "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.45,
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": None,
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
            "pdf.compression": 7, "path.simplify": False,
        })
        self.fig = plt.figure(figsize=(WIDTH / 25.4, self.height / 25.4), dpi=DPI)

    def box(self, x, y, w, h):
        return x / WIDTH, 1 - (y + h) / self.height, w / WIDTH, h / self.height

    def axes(self, x, y, w, h):
        return self.fig.add_axes(self.box(x, y, w, h))

    def text(self, x, y, text, size, **style):
        return self.fig.text(x / WIDTH, 1 - y / self.height, text, va="center",
                             fontsize=size, **style)

    def header(self, index, x, y):
        tag = "abcd"[index]
        if self.variant == "A":
            tag = f"({tag})"
        if self.variant == "C":
            tag = tag.upper()
            left, bottom, w, h = self.box(x - 0.8, y - 3.0, 75, 6)
            self.fig.add_artist(Rectangle((left, bottom), w, h, fc="#F3F4F6", ec="none",
                                          transform=self.fig.transFigure, zorder=1))
        self.text(x, y, tag, 10, weight="bold", family=self.title_family)
        self.text(x + (6.6 if self.variant == "A" else 4.8), y, TITLES[index],
                  8.4, weight="bold", family=self.title_family)

    def map_axes(self, world, x, y, width):
        # The adjacent profile gets this exact box height and projected y range.
        height = width * np.ptp(world.ylim) / np.ptp(world.xlim)
        ax = self.axes(x, y, width, height)
        world.draw(ax, contour=self.variant == "B")
        return ax, height

    def colorbar(self, y, label_y, n):
        width = 72.0
        ax = self.axes((WIDTH - width) / 2, y, width, 2.0)
        for i in range(128):
            ax.add_patch(Rectangle((100*i/128, 0), 100/128, 1,
                                   fc=self.cmap((i + 0.5)/128), ec="none", antialiased=False))
        ax.set(xlim=(0, 100), ylim=(0, 1), yticks=[], xticks=[0, 25, 50, 75, 100])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=1.6, pad=1.6, labelsize=6.8)
        self.text(WIDTH / 2, label_y,
                  f"Global percentile rank (0–100 across N = {n:,} protected areas)",
                  7.8, ha="center")


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def render_a(p, sites, world):
    rho = sites.rho
    tropical, temperate = sites.latitude_medians
    subtitles = [
        f"6-indicator index · ρ vs. IUCN = {signed(rho[0, 3])}",
        f"ρ vs. attention = {signed(rho[1, 0])} · ρ vs. IUCN = {signed(rho[1, 3])}",
        f"ρ vs. attention = {signed(rho[2, 0])} · ρ vs. IUCN = {signed(rho[2, 3])}",
        f"Median pct. · Tropics {tropical:.1f} · N. temperate {temperate:.1f}",
    ]
    for index, subtitle in enumerate(subtitles):
        x, y = 3.2 + 78.5*(index % 2), 4.8 + 44.5*(index // 2)
        p.header(index, x, y)
        p.text(x, y + 5.0, subtitle, 7.4, color=MUTED)
        ax, _ = p.map_axes(world, x, y + 8.8, 74.0)
        ax.hexbin(*sites.xy.T, C=sites.pct[:, index], gridsize=(38, 17), mincnt=1,
                  extent=(*world.xlim, *world.ylim), reduce_C_function=np.mean,
                  cmap=p.cmap, vmin=0, vmax=100, linewidths=0.22,
                  edgecolors="#FFFFFF", zorder=3)
    p.colorbar(93.2, 101.8, len(sites.lat))
    p.text(WIDTH / 2, 106.6, "Each occupied hexagon shows the mean site percentile. "
           "Dashed lines mark the Tropics (±23.5°).", 7.0, ha="center")
    p.text(WIDTH / 2, 110.7, "Correlations use individual sites. "
           f"Museum and iNaturalist densities have Spearman ρ = {signed(rho[2, 1])}.",
           7.0, ha="center")


def smooth_maps(sites, world):
    """Evaluate isotropic kernels in projected metres, sharing weights across panels."""
    gx = np.linspace(*world.xlim, 150)
    gy = np.linspace(*world.ylim, 75)
    xx, yy = np.meshgrid(gx, gy)
    centers = np.column_stack((xx.ravel(), yy.ravel()))
    means = np.full((len(centers), 4), np.nan)
    for start in range(0, len(centers), 384):
        rows = slice(start, start + 384)
        squared = cdist(centers[rows], sites.xy, metric="sqeuclidean")
        weights = np.exp(-squared / (2 * (1.05e6)**2))
        total = weights.sum(axis=1, keepdims=True)
        np.divide(weights @ sites.pct, total, out=means[rows], where=total >= 0.16)
    return gx, gy, np.ma.masked_invalid(means.reshape(len(gy), len(gx), 4))


def render_b(p, sites, world):
    gx, gy, means = smooth_maps(sites, world)
    lat = np.linspace(-55, 72, 255)
    weights = np.exp(-0.5 * ((lat[:, None] - sites.lat) / 6.0)**2)
    profiles = (weights @ sites.pct) / weights.sum(axis=1, keepdims=True)
    py = world.y_at(lat)
    tropic_y = world.y_at([-23.5, 23.5])
    rho = sites.rho
    tropical, temperate = sites.latitude_medians
    subtitles = [
        f"6-indicator index · ρ vs. IUCN = {signed(rho[0, 3])}",
        f"ρ vs. attention = {signed(rho[1, 0])} · ρ vs. IUCN = {signed(rho[1, 3])}",
        f"ρ vs. attention = {signed(rho[2, 0])} · ρ vs. IUCN = {signed(rho[2, 3])}",
        f"Median pct. · Tropics {tropical:.1f} · N. temperate {temperate:.1f}",
    ]
    for index, subtitle in enumerate(subtitles):
        x, y = 3.2 + 78.4*(index % 2), 4.8 + 46.2*(index // 2)
        p.header(index, x, y)
        p.text(x, y + 4.6, subtitle, 7.0, color=MUTED)
        map_y, width = y + 8.6, 60.0
        ax, h = p.map_axes(world, x, map_y, width)
        land_clip = PathPatch(world.heat_clip, transform=ax.transData)
        ax.contourf(gx, gy, means[:, :, index], levels=np.linspace(0, 100, 11),
                    cmap=p.cmap, extend="neither", zorder=2, clip_path=land_clip,
                    corner_mask=False, antialiased=False)
        ax.scatter(*sites.xy.T, s=0.55, c=INK, alpha=0.30, linewidths=0, zorder=4)

        strip_x, strip_w = x + width + 2.0, 12.6
        profile = p.axes(strip_x, map_y, strip_w, h)
        profile.set(xlim=(0, 100), ylim=world.ylim, xticks=[0, 50, 100], yticks=[])
        profile.axhspan(*tropic_y, fc="#E9D28A", alpha=0.35, ec="none")
        profile.axvline(50, color=MUTED, ls=(0, (3, 2)), lw=0.5)
        color = "#1B6B63" if index == 3 else "#871C4E"
        profile.fill_betweenx(py, 0, profiles[:, index], color=color, alpha=0.14, lw=0)
        profile.plot(profiles[:, index], py, color=color, lw=1.05)
        profile.spines[["top", "right", "left"]].set_visible(False)
        profile.tick_params(axis="x", length=1.8, pad=1.5, labelsize=6.3,
                            labelbottom=index >= 2)
        if index >= 2:
            profile.set_xlabel("Pct.", fontsize=6.8, labelpad=1.2)
        if index == 1:
            p.text(strip_x + strip_w/2, map_y - 2.3, "±23.5°", 6.5, ha="center", color=MUTED)
    p.colorbar(98.2, 107.1, len(sites.lat))
    p.text(WIDTH / 2, 112.8, "Land contours show local means (Gaussian σ = 1,050 km). "
           "Profiles show mean site percentile by latitude (σ = 6°).", 7.1, ha="center")


def continent_strip(p, medians):
    p.text(3.2, 93.8, "Continental median percentile", 8.4, weight="bold", family="Georgia")
    labels = ["Africa", "Asia", "Europe", "N. America", "Oceania", "S. America"]
    for index, name in enumerate(["A   Attention", "B   iNaturalist", "C   Museum", "D   IUCN threatened"]):
        x, width = 21.0 + index*34.3, 30.4
        p.text(x + width/2, 99.0, name, 7.4, weight="bold", ha="center")
        ax = p.axes(x, 101.2, width, 19.8)
        ax.set(xlim=(-2, 102), ylim=(5.5, -0.5), xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.axvline(50, color="#B4BEC8", lw=0.5, ls=(0, (2, 2)), zorder=0)
        for j, value in enumerate(medians[:, index]):
            ax.hlines(j, 0, 100, color="#DCE1E5", lw=0.48)
            ax.hlines(j, 0, value, color=p.cmap(value/100), lw=1.65)
            ax.scatter(value, j, s=11, color=p.cmap(value/100), edgecolors=INK,
                       linewidths=0.3, zorder=3)
            if index == 0:
                p.text(18.6, 101.2 + (j + 0.5)*19.8/6, labels[j], 7.1, ha="right")


def render_c(p, sites, world):
    rho = sites.rho
    tropical, temperate = sites.latitude_medians
    subtitles = [
        f"6-indicator index · ρ vs. IUCN = {signed(rho[0, 3])}",
        f"ρ vs. attention = {signed(rho[1, 0])} · ρ vs. IUCN = {signed(rho[1, 3])}",
        f"ρ vs. attention = {signed(rho[2, 0])} · ρ vs. IUCN = {signed(rho[2, 3])}",
        f"Median pct. · Tropics {tropical:.1f} · N. temperate {temperate:.1f}",
    ]
    for index, subtitle in enumerate(subtitles):
        x, y = 3.2 + 78.5*(index % 2), 4.6 + 44.0*(index // 2)
        p.header(index, x, y)
        p.text(x, y + 4.8, subtitle, 6.9, color=MUTED)
        ax, _ = p.map_axes(world, x, y + 8.0, 74.0)
        order = np.argsort(sites.pct[:, index], kind="stable")
        pct, xy = sites.pct[order, index], sites.xy[order]
        hot = pct >= 90
        ax.scatter(*xy[hot].T, c=pct[hot], cmap=p.cmap, vmin=0, vmax=100,
                   s=15, alpha=0.18, edgecolors="none", zorder=3)
        dots = ax.scatter(*xy.T, c=pct, cmap=p.cmap, vmin=0, vmax=100,
                          s=1.8 + 6.8*(pct/100.0)**1.6, edgecolors=INK,
                          linewidths=0.10, zorder=4)
        assert len(dots.get_offsets()) == len(sites.lat)
    continent_strip(p, sites.continent_medians)
    p.colorbar(123.6, 131.8, len(sites.lat))
    p.text(WIDTH / 2, 136.4, "Larger dots indicate higher site ranks; halos mark ranks ≥90. "
           "Dotted guides in continental strips mark the 50th percentile.", 6.95, ha="center")


def sidecars():
    """Inventory both complete trees, including any pre-existing PAM files."""
    def fail(error):
        raise error
    return {Path(directory) / name for root in (ROOT, CACHE)
            for directory, _, files in os.walk(root, onerror=fail, followlinks=False)
            for name in files if name.lower().endswith(".aux.xml")}


def check_layout(fig):
    drawn = set()
    draw = Text.draw

    def record(artist, renderer):
        if artist.get_visible() and artist.get_text().strip():
            drawn.add(artist)
        return draw(artist, renderer)

    with patch.object(Text, "draw", record):
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert drawn and drawn.issubset(set(fig.findobj(Text)))
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in drawn]
    overlaps = [(a, b) for (a, u), (b, v) in combinations(boxes, 2) if u.overlaps(v)]
    clipped = [label for label, box in boxes
               if not all(fig.bbox.contains(x, y) for x, y in box.get_points())]
    return overlaps, clipped


def verify_files(pdf, png, height):
    size = pdf.stat().st_size
    assert size < 6_000_000, (pdf.name, size)
    with pymupdf.open(pdf) as doc:
        assert len(doc) == 1
        page = doc[0]
        w, h = (value * 25.4/72 for value in (page.rect.width, page.rect.height))
        images, image_info = len(page.get_images(full=True)), len(page.get_image_info())
        assert abs(w - WIDTH) <= 0.10 and abs(h - height) <= 0.10
        assert images == 0 and image_info == 0, (pdf.name, images, image_info)
        fonts = page.get_fonts(full=True)
        assert fonts
        for xref, ext, typ, *_ in fonts:
            _, extension, _, buf = doc.extract_font(xref)
            desc = doc.xref_get_key(xref, "DescendantFonts")[1]
            children = re.findall(r"(\d+)\s+0\s+R", desc)
            assert typ == "Type0" and ext == extension == "ttf" and buf[:4] == b"\x00\x01\x00\x00"
            assert children and all(doc.xref_get_key(int(ref), "Subtype")[1] == "/CIDFontType2"
                                    for ref in children)
    with Image.open(png) as img:
        img.load()
        assert img.mode == "RGB" and all(abs(d - DPI) < 0.03 for d in img.info["dpi"])
        assert all(abs(px - mm/25.4*DPI) <= 1 for px, mm in zip(img.size, [WIDTH, height]))
    return (f"| {pdf.stem[-1]} | {w:.2f} × {h:.2f} | {size:,} | {images} / {image_info} "
            "| embedded | RGB · 600 dpi | 0 / 0 |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-only", action="store_true", help="audit all layouts without exporting")
    args = parser.parse_args()
    before = sidecars()
    import shutil
    stage = None
    if not args.layout_only:
        OUT.mkdir(parents=True, exist_ok=True)
        stage = OUT / "_stage_b5b"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
    try:
        project = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
        sites, world = read_sites(project), Basemap(project)
        rows, defects = [], []
        for variant, render in [("A", render_a), ("B", render_b), ("C", render_c)]:
            plate = Plate(variant)
            try:
                render(plate, sites, world)
                overlaps, clipped = check_layout(plate.fig)
                print(f"Variant {variant}: {len(overlaps)} overlaps, {len(clipped)} clipped labels",
                      flush=True)
                if overlaps or clipped:
                    defects.append(f"{variant}: overlaps={overlaps}, clipped={clipped}")
                elif stage is not None:
                    stem = f"Fig2_variant_{variant}"
                    pdf, png = stage / (stem + ".pdf"), stage / (stem + ".png")
                    plate.fig.savefig(pdf, format="pdf", facecolor="white")
                    plate.fig.canvas.draw()
                    rgb = np.asarray(plate.fig.canvas.buffer_rgba())[:, :, :3]
                    Image.fromarray(rgb).save(png, dpi=(DPI, DPI))
                    rows.append(verify_files(pdf, png, plate.height))
            finally:
                plt.close(plate.fig)
        if defects:
            raise ValueError("\n".join(defects))
        after = sidecars()
        assert before == after, before.symmetric_difference(after)
        print(f"{len(sites.lat):,} finite sites; six Spearman pairs verified; "
              f"PAM sidecars added: {len(after - before)}, removed: {len(before - after)}.")
        if stage is not None:
            pd.DataFrame(sites.summary_rows).to_csv(SUMMARY_CSV, index=False)
            for file in sorted(stage.iterdir()):
                shutil.copyfile(file, OUT / file.name)
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    with MPL_CACHE:
        main()
