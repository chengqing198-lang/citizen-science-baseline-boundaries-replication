# The Attention-Confounded Baseline — Global Replication Package

Reproducible analysis code, harmonized six-continent protected-area panel ($N = 1,544$ exact protected areas across 143 countries and territories), all 13 audited empirical summary tables (406 rows), verified 53-reference bibliography, and five 159.2 mm pure-vector figures accompanying:

> **Chenchen Wang** (2026). *The Attention-Confounded Baseline: Global Boundaries and Attention-Aware Correction of Citizen-Science Biodiversity Monitoring in Protected Areas*.

## Repository Structure

- `data/catalog/` — Quota-stratified six-continent catalog of 1,544 exact protected-area polygons (`global_6continent_pa_catalog_v1.csv`).
- `data/raw_metrics/` — Reconciled GBIF/iNaturalist/museum core and gateway species metrics (`0` cross-metric or class-summation mismatches), 84-month multilingual Wikimedia pageviews (with aggregate harvest counters in `wikimedia_fetch_audit_receipt.json`), and polygon-level environmental, socioeconomic, and OpenStreetMap infrastructure extracts.
- `tables/` — Analysis-ready master panel (`global_6continent_master_panel_1544.csv`), all 13 audited summary tables (`tableB1` through `tableB6`, including `tableB2b_global_heatmap_spatial_contrast.csv` for Fig. 2), and `summary_key_metrics.json`.
- `figures/` — Final 159.20 mm pure-vector ISO A4 main figures (`Fig1.pdf`–`Fig5.pdf`, zero embedded raster images, TrueType Type 42 fonts) with 600 DPI PNG previews, human selection record, and SPDX style provenance.
- `scripts/` — End-to-end pipeline scripts covering catalog assembly, raster/OSM extraction, Wikimedia harvesting, locked-geometry GBIF reconciliation (`stepb3c_reconcile_gbif_geometry_and_caps.py`), statistical modeling and AASBC spatial cross-validation (`stepb4_global_cs_boundaries_and_aasbc.py`), pure-vector figure rendering (`stepb5_render_figures.py`, `stepb5b_render_global_heatmap_variants.py`), and deterministic manuscript compilation (`stepb6_compile_deliverables.py`).
- `bibliography/` — Verified Crossref BibTeX bibliography (`references.bib`, 53/53 DOI-verified references).
- `verify_replication_package.py` & `SHA256SUMS.json` — Offline cryptographic integrity, headline-metric, and pure-vector figure verifier.

## Key Empirical Findings Audited in `tables/`

1. **Hemispheric & institutional completeness cliffs (`tableB1`, `tableB1b`)**: Globally, median GBIF vertebrate completeness reaches 64.4% versus 14.3% on iNaturalist (37.5% of reserves record zero threatened vertebrates on iNaturalist). Flagship national parks exceed wiki-invisible strict reserves by **5.31-fold** globally (2.11–13.06-fold across all six continents).
2. **Global spatial heatmap decoupling (`tableB2`, `tableB2b`, `Fig. 2`)**: A six-indicator composite public attention index tracks iNaturalist observation density ($\rho = +0.377$, $p = 3.2 \times 10^{-53}$) and museum specimen density ($\rho = +0.275$) while remaining nearly orthogonal to IUCN threatened richness ($\rho = +0.059$). Threatened richness peaks in the Tropics (median 75.8th vs. northern temperate 28.1st percentile), whereas iNaturalist density inverts toward North America (68.4th) and Europe (61.4th).
3. **Failure of standard SDM spatial-bias controls (`tableB3`, `tableB3b`, `Fig. 3`)**: Beyond standard physical/accessibility covariates and country fixed effects ($N = 1,530$), unmodeled attention, branding, and visitor amenities add **+11.07 pp** to iNaturalist completeness (**8.98 times** IUCN richness; spatial-block clustered Wald $F = 38.49$, $p = 1.1 \times 10^{-36}$) and remain significant on all six continents and across four sensitivity tests.
4. **Taxonomic blind spots & attention-linked boundary halos (`tableB4`, `tableB4b`, `tableB6`, `Fig. 4`)**: Across the reconciled 360-park subpanel, GBIF avian completeness (73.5%) outstrips mammals (12.7%, 5.77-fold gap) and amphibians (22.8%). Core density jumps 1.97-fold (GBIF) and 1.53-fold (iNaturalist) above paired 0–5 km gateway rings, tracking Wikipedia attention positively while correlating negatively with human-footprint edge gradients.
5. **AASBC & Safe Operating Space (`tableB5`–`tableB5d`, `Fig. 5`)**: Out-of-fold Attention-Aware Spatial Bias Correction raises effort $R^2$ by 29%–50% (spatial blocks) and 36%–84% (leave-one-continent-out) while cutting residual attention leakage by **88%–98%** to $|\rho| < 0.05$ on 5 of 6 metrics. Median GBIF completeness crosses 75% only above **10 records km⁻²**, leaving 52.7% of sampled reserves and 42.7% of top-20% conservation hotspots in the data-sparse regime.

## Quick Offline Verification

```bash
python verify_replication_package.py
```

The verifier validates every SHA-256 digest in `SHA256SUMS.json`, checks all 13 audited tables (406 rows) and key headline results, verifies all five 159.20 mm pure-vector figure PDFs (zero embedded rasters), and prints `ALL_REPLICATION_CHECKS_PASS`.

## External Open Datasets (Required Only for Raw Raster & Basemap Re-Extraction)

Set `EXTERNAL_DATA_CACHE` to a local cache directory containing the public open-license geospatial baselines (IUCN/BirdLife 10 km vertebrate grids, Mu et al. 2024 Human Footprint `hfp2024.tif`, Nelson et al. 2019 travel time, Kummu et al. 2025 subnational ADM2 GDP, WorldClim v2.1 elevation, and Natural Earth 1:50m boundaries). All downstream econometric, cross-validation, and table verification steps run fully offline from `data/` and `tables/`.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Chenchen Wang.
