# Record-density rankings miss four in five threatened vertebrate hotspots — Replication Package

Reproducible analysis code, harmonized global six-continent protected-area panel ($N = 1{,}544$ reserves across 143 countries and territories), all 13 audited empirical summary tables (`Tables S1a–S6`), verified 53-reference bibliography, and unified Times New Roman 159.20 mm pure-vector figures accompanying:

> **Chenchen Wang** (2026). *Record-density rankings miss four in five threatened vertebrate hotspots*.
> Preprint Concept DOI: [10.5281/zenodo.24891367](https://doi.org/10.5281/zenodo.24891367) · Software Concept DOI: [10.5281/zenodo.24897995](https://doi.org/10.5281/zenodo.24897995)

## What Changed in v1.1.0 (2026-12-07)

- **Reframed policy-blindspot manuscript & sequential exhibits**: Updated title and narrative progression around fixed-shortlist prioritization shortfalls (79.6% of top-20% IUCN threatened vertebrate hotspots missed under GBIF and iNaturalist record-density rankings), paired with taxonomic completeness cliffs (`Fig3`), six-continent SDM spatial-bias residual tests (`Fig4`), and sampling-density regime boundaries (`Fig5`).
- **Publication-grade figure unification**: Upgraded all five 159.20 mm pure-vector PDFs (`Fig1.pdf`–`Fig5.pdf`, zero embedded raster bitmaps) and 600 DPI PNGs to unified TrueType Times New Roman typography (`pdf.fonttype = 42`), standardized `#2B3236` `0.75 pt` axes, and sequential reading order (`figures/EXHIBIT_REMAP.json`).
- **100% frozen empirical data parity**: All 1,544 protected-area panel records, 13 audited CSV tables (406 total rows), and 53 Crossref-verified references remain byte-identical to `v1.0.0`.

## Repository Structure

- `data/` — Harmonized 1,544-site global protected-area catalog and extracted multilingual Wikipedia, GBIF, iNaturalist, museum-specimen, IUCN range, and spatial covariate tables.
- `tables/` — Master analysis panel (`global_6continent_master_panel_1544.csv`) and all 13 audited empirical tables (`tableB1`–`tableB6`).
- `figures/` — Final 159.20 mm pure-vector ISO A4 main figures (`Fig1.pdf`–`Fig5.pdf`, Times New Roman TrueType, zero embedded rasters) with 600 DPI PNG previews, exhibit order map (`EXHIBIT_REMAP.json`), and style provenance.
- `scripts/` — Full pipeline scripts covering global API ingestion, multilingual Wikimedia and GBIF extraction, six-continent modeling and AASBC validation (`stepb4_global_cs_boundaries_and_aasbc.py`), and figure rendering.
- `bibliography/` — Verified BibTeX bibliography (`references.bib`, 53 DOIs) and Crossref verification receipt.
- `verify_replication_package.py` & `SHA256SUMS.json` — Offline integrity verifier checking every tracked SHA-256 digest, 1,544-site headline metrics, and pure-vector figure hygiene.

## Offline Verification

```bash
python verify_replication_package.py
```

Expected final line: `ALL_REPLICATION_CHECKS_PASS`.

## License

MIT License (see `LICENSE`). Underlying public datasets retain their respective upstream licenses (WDPA/Protected Planet, Wikimedia REST API, GBIF, iNaturalist, IUCN/BiodiversityMapping, OpenStreetMap ODbL, WorldClim v2.1, Global Human Footprint).
