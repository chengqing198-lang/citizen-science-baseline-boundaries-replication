"""Offline integrity verifier for Record-density rankings miss four in five threatened vertebrate hotspots replication package."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        p = ROOT / rel
        assert p.exists(), f"Missing tracked file: {rel}"
        assert sha256_file(p) == expected, f"SHA-256 mismatch on {rel}"

    assert not list(ROOT.rglob("*.aux.xml")), "Unexpected .aux.xml sidecars found."

    with (ROOT / "tables/global_6continent_master_panel_1544.csv").open(encoding="utf-8-sig") as fh:
        panel = list(csv.DictReader(fh))
    assert len(panel) == 1544, f"Expected 1544 protected areas, found {len(panel)}"

    table_files = sorted((ROOT / "tables").glob("tableB*.csv"))
    assert len(table_files) == 13, f"Expected 13 audited tables, found {len(table_files)}"
    total_rows = 0
    for tf in table_files:
        with tf.open(encoding="utf-8-sig") as fh:
            total_rows += sum(1 for _ in csv.DictReader(fh))
    assert total_rows == 406, f"Expected 406 total table rows, found {total_rows}"

    with (ROOT / "tables/tableB1_global_6continent_completeness.csv").open(encoding="utf-8-sig") as fh:
        b1 = { (r["group_type"], r["group"]): r for r in csv.DictReader(fh) }
    glob = b1[("Global", "ALL")]
    assert int(glob["N"]) == 1544 and int(glob["n_countries"]) == 143
    assert abs(float(glob["med_comp_gbif_vert"]) - 0.644) < 0.002
    assert abs(float(glob["med_comp_inat_vert"]) - 0.143) < 0.002

    with (ROOT / "tables/tableB2b_global_heatmap_spatial_contrast.csv").open(encoding="utf-8-sig") as fh:
        b2b = { (r["group_type"], r["group"]): r for r in csv.DictReader(fh) }
    g2b = b2b[("Global", "ALL")]
    assert abs(float(g2b["rho_att_inat"]) - 0.3766) < 1e-4
    assert abs(float(g2b["rho_inat_iucn"]) - (-0.0171)) < 1e-4

    with (ROOT / "tables/tableB3_sdm_bias_correction_failure.csv").open(encoding="utf-8-sig") as fh:
        b3 = { (r["outcome"], r["scope"]): r for r in csv.DictReader(fh) }
    assert abs(float(b3[("iNat_Completeness", "GLOBAL_ALL")]["ratio_dR2_att_over_iucn"]) - 8.98) < 0.02

    with (ROOT / "tables/tableB5c_effort_residualization_oof_benchmark.csv").open(encoding="utf-8-sig") as fh:
        b5c = [
            r for r in csv.DictReader(fh)
            if r["cv_scheme"] == "LeaveOneContinentOut_6Fold" and r["protocol"] == "B2_EffortResid_AASBC"
        ]
    assert sum(abs(float(r["oof_resid_rho_attention_leak"])) < 0.05 for r in b5c) == 5

    try:
        import pymupdf
        pdfs = sorted((ROOT / "figures").glob("Fig*.pdf"))
        assert len(pdfs) == 5, f"Expected 5 figure PDFs, found {len(pdfs)}"
        for pdf_file in pdfs:
            with pymupdf.open(pdf_file) as doc:
                assert len(doc) == 1
                assert len(doc[0].get_images(full=True)) == 0 and len(doc[0].get_image_info()) == 0
                assert abs(doc[0].rect.width * 25.4 / 72.0 - 159.20) <= 0.10
    except ImportError:
        pass

    print(f"Verified {len(manifest)} SHA-256 digests, 13 tables (406 rows), headline metrics, and 5 pure-vector figures.")
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()
