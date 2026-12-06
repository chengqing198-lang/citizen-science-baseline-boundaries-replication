"""Verify GBIF iucnRedListCategory facet + QLever/Wikidata 6-continent global PA count (10s check)."""
import requests, time

s = requests.Session()
s.headers.update({"User-Agent": "Global-CitizenScience-Boundaries/1.0 (orcid:0009-0005-4884-3861)"})

# 1. Verify GBIF native iucnRedListCategory=CR,EN,VU vertebrate species count on Yellowstone bbox
wkt = "POLYGON((-111.0 44.2,-110.0 44.2,-110.0 45.0,-111.0 45.0,-111.0 44.2))"
for tag, params in [
    ("ALL_VERT_SPP", [("geometry", wkt), ("hasCoordinate", "true"), ("limit", "0"), ("basisOfRecord", "HUMAN_OBSERVATION"), ("taxonKey", "359"), ("taxonKey", "212"), ("taxonKey", "131"), ("facet", "speciesKey"), ("facetLimit", "1500")]),
    ("THREAT_VERT_SPP", [("geometry", wkt), ("hasCoordinate", "true"), ("limit", "0"), ("basisOfRecord", "HUMAN_OBSERVATION"), ("taxonKey", "359"), ("taxonKey", "212"), ("taxonKey", "131"), ("iucnRedListCategory", "CR"), ("iucnRedListCategory", "EN"), ("iucnRedListCategory", "VU"), ("facet", "speciesKey"), ("facetLimit", "500")]),
    ("THREAT_MUSEUM_SPP", [("geometry", wkt), ("hasCoordinate", "true"), ("limit", "0"), ("basisOfRecord", "PRESERVED_SPECIMEN"), ("taxonKey", "359"), ("taxonKey", "212"), ("taxonKey", "131"), ("iucnRedListCategory", "CR"), ("iucnRedListCategory", "EN"), ("iucnRedListCategory", "VU"), ("facet", "speciesKey"), ("facetLimit", "500")]),
]:
    t0 = time.time()
    r = s.get("https://api.gbif.org/v1/occurrence/search", params=params, timeout=20)
    d = r.json()
    n_spp = len((d.get("facets") or [{}])[0].get("counts", []))
    print(f"GBIF {tag:18s}: status={r.status_code} occ_count={d.get('count')} unique_spp={n_spp} ({time.time()-t0:.2f}s)")

# 2. Verify QLever OSM Planet global national_park / protected_area relations with Wikidata QID!
q_qlever = """PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osm: <https://www.openstreetmap.org/>
SELECT ?btype (COUNT(?x) AS ?n) WHERE {
  ?x a osm:relation ; osmkey:wikidata ?qid ; osmkey:boundary ?btype .
  VALUES ?btype { "national_park" "protected_area" }
} GROUP BY ?btype"""
t0 = time.time()
r2 = s.post("https://qlever.cs.uni-freiburg.de/api/osm-planet", data={"query": q_qlever}, headers={"Accept": "application/sparql-results+json"}, timeout=25)
print(f"\nQLEVER GLOBAL PAs WITH WIKIDATA QID ({time.time()-t0:.2f}s): {r2.status_code} {r2.text[:400]}")
