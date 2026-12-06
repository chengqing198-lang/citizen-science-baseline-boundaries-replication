"""Step B1a: Fast metadata probe on QLever OSM Planet for global 6-continent National Parks & Protected Areas."""
import requests, time

URL = "https://qlever.cs.uni-freiburg.de/api/osm-planet"
s = requests.Session()
s.headers.update({"User-Agent": "Global-CS-Boundaries/1.0"})

# Check exact predicates on a national_park relation (e.g., Kruger or Serengeti or Iguazu!)
q1 = """PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osm: <https://www.openstreetmap.org/>
SELECT ?p ?o WHERE {
  { SELECT ?x WHERE { ?x a osm:relation ; osmkey:boundary "national_park" ; osmkey:wikidata ?q } LIMIT 1 }
  ?x ?p ?o .
} LIMIT 30"""
r1 = s.post(URL, data={"query": q1}, headers={"Accept": "application/sparql-results+json"}, timeout=20)
print("=== SAMPLE PA RELATION PREDICATES ===")
for b in r1.json()["results"]["bindings"]:
    print(" ", b["p"]["value"], "=>", b["o"]["value"][:85])

# Check how fast we can get metadata + centroid WKT for ALL 1,945 Wiki-linked national_park relations!
q2 = """PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osm: <https://www.openstreetmap.org/>
PREFIX osm2rdf: <https://osm2rdf.cs.uni-freiburg.de/rdf#>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
SELECT ?x ?qid ?name ?pclass ?area ?cent WHERE {
  ?x a osm:relation ; osmkey:boundary "national_park" ; osmkey:wikidata ?qid .
  OPTIONAL { ?x osmkey:name ?name }
  OPTIONAL { ?x osmkey:protect_class ?pclass }
  OPTIONAL { ?x osm2rdf:area ?area }
  OPTIONAL { ?x geo:hasCentroid/geo:asWKT ?cent }
} LIMIT 10"""
t0 = time.time()
r2 = s.post(URL, data={"query": q2}, headers={"Accept": "application/sparql-results+json"}, timeout=20)
print(f"\n=== METADATA TEST ({time.time()-t0:.2f}s) status={r2.status_code} ===")
for b in r2.json()["results"]["bindings"][:5]:
    print(" ", {k: v["value"][:50] for k, v in b.items()})
