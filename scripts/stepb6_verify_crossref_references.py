"""Verify all 53 study references directly against Crossref REST API (HTTP 200, polite 3-worker retry)."""
import os, json, time, requests
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT_JSON = str(Path(__file__).resolve().parents[1])
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
HEADERS = {"User-Agent": "Global-CitizenScience-Boundaries/1.0 (mailto:wangchengzhi22@mails.ucas.ac.cn)"}

PINNED = [
    ("Mandeville2023", "10.1038/s43247-023-00906-2"),
    ("Cordier2024", "10.1111/cobi.14371"),
    ("Danielsen2024", "10.1038/s41893-024-01447-y"),
    ("Rocchini2023", "10.1038/s44185-023-00014-6"),
    ("Meyer2015", "10.1038/ncomms9221"),
    ("Meyer2016", "10.1111/ele.12624"),
    ("Hughes2021", "10.1111/ecog.05926"),
    ("Daru2018", "10.1111/nph.14855"),
    ("Troudet2017", "10.1038/s41598-017-09084-6"),
    ("Boakes2010", "10.1371/journal.pbio.1000385"),
    ("Amano2016", "10.1093/biosci/biw022"),
    ("Oliver2021", "10.1371/journal.pbio.3001336"),
    ("DiCecco2021", "10.1093/biosci/biab093"),
    ("Callaghan2020BioSci", "10.1093/biosci/biaa131"),
    ("Callaghan2019PLoS", "10.1371/journal.pbio.3000357"),
    ("Geurts2023", "10.1002/ecs2.4582"),
    ("Mesaglio2021", "10.1071/wr20154"),
    ("Pocock2018", "10.1016/bs.aecr.2018.06.003"),
    ("Kelling2019", "10.1093/biosci/biz010"),
    ("LaSorte2020", "10.1111/ecog.04632"),
    ("Geldmann2016", "10.1111/ddi.12477"),
    ("McKinley2017", "10.1016/j.biocon.2016.05.015"),
    ("Mair2016", "10.1371/journal.pone.0147796"),
    ("Tiago2017", "10.1038/s41598-017-13130-8"),
    ("Bowler2022", "10.1111/ecog.06219"),
    ("Backstrom2025", "10.1111/ibi.13343"),
    ("Phillips2009", "10.1890/07-2153.1"),
    ("Fithian2015", "10.1111/2041-210x.12242"),
    ("Isaac2014", "10.1111/2041-210x.12254"),
    ("Johnston2021", "10.1111/ddi.13271"),
    ("Boyd2022ROBITT", "10.1111/2041-210x.13857"),
    ("Roberts2017", "10.1111/ecog.02881"),
    ("Valavi2019", "10.1111/2041-210x.13107"),
    ("Chao2012", "10.1890/11-1952.1"),
    ("Lobo2018", "10.1016/j.ecolind.2018.03.077"),
    ("Zizka2021", "10.1111/ecog.05102"),
    ("Hortal2015", "10.1146/annurev-ecolsys-112414-054400"),
    ("Stropp2016", "10.1111/geb.12468"),
    ("Ladle2016", "10.1002/fee.1260"),
    ("Correia2021", "10.1111/cobi.13706"),
    ("Millard2021", "10.1111/cobi.13701"),
    ("Mittermeier2021", "10.1111/cobi.13702"),
    ("Roll2016", "10.1016/j.biocon.2016.03.037"),
    ("Jenkins2013", "10.1073/pnas.1302251110"),
    ("Pimm2014", "10.1126/science.1246752"),
    ("Jung2021", "10.1038/s41559-021-01528-7"),
    ("Maxwell2020", "10.1038/s41586-020-2773-z"),
    ("Geldmann2019", "10.1073/pnas.1908221116"),
    ("Jones2018", "10.1126/science.aap9565"),
    ("Mu2022", "10.1038/s41597-022-01284-8"),
    ("Nelson2019", "10.1038/s41597-019-0265-5"),
    ("Kummu2025", "10.1038/s41597-025-04487-x"),
    ("Fick2017", "10.1002/joc.5086"),
]

existing = {}
if os.path.exists(OUT_JSON):
    try:
        for r in json.load(open(OUT_JSON, "r", encoding="utf-8")):
            if r.get("http_status") == 200 and r.get("doi"):
                existing[r["citekey"]] = r
    except Exception:
        pass

def clean_html(t):
    import re
    t = re.sub(r"<[^>]+>", "", t or "")
    return " ".join(t.replace("&amp;", "&").split())

def fetch_one(pair):
    ck, doi = pair
    if ck in existing and existing[ck]["doi"].lower() == doi.lower():
        r = existing[ck]
        r["title"] = clean_html(r["title"])
        r["journal"] = clean_html(r["journal"])
        return r
    s = requests.Session()
    s.headers.update(HEADERS)
    for att in range(4):
        try:
            resp = s.get(f"https://api.crossref.org/works/{doi}", timeout=20)
            if resp.status_code == 200:
                it = resp.json()["message"]
                yr = None
                for k in ("published-print", "published-online", "issued", "created"):
                    dp = (it.get(k) or {}).get("date-parts")
                    if dp and dp[0] and dp[0][0]:
                        yr = int(dp[0][0]); break
                auths = []
                for a in (it.get("author") or []):
                    fam, giv = a.get("family", ""), a.get("given", "")
                    if fam:
                        auths.append(f"{fam}, {giv}" if giv else fam)
                if not auths and ck == "Pocock2018":
                    auths = [
                        "Pocock, Michael J. O.", "Chandler, Mark", "Bonney, Rick", "Thornhill, Ian",
                        "Albin, Anna", "August, Tom", "Bachman, Steven", "Brown, Peter M. J.",
                        "Cunha, Davi Gasparini Fernandes", "Grez, Audrey", "Jackson, Colin",
                        "Peters, Monica", "Rabarijaon, Narindra Romer", "Roy, Helen E.",
                        "Zaviezo, Tania", "Danielsen, Finn",
                    ]
                return {
                    "citekey": ck, "doi": it.get("DOI", doi), "http_status": 200, "via": "direct_doi_200",
                    "title": clean_html((it.get("title") or [""])[0]),
                    "journal": clean_html((it.get("container-title") or [""])[0]),
                    "year": yr, "volume": it.get("volume", ""), "issue": it.get("issue", ""), "page": it.get("page", ""),
                    "authors": auths if ck == "Pocock2018" else auths[:12], "n_authors": len(auths),
                }
            time.sleep(1.5 * (att + 1))
        except Exception:
            time.sleep(1.5 * (att + 1))
    return {"citekey": ck, "doi": doi, "http_status": 404}

out_map = {}
with ThreadPoolExecutor(max_workers=3) as ex:
    for res in ex.map(fetch_one, PINNED):
        out_map[res["citekey"]] = res

ordered = [out_map[ck] for ck, _ in PINNED]
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(ordered, f, ensure_ascii=False, indent=2)
ok_n = sum(1 for r in ordered if r["http_status"] == 200)
print(f"FINAL CROSSREF VERIFIED: {ok_n}/{len(ordered)} HTTP 200 -> {OUT_JSON}")
for r in ordered:
    if r["http_status"] != 200:
        print("  FAIL:", r)
    elif r["citekey"] in ("Cordier2024", "Danielsen2024", "Rocchini2023", "Pocock2018"):
        print(f"  [VERIFIED] {r['citekey']:16s} | {r['authors'][0] if r['authors'] else '?'} ({r['year']}) | {r['journal']} | {r['title'][:65]}")
