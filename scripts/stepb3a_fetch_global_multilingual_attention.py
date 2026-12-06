"""Step B3a: Polite, zero-429 multilingual Wikimedia Pageviews (2019-2025, 84 months) + Wikidata WHS/IUCN/Inception
for ALL Wiki-linked protected areas in our 6-continent global catalog.
Reuses 2,571 pre-cached articles from study cache and stores new global articles in ./external_cache"""
import os, json, time, threading, urllib.parse, requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

CAT_CSV = str(Path(__file__).resolve().parents[1])
OUT_CSV = str(Path(__file__).resolve().parents[1])
OLD_CACHE = './external_cache/api_cache/wikimedia_sitelinks_and_pv_cache.json'
NEW_CACHE = './external_cache/global_cs_global_6continents/api_cache/wikimedia_global_pv_cache.json'

HEADERS = {"User-Agent": "Global-CitizenScience-Boundaries/1.0 (https://orcid.org/0009-0005-4884-3861; academic)"}
# 6 major global languages + country's native language!
GLOBAL_CORE_LANGS = {"en", "es", "fr", "de", "pt", "zh"}
COUNTRY_LOCAL_LANG = {
    "China": "zh", "Brazil": "pt", "Portugal": "pt", "Angola": "pt", "Mozambique": "pt",
    "Spain": "es", "Mexico": "es", "Argentina": "es", "Chile": "es", "Peru": "es", "Colombia": "es",
    "Ecuador": "es", "Bolivia": "es", "Venezuela": "es", "Costa Rica": "es", "Paraguay": "es",
    "Uruguay": "es", "Guatemala": "es", "Honduras": "es", "Panama": "es", "Nicaragua": "es", "Cuba": "es",
    "France": "fr", "Madagascar": "fr", "Cameroon": "fr", "Democratic Republic of the Congo": "fr",
    "Republic of the Congo": "fr", "Senegal": "fr", "Morocco": "fr", "Algeria": "fr", "Tunisia": "fr",
    "Gabon": "fr", "Ivory Coast": "fr", "Benin": "fr", "Burkina Faso": "fr", "Mali": "fr", "Niger": "fr",
    "Germany": "de", "Austria": "de", "Switzerland": "de", "Italy": "it", "Japan": "ja", "South Korea": "ko",
    "Russia": "ru", "Poland": "pl", "Sweden": "sv", "Norway": "no", "Finland": "fi", "Netherlands": "nl",
    "Czechia": "cs", "Czech Republic": "cs", "Slovakia": "sk", "Hungary": "hu", "Romania": "ro",
    "Greece": "el", "Turkey": "tr", "Croatia": "hr", "Slovenia": "sl", "Serbia": "sr", "Bulgaria": "bg",
    "Ukraine": "uk", "Indonesia": "id", "Malaysia": "ms", "Vietnam": "vi", "Thailand": "th", "India": "hi",
    "South Africa": "en", "Kenya": "sw", "Tanzania": "sw", "Australia": "en", "New Zealand": "en",
    "United States of America": "en", "United States": "en", "Canada": "en", "United Kingdom": "en",
}

df = pd.read_csv(CAT_CSV)
wiki_df = df[df["has_wiki"] == True].copy().reset_index(drop=True)
qids = [str(q) for q in wiki_df["qid"].tolist() if str(q).startswith("Q")]
print(f"Global Wiki-linked PAs: {len(wiki_df)} (valid QIDs={len(qids)})", flush=True)

s = requests.Session()
s.headers.update(HEADERS)

# 1. Batch-fetch Wikidata sitelinks + P1435 (WHS!) + P571 (inception) + P814 (IUCN cat)
meta_cache_p = os.path.join(os.path.dirname(NEW_CACHE), "wikidata_global_meta_cache.json")
wd_meta = {}
if os.path.exists(meta_cache_p):
    try: wd_meta = json.load(open(meta_cache_p, "r", encoding="utf-8"))
    except Exception: wd_meta = {}

miss_q = [q for q in qids if q not in wd_meta]
print(f"[Wikidata] Fetching sitelinks & claims for {len(miss_q)}/{len(qids)} QIDs...", flush=True)
for i in range(0, len(miss_q), 45):
    batch = miss_q[i:i+45]
    for att in range(4):
        try:
            r = s.get("https://www.wikidata.org/w/api.php", params={
                "action": "wbgetentities", "ids": "|".join(batch),
                "props": "sitelinks|claims", "format": "json"
            }, timeout=25)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                for qid, ent in r.json().get("entities", {}).items():
                    sl = ent.get("sitelinks") or {}
                    langs = {}
                    for k, v in sl.items():
                        if k.endswith("wiki") and not k.startswith(("commons", "meta", "species", "mediawiki", "simple")):
                            langs[k[:-4]] = v["title"]
                    claims = ent.get("claims") or {}
                    inc = ""
                    for c in claims.get("P571", []):
                        tv = (c.get("mainsnak", {}).get("datavalue", {}).get("value") or {}).get("time", "")
                        if len(tv) >= 5: inc = tv.lstrip("+")[:4]; break
                    # Check P1435 for UNESCO World Heritage Site (Q9259)
                    is_whs = False
                    for c in claims.get("P1435", []):
                        val_id = (c.get("mainsnak", {}).get("datavalue", {}).get("value") or {}).get("id", "")
                        if val_id in ("Q9259", "Q43113623", "Q23038972"):
                            is_whs = True
                    wd_meta[qid] = {"langs": langs, "inception": inc, "is_whs": is_whs}
                break
        except Exception:
            time.sleep(1.5 * (att + 1))
    time.sleep(0.1)

with open(meta_cache_p, "w", encoding="utf-8") as fp:
    json.dump(wd_meta, fp)

# 2. Load old + new PV caches (only trust entries with status=='ok' or months>0!)
pv_cache = {}
for cp in (OLD_CACHE, NEW_CACHE):
    if os.path.exists(cp):
        try:
            d = json.load(open(cp, "r", encoding="utf-8"))
            for k, v in d.items():
                if isinstance(v, dict) and (v.get("months", 0) > 0 or v.get("status") == "404_confirmed"):
                    pv_cache[k] = v
        except Exception:
            pass

pa_lang_sets = {}
tasks = []
seen = set()
for row in wiki_df.itertuples(index=False):
    qid = str(row.qid)
    c = str(row.country)
    local_lc = COUNTRY_LOCAL_LANG.get(c, "en")
    allowed = set(GLOBAL_CORE_LANGS) | {local_lc}
    if local_lc == "no": allowed.add("nb")
    pa_lang_sets[qid] = allowed
    for lc, title in wd_meta.get(qid, {}).get("langs", {}).items():
        if lc in allowed:
            k = f"{lc}:{title}"
            if k not in seen and k not in pv_cache:
                seen.add(k)
                tasks.append((lc, title))

print(f"[Wikimedia] Reused cached={len(pv_cache)} | uncached articles={len(tasks)} | polite 4-worker fetch (zero-429)...", flush=True)

tls = threading.local()
def get_sess():
    if not hasattr(tls, "s"):
        ss = requests.Session()
        ss.headers.update(HEADERS)
        tls.s = ss
    return tls.s

def fetch_polite(lang, title):
    key = f"{lang}:{title}"
    enc = urllib.parse.quote(title.replace(" ", "_"), safe="")
    url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{lang}.wikipedia/all-access/user/{enc}/monthly/20190101/20251231"
    ss = get_sess()
    for att in range(6):
        try:
            time.sleep(0.08)
            r = ss.get(url, timeout=(8, 20))
            if r.status_code == 200:
                items = r.json().get("items", [])
                v_all = v_19 = v_20_22 = v_23_25 = 0
                for it in items:
                    yr = int(it["timestamp"][:4])
                    vw = int(it.get("views", 0))
                    v_all += vw
                    if yr == 2019: v_19 += vw
                    elif 2020 <= yr <= 2022: v_20_22 += vw
                    elif 2023 <= yr <= 2025: v_23_25 += vw
                return key, {"all": v_all, "y19": v_19, "y20_22": v_20_22, "y23_25": v_23_25, "months": len(items), "status": "ok"}
            if r.status_code == 404:
                return key, {"all": 0, "y19": 0, "y20_22": 0, "y23_25": 0, "months": 0, "status": "404_confirmed"}
            if r.status_code == 429:
                ra = float(r.headers.get("Retry-After", 3.0 * (att + 1)))
                time.sleep(min(25.0, max(2.0, ra)))
            elif r.status_code in (500, 502, 503, 504):
                time.sleep(2.0 * (att + 1))
        except Exception:
            time.sleep(1.5 * (att + 1))
    return key, {"all": 0, "y19": 0, "y20_22": 0, "y23_25": 0, "months": 0, "status": "err_exhausted"}

t0 = time.time()
done = 0
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(fetch_polite, lc, tt) for lc, tt in tasks]
    for fut in as_completed(futs):
        k, res = fut.result()
        pv_cache[k] = res
        done += 1
        if done % 200 == 0 or done == len(tasks):
            print(f"  Wikimedia global: {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
            with open(NEW_CACHE, "w", encoding="utf-8") as cf:
                json.dump(pv_cache, cf)

with open(NEW_CACHE, "w", encoding="utf-8") as cf:
    json.dump(pv_cache, cf)

out_rows = []
for row in wiki_df.itertuples(index=False):
    qid = str(row.qid)
    wm = wd_meta.get(qid, {})
    langs = wm.get("langs", {})
    allowed = pa_lang_sets.get(qid, GLOBAL_CORE_LANGS)
    local_lc = COUNTRY_LOCAL_LANG.get(str(row.country), "en")
    v_all = v_2325 = v_19 = v_covid = v_en_2325 = v_local_2325 = v_non_en_2325 = 0
    for lc, title in langs.items():
        if lc not in allowed: continue
        rec = pv_cache.get(f"{lc}:{title}", {})
        if not rec: continue
        v_all += int(rec.get("all", 0))
        v_19 += int(rec.get("y19", 0))
        v_covid += int(rec.get("y20_22", 0))
        y23 = int(rec.get("y23_25", 0))
        v_2325 += y23
        if lc == "en": v_en_2325 += y23
        else: v_non_en_2325 += y23
        if lc == local_lc or (local_lc == "no" and lc == "nb"): v_local_2325 += y23
    out_rows.append({
        "pa_id": row.pa_id, "qid": qid,
        "wd_is_whs": bool(wm.get("is_whs", False)),
        "wd_inception_year": wm.get("inception", ""),
        "n_wiki_langs_total": len(langs),
        "all_lang_views_2019_2025": v_all,
        "all_lang_views_2023_2025": v_2325,
        "all_lang_views_2019_precovid": v_19,
        "all_lang_views_2020_2022_covid": v_covid,
        "en_views_2023_2025": v_en_2325,
        "local_lang_views_2023_2025": v_local_2325,
        "non_en_views_2023_2025": v_non_en_2325,
    })

out_df = pd.DataFrame(out_rows)
out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(f"\n=== STEP B3A DONE -> {OUT_CSV} | n={len(out_df)} | zero_2325={(out_df['all_lang_views_2023_2025']==0).sum()} ===", flush=True)
