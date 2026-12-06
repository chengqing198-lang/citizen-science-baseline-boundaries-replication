"""Check & patch any Wiki-linked PAs with n_wiki_langs_total >= 1 whose views were 0 because their Wikipedia language was outside the 6 global languages + home map."""
import json, time, requests, pandas as pd
from urllib.parse import quote

WD_CACHE = './external_cache/global_cs_global_6continents/api_cache/wikidata_global_meta_cache.json'
PV_CACHE = './external_cache/global_cs_global_6continents/api_cache/wikimedia_global_pv_cache.json'
ATT_CSV = str(Path(__file__).resolve().parents[1])
CAT_CSV = str(Path(__file__).resolve().parents[1])

wd = json.load(open(WD_CACHE, encoding="utf-8"))
pv = json.load(open(PV_CACHE, encoding="utf-8"))
att = pd.read_csv(ATT_CSV)
cat = pd.read_csv(CAT_CSV)
m = att.copy()
z = m[(m["all_lang_views_2023_2025"] == 0) & (m["n_wiki_langs_total"] > 0)]
print(f"Zero-view PAs that DO have Wikipedia sitelinks: {len(z)}")

s = requests.Session()
s.headers.update({"User-Agent": "Global-CitizenScience-Boundaries/1.0 (mailto:wangchengzhi22@mails.ucas.ac.cn)"})

to_fetch = []
for _, r in z.iterrows():
    qid = str(r["qid"])
    sl = (wd.get(qid) or {}).get("sitelinks", {})
    for lang, title in sl.items():
        key = f"{lang}|{title}"
        if key not in pv:
            to_fetch.append((lang, title, key))

print(f"Missing non-top6 language articles to fetch: {len(to_fetch)}")
for lang, title, key in to_fetch:
    enc = quote(title.replace(" ", "_"), safe="")
    url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{lang}.wikipedia/all-access/user/{enc}/monthly/2019010100/2025123100"
    for att_i in range(3):
        try:
            resp = s.get(url, timeout=15)
            if resp.status_code == 200:
                items = resp.json().get("items", [])
                v19 = sum(it["views"] for it in items if it["timestamp"][:4] == "2019")
                v2325 = sum(it["views"] for it in items if it["timestamp"][:4] in ("2023", "2024", "2025"))
                v1925 = sum(it["views"] for it in items)
                pv[key] = {"v19": v19, "v2325": v2325, "v1925": v1925, "status": "ok"}
                break
            elif resp.status_code == 404:
                pv[key] = {"v19": 0, "v2325": 0, "v1925": 0, "status": "404_confirmed"}
                break
            time.sleep(1.5)
        except Exception:
            time.sleep(1.5)
    time.sleep(0.1)

with open(PV_CACHE, "w", encoding="utf-8") as f:
    json.dump(pv, f, ensure_ascii=False)

# Recompute all_lang_views across ALL available sitelinks in pv_cache for those PAs!
patched = 0
for idx, r in att.iterrows():
    if r["all_lang_views_2023_2025"] == 0 and r["n_wiki_langs_total"] > 0:
        qid = str(r["qid"])
        sl = (wd.get(qid) or {}).get("sitelinks", {})
        v19, v2325, v1925 = 0, 0, 0
        for lang, title in sl.items():
            rec = pv.get(f"{lang}|{title}")
            if rec:
                v19 += int(rec.get("v19", 0))
                v2325 += int(rec.get("v2325", 0))
                v1925 += int(rec.get("v1925", 0))
        if v2325 > 0:
            att.at[idx, "all_lang_views_2019_precovid"] = v19
            att.at[idx, "all_lang_views_2023_2025"] = v2325
            att.at[idx, "all_lang_views_2019_2025"] = v1925
            if att.at[idx, "local_lang_views_2023_2025"] == 0:
                att.at[idx, "local_lang_views_2023_2025"] = v2325
            patched += 1

att.to_csv(ATT_CSV, index=False, encoding="utf-8-sig")
rem_z = int((att["all_lang_views_2023_2025"] == 0).sum())
rem_z_has_sl = int(((att["all_lang_views_2023_2025"] == 0) & (att["n_wiki_langs_total"] > 0)).sum())
print(f"Patched minor-language Wikipedia articles: +{patched} PAs! Remaining zero_2325={rem_z} (of which has_sitelinks={rem_z_has_sl}, no_wikipedia_article={rem_z-rem_z_has_sl})")
