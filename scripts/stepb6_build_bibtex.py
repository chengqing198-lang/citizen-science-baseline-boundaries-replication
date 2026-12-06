"""Generate spotless BibTeX references.bib from 53/53 live Crossref HTTP 200 verified JSON."""
import json, os, re

IN_JSON = str(Path(__file__).resolve().parents[1])
OUT_BIB = str(Path(__file__).resolve().parents[1])

refs = json.load(open(IN_JSON, encoding="utf-8"))
assert len(refs) == 53 and all(r["http_status"] == 200 for r in refs), "Unverified refs detected!"

def esc(s):
    if not s: return ""
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("\u2010", "-").replace("\u2013", "--").replace("\u2014", "---")

lines = []
for r in refs:
    auth_str = " and ".join(r["authors"]) if r["authors"] else "Anonymous"
    entry = [
        f"@article{{{r['citekey']},",
        f"  author  = {{{esc(auth_str)}}},",
        f"  title   = {{{{{esc(r['title'])}}}}},",
        f"  journal = {{{esc(r['journal'])}}},",
        f"  year    = {{{r['year']}}},",
    ]
    if r.get("volume"): entry.append(f"  volume  = {{{esc(r['volume'])}}},")
    if r.get("issue"):  entry.append(f"  number  = {{{esc(r['issue'])}}},")
    if r.get("page"):   entry.append(f"  pages   = {{{esc(r['page'])}}},")
    entry.append(f"  doi     = {{{r['doi']}}},")
    entry.append("}\n")
    lines.append("\n".join(entry))

with open(OUT_BIB, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Wrote {len(refs)} Crossref-verified BibTeX entries -> {OUT_BIB}")
