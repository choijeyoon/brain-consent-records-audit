"""Country of origin for OpenNeuro and DANDI datasets.

OpenNeuro: ROR affiliation matching on, in order of priority,
  1. the ethics approval statements (where the data were collected),
  2. README lines that name an approving committee or institution,
  3. the funding statement.
The first confident ROR match ("chosen") gives the country; the source is kept.
DANDI: ROR identifiers already attached to contributor affiliations.
Output: country.csv (repo, id, country, source, matched_org).
"""
import concurrent.futures as cf
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request

CACHE = "ror_cache.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def ror_match(s):
    s = re.sub(r"\s+", " ", s).strip()[:300]
    if len(s) < 6:
        return None
    if s in cache:
        return cache[s]
    url = "https://api.ror.org/v2/organizations?affiliation=" + urllib.parse.quote(s)
    out = None
    for i in range(4):
        try:
            d = json.load(urllib.request.urlopen(url, timeout=60))
            for it in d.get("items", []):
                if it.get("chosen"):
                    o = it["organization"]
                    out = [o["locations"][0]["geonames_details"]["country_code"], o["names"][0]["value"]]
                    break
            break
        except Exception:
            time.sleep(2 * (i + 1))
    cache[s] = out
    return out


def ror_id_country(rid):
    key = "id:" + rid
    if key in cache:
        return cache[key]
    out = None
    try:
        d = json.load(urllib.request.urlopen("https://api.ror.org/v2/organizations/" + rid.rsplit("/", 1)[-1], timeout=60))
        out = [d["locations"][0]["geonames_details"]["country_code"], d["names"][0]["value"]]
    except Exception:
        pass
    cache[key] = out
    return out


INST = r"(approv|ethic|irb|review board|committee|universit|institut|hospital|college|school of|centre|center)"


def openneuro_candidates(rec):
    s = rec.get("latestSnapshot") or {}
    d = s.get("description") or {}
    cands = []
    for e in d.get("EthicsApprovals") or []:
        cands.append(("ethics_field", str(e)))
    lines = [l for l in re.split(r"(?<=[.!?])\s+|\n+", s.get("readme") or "") if re.search(INST, l, re.I)]
    for l in lines[:4]:
        cands.append(("readme", l))
    for f in (d.get("Funding") or [])[:3]:
        cands.append(("funding", str(f)))
    return cands


def resolve(cands):
    for src, c in cands:
        m = ror_match(c)
        if m:
            return m[0], src, m[1]
    return "", "", ""


if __name__ == "__main__":
    on = json.load(open("raw/openneuro.json"))["records"]
    jobs = {r["id"]: openneuro_candidates(r) for r in on}
    rows = []
    with cf.ThreadPoolExecutor(5) as ex:
        futs = {ex.submit(resolve, c): i for i, c in jobs.items()}
        for k, f in enumerate(cf.as_completed(futs)):
            c, src, org = f.result()
            rows.append(dict(repo="OpenNeuro", id=futs[f], country=c, source=src, matched_org=org))
            if k % 200 == 0:
                json.dump(cache, open(CACHE, "w"))
    for r in json.load(open("raw/dandi.json"))["records"]:
        c = src = org = ""
        people = r.get("contributor") or []
        people = sorted(people, key=lambda p: 0 if "dcite:ContactPerson" in (p.get("roleName") or []) else 1)
        for p in people:
            for a in p.get("affiliation") or []:
                if a.get("identifier"):
                    m = ror_id_country(a["identifier"])
                    if m:
                        c, src, org = m[0], "contributor_ror", m[1]
                        break
                elif a.get("name"):
                    m = ror_match(a["name"])
                    if m:
                        c, src, org = m[0], "contributor_name", m[1]
                        break
            if c:
                break
        rows.append(dict(repo="DANDI", id=r["identifier"], country=c, source=src, matched_org=org))
    json.dump(cache, open(CACHE, "w"))
    with open("country.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["repo", "id", "country", "source", "matched_org"])
        w.writeheader()
        w.writerows(rows)
    print(len(rows), sum(1 for r in rows if r["country"]))
