"""Second route to country: the paper a dataset cites in ReferencesAndLinks.

For the first DOI listed, Europe PMC gives the author affiliations; the last
author's affiliation (usually the principal investigator) is matched to ROR,
falling back to the first author. Output: country_papers.csv.
Used to (a) fill datasets the first route left open and (b) check agreement
between the two routes where both give a country.
"""
import concurrent.futures as cf
import csv
import json
import re
import time
import urllib.parse
import urllib.request

from jurisdiction import cache, ror_match, CACHE

DOI = re.compile(r"10\.\d{4,9}/[^\s\"'<>\])]+", re.I)


def first_doi(rec):
    d = ((rec.get("latestSnapshot") or {}).get("description") or {})
    for ref in d.get("ReferencesAndLinks") or []:
        m = DOI.search(str(ref))
        if m and not m.group(0).lower().startswith("10.18112/openneuro"):
            return m.group(0).rstrip(".,;")
    return None


def epmc(doi):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        dict(query=f'DOI:"{doi}"', format="json", resultType="core", pageSize=1))
    for i in range(4):
        try:
            res = json.load(urllib.request.urlopen(url, timeout=60))["resultList"]["result"]
            return res[0] if res else None
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def affiliations(paper):
    authors = (paper.get("authorList") or {}).get("author") or []
    affs = []
    for a in authors:
        det = (a.get("authorAffiliationDetailsList") or {}).get("authorAffiliation") or []
        affs.append([x.get("affiliation", "") for x in det if x.get("affiliation")])
    return affs


def resolve(item):
    acc, doi = item
    p = epmc(doi)
    if not p:
        return acc, doi, "", "", ""
    affs = affiliations(p)
    order = ([("last", affs[-1])] if affs else []) + ([("first", affs[0])] if affs else [])
    for role, lst in order:
        for a in lst[:2]:
            m = ror_match(a)
            if m:
                return acc, doi, m[0], role, m[1]
    return acc, doi, "", "", ""


if __name__ == "__main__":
    recs = json.load(open("raw/openneuro.json"))["records"]
    items = [(r["id"], first_doi(r)) for r in recs]
    items = [x for x in items if x[1]]
    rows = []
    with cf.ThreadPoolExecutor(5) as ex:
        for acc, doi, c, role, org in ex.map(resolve, items):
            rows.append(dict(id=acc, doi=doi, country=c, author=role, matched_org=org))
    json.dump(cache, open(CACHE, "w"))
    with open("country_papers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(items), "with DOI;", sum(1 for r in rows if r["country"]), "resolved")
