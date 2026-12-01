"""Papers that mention an OpenNeuro accession number in their full text.

Europe PMC full-text search, query: "<accession>" AND openneuro.
Mentions are not all reuse (data descriptors, lists of datasets); a random
sample is checked by hand in the validation step.
Output: reuse_mentions.csv (accession, pmid/pmcid, year, title, abstract).
"""
import concurrent.futures as cf
import csv
import json
import time
import urllib.parse
import urllib.request

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"


def search(acc):
    q = f'"{acc}" AND openneuro'
    out, cursor = [], "*"
    while True:
        url = API + urllib.parse.urlencode(dict(query=q, format="json", pageSize=1000,
                                                resultType="core", cursorMark=cursor))
        for i in range(5):
            try:
                d = json.load(urllib.request.urlopen(url, timeout=120))
                break
            except Exception:
                time.sleep(3 * (i + 1))
        else:
            return acc, None
        res = d.get("resultList", {}).get("result", [])
        out += res
        nxt = d.get("nextCursorMark")
        if not res or nxt == cursor or len(out) >= d.get("hitCount", 0):
            return acc, out
        cursor = nxt


if __name__ == "__main__":
    ids = [r["id"] for r in json.load(open("raw/openneuro.json"))["records"]]
    rows, failed = [], []
    with cf.ThreadPoolExecutor(4) as ex:
        for acc, res in ex.map(search, ids):
            if res is None:
                failed.append(acc)
                continue
            for r in res:
                rows.append(dict(accession=acc, pmid=r.get("pmid", ""), pmcid=r.get("pmcid", ""),
                                 year=r.get("pubYear", ""), title=r.get("title", ""),
                                 abstract=(r.get("abstractText") or "")[:4000],
                                 keywords=";".join((r.get("keywordList") or {}).get("keyword", []))))
    with open("reuse_mentions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(ids), "accessions;", len(rows), "mentions;", len(failed), "failed", failed[:10])
