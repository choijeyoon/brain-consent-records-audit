"""Harvest dataset-level metadata from four neuroimaging repositories.

Each repository is saved as raw JSON in raw/<repo>.json with the date of
retrieval, so that the coding step can be rerun without the network.
"""
import json
import sys
import time
import urllib.request
from datetime import date

UA = {"User-Agent": "repo-consent-audit/1.0 (research; Tohoku University)"}


def get(url, data=None, headers=None, tries=5):
    h = dict(UA, **(headers or {}))
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=h)
            return json.load(urllib.request.urlopen(req, timeout=120))
        except Exception as e:
            err = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"{url}: {err}")


def openneuro():
    q = """query($after: String) { datasets(first: 50, after: $after) {
      edges { node { id created
        latestSnapshot { tag created readme
          description { Name License Authors EthicsApprovals Funding HowToAcknowledge
                        Acknowledgements ReferencesAndLinks DatasetDOI }
          summary { modalities subjects } } } }
      pageInfo { hasNextPage endCursor } } }"""
    out, after = [], None
    while True:
        body = json.dumps({"query": q, "variables": {"after": after}}).encode()
        page = get("https://openneuro.org/crn/graphql", body,
                   {"Content-Type": "application/json"})["data"]["datasets"]
        out += [e["node"] for e in page["edges"] if e and e.get("node")]
        if not page["pageInfo"]["hasNextPage"]:
            return out
        after = page["pageInfo"]["endCursor"]


def dandi():
    out, url = [], "https://api.dandiarchive.org/api/dandisets/?page_size=200&draft=true&empty=false&embargoed=false"
    ids = []
    while url:
        d = get(url)
        ids += [x["identifier"] for x in d["results"]]
        url = d["next"]
    for i in ids:
        try:
            out.append(get(f"https://api.dandiarchive.org/api/dandisets/{i}/versions/draft/"))
        except RuntimeError as e:
            print("skip", i, e, file=sys.stderr)
    return out


def ebrains():
    base = "https://search.kg.ebrains.eu/api"
    payload = json.dumps({"species": {"values": ["Homo sapiens"]}}).encode()
    hits, cursor = [], None
    while True:
        url = f"{base}/search?group=public&type=Dataset&size=50" + (f"&cursor={cursor}" if cursor else "")
        d = get(url, payload, {"Content-Type": "application/json"})
        if not d["hits"]:
            break
        hits += d["hits"]
        cursor = d["hits"][-1].get("cursor")
        if not cursor or len(hits) >= d["total"]:
            break
    out = []
    for h in hits:
        out.append(get(f"{base}/groups/public/documents/{h['id']}"))
    return out


def donders():
    url = "https://api.datacite.org/dois?client-id=delft.ru&page%5Bsize%5D=1000&page%5Bcursor%5D=1"
    rows = []
    while url:
        d = get(url)
        rows += d["data"]
        url = d.get("links", {}).get("next")
    return [r for r in rows if "/collections/di/" in (r["attributes"].get("url") or "")]


if __name__ == "__main__":
    for name in sys.argv[1:]:
        t = time.time()
        recs = globals()[name]()
        json.dump({"retrieved": date.today().isoformat(), "records": recs},
                  open(f"raw/{name}.json", "w"))
        print(name, len(recs), f"{time.time() - t:.0f}s")
