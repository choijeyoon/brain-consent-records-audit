"""Candidate consent documents inside the audited datasets (file names only).

Purpose
    Build a list of files, inside the public OpenNeuro and DANDI datasets of the audit, whose
    path suggests a consent document (consent form, information sheet, consent template), and
    fetch the small document files among them, so that a human can later judge what they say
    about sharing, future use or withdrawal. This script judges nothing. It matches file paths
    against a fixed regular expression and records what it found.

    Only OpenNeuro and DANDI expose public file listings. EBRAINS and Donders datasets are
    counted in the output as "not listed (no public file listing)"; no login is attempted.

Inputs
    analysis.load()                       audited datasets (columns repo, id)
    OpenNeuro: public S3 bucket openneuro.org, HTTPS ListObjectsV2 without credentials
               (https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=<id>/&delimiter=/).
               Directories are walked with delimiter '/', skipping every folder whose name starts
               with 'sub-' (participant folders, including derivatives/*/sub-* and sourcedata/sub-*),
               to a depth of 4 folders below the dataset root. Fallback when S3 gives nothing:
               OpenNeuro GraphQL files API (https://openneuro.org/crn/graphql), latest snapshot,
               same walking rules.
    DANDI:     https://api.dandiarchive.org/api/dandisets/<id>/versions/draft/assets/ (paths only).

Outputs
    raw/consent_files_2026-11-27/_listings/<repo>/<id>.json    listing cache (one per dataset)
    raw/consent_files_2026-11-27/<repo>/<id>/<path>           downloaded candidate documents
    raw/consent_files_2026-11-27/_text/<repo>/<id>/<path>.txt extracted plain text
    ../05_validation/generated/consent_file_candidates_2026-11-27.csv
    results_consent_files.txt

Retrieval date: 27 November 2026. Reruns use the cache and do not re-download; delete a cache
file to refresh it.

Run (from 04_analysis/):
    python3 consent_files.py            # list, flag, download, extract, write outputs
    python3 consent_files.py --list-only  # stop after listing and flagging (no downloads)
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import pandas as pd
import requests

import analysis

RETRIEVED = "27 November 2026"
BASE = os.path.join("raw", "consent_files_2026-11-27")
LIST_DIR = os.path.join(BASE, "_listings")
TEXT_DIR = os.path.join(BASE, "_text")
OUT_CSV = os.path.join("..", "05_validation", "generated", "consent_file_candidates_2026-11-27.csv")
OUT_TXT = "results_consent_files.txt"

MAX_DEPTH = 4                     # folders below the dataset root
MAX_BYTES = 10 * 1024 * 1024      # download limit per document
SLEEP = 0.05                      # pause between requests (sequential requests only)
S3 = "https://s3.amazonaws.com/openneuro.org"
GQL = "https://openneuro.org/crn/graphql"
DANDI_API = "https://api.dandiarchive.org/api"
S3NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"

# ---------------------------------------------------------------------------------------------
# Candidate patterns. Matched case-insensitively against the NFC-normalised path below the
# dataset root. A path can hit several patterns; every hit is counted.
# (?<![a-z0-9]) and (?![a-z0-9]) bound the short acronyms so that e.g. 'epis' or 'pics' do not hit.
SEP = r"[\s_\-.]*"
NAME_PATTERNS = [
    ("consent", r"consent"),
    ("informed", r"informed"),
    ("ICF", r"(?<![a-z0-9])icfs?(?![a-z0-9])"),
    ("assent", r"assent"),
    ("permission", r"permission"),
    ("information sheet", r"info(?:rmation)?" + SEP + r"sheet"),
    ("participant information", r"participants?" + SEP + r"info(?:rmation)?(?!" + SEP + r"(?:tsv|json))"),
    ("PIS", r"(?<![a-z0-9])pis(?![a-z0-9])"),
    ("patient information", r"patients?" + SEP + r"info(?:rmation)?"),
    ("toestemming", r"toestemming"),
    ("proefpersoneninformatie", r"proefpersonen" + SEP + r"informatie"),
    ("einwilligung", r"einwilligung"),
    ("aufklaerung", r"aufkl(?:ä|ae|a)rung"),
    ("consentement", r"consentement"),
    ("consentimiento", r"consentimiento"),
    ("consenso", r"consenso"),
    ("同意", r"同意"),
    ("동의", r"동의"),
]
NAME_RX = [(n, re.compile(p, re.IGNORECASE)) for n, p in NAME_PATTERNS]

DOC_EXT = (".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".odt")         # for the folder rules
FETCH_EXT = DOC_EXT + (".html", ".htm")                                    # documents we download
DATA_EXT = (".nii", ".nii.gz", ".edf", ".bdf", ".fif", ".set", ".fdt", ".vhdr", ".eeg", ".mat", ".nwb")
DOCS_DIR_RX = re.compile(r"(?:^|/)(?:docs?|documentation)/", re.IGNORECASE)
SOURCEDATA_RX = re.compile(r"(?:^|/)sourcedata/", re.IGNORECASE)
README_LIKE_RX = re.compile(r"(?:readme|read[_\-. ]?me|about|description|documentation|info|notes?)",
                            re.IGNORECASE)
SUB_RX = re.compile(r"(?:^|/)sub-[^/]*/", re.IGNORECASE)

FOLDER_PATTERNS = [
    "document in docs/",                  # any PDF/DOC/DOCX/TXT/MD/RTF/ODT inside a docs/ folder
    "README-like document in sourcedata/",  # README-like name, same extensions, inside sourcedata/
]


def nfc(s):
    return unicodedata.normalize("NFC", s)


def is_data_file(rel):
    low = rel.lower()
    if low.endswith(DATA_EXT):
        return True
    return low.endswith(".tsv") and bool(SUB_RX.search(low))


def match_patterns(rel):
    """Return the list of pattern names that the path below the dataset root hits."""
    rel = nfc(rel)
    if is_data_file(rel):
        return []
    hits = [n for n, rx in NAME_RX if rx.search(rel)]
    low = rel.lower()
    in_sub = bool(SUB_RX.search(low))
    if low.endswith(DOC_EXT) and not in_sub:
        if DOCS_DIR_RX.search(low):
            hits.append(FOLDER_PATTERNS[0])
        if SOURCEDATA_RX.search(low) and README_LIKE_RX.search(os.path.basename(low)):
            hits.append(FOLDER_PATTERNS[1])
    return hits


# ---------------------------------------------------------------------------------------------
# HTTP with retries and backoff

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "consent-file-audit/1.0 (academic research; python-requests)"


def get(url, method="GET", tries=5, **kw):
    """Sequential request with retries. Returns the response, or raises the last error."""
    last = None
    for i in range(tries):
        try:
            time.sleep(SLEEP)
            r = SESSION.request(method, url, timeout=60, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                last = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(2 ** i)
                continue
            return r
        except requests.RequestException as e:
            last = e
            time.sleep(2 ** i)
    raise last


# ---------------------------------------------------------------------------------------------
# OpenNeuro listing

def s3_list_prefix(prefix):
    """One delimiter-level listing of a prefix: (files [(key, size)], subprefixes)."""
    files, dirs, token = [], [], None
    while True:
        params = {"list-type": "2", "prefix": prefix, "delimiter": "/"}
        if token:
            params["continuation-token"] = token
        r = get(S3, params=params)
        if r.status_code != 200:
            raise RuntimeError(f"S3 HTTP {r.status_code}")
        root = ET.fromstring(r.content)
        for c in root.findall(S3NS + "Contents"):
            files.append((c.find(S3NS + "Key").text, int(c.find(S3NS + "Size").text)))
        for p in root.findall(S3NS + "CommonPrefixes"):
            dirs.append(p.find(S3NS + "Prefix").text)
        if root.findtext(S3NS + "IsTruncated") == "true":
            token = root.findtext(S3NS + "NextContinuationToken")
        else:
            return files, dirs


def skip_dir(name):
    return name.lower().startswith("sub-")


def list_openneuro_s3(ds):
    keys, skipped = [], 0
    stack = [(ds + "/", 0)]
    while stack:
        prefix, depth = stack.pop()
        files, dirs = s3_list_prefix(prefix)
        keys += [{"path": k[len(ds) + 1:], "size": s} for k, s in files]
        for d in dirs:
            name = d[len(prefix):].rstrip("/")
            if skip_dir(name):
                skipped += 1
            elif depth + 1 <= MAX_DEPTH:
                stack.append((d, depth + 1))
            else:
                skipped += 1
    return keys, skipped


def gql(query, variables):
    r = get(GQL, method="POST", json={"query": query, "variables": variables})
    if r.status_code != 200:
        raise RuntimeError(f"GraphQL HTTP {r.status_code}")
    j = r.json()
    if j.get("errors"):
        raise RuntimeError("GraphQL error: " + j["errors"][0].get("message", "")[:200])
    return j["data"]


def list_openneuro_gql(ds):
    """Fallback: latest snapshot file tree from the GraphQL API, same walking rules."""
    q0 = ("query($id: ID!){ dataset(id: $id){ latestSnapshot { tag files "
          "{ id filename size directory urls } } } }")
    d = gql(q0, {"id": ds})
    snap = (d.get("dataset") or {}).get("latestSnapshot")
    if not snap:
        raise RuntimeError("GraphQL: no snapshot")
    tag = snap["tag"]
    q1 = ("query($id: ID!, $tag: String!, $tree: String){ snapshot(datasetId: $id, tag: $tag)"
          "{ files(tree: $tree){ id filename size directory urls } } }")
    keys, skipped = [], 0
    stack = [("", snap["files"], 0)]
    while stack:
        base, entries, depth = stack.pop()
        for f in entries or []:
            name = f["filename"].split("/")[-1]
            path = base + name
            if f.get("directory"):
                if skip_dir(name) or depth + 1 > MAX_DEPTH:
                    skipped += 1
                    continue
                sub = gql(q1, {"id": ds, "tag": tag, "tree": f["id"]})["snapshot"]["files"]
                stack.append((path + "/", sub, depth + 1))
            else:
                keys.append({"path": path, "size": f.get("size") or 0,
                             "url": (f.get("urls") or [None])[0]})
    return keys, skipped, tag


def list_openneuro(ds):
    note = ""
    try:
        keys, skipped = list_openneuro_s3(ds)
        if keys:
            return {"status": "ok", "source": "s3", "keys": keys, "skipped_dirs": skipped}
        note = "S3 returned no keys"
    except Exception as e:  # noqa: BLE001
        note = f"S3 failed: {e}"
    try:
        keys, skipped, tag = list_openneuro_gql(ds)
        if keys:
            return {"status": "ok", "source": f"graphql snapshot {tag}", "keys": keys,
                    "skipped_dirs": skipped, "note": note}
        return {"status": "failed", "note": note + "; GraphQL returned no files", "keys": []}
    except Exception as e:  # noqa: BLE001
        return {"status": "failed", "note": f"{note}; GraphQL failed: {e}", "keys": []}


# ---------------------------------------------------------------------------------------------
# DANDI listing

def list_dandi(did):
    num = did.split(":")[-1]
    url = f"{DANDI_API}/dandisets/{num}/versions/draft/assets/?page_size=1000"
    keys = []
    try:
        while url:
            r = get(url)
            if r.status_code != 200:
                return {"status": "failed", "note": f"DANDI HTTP {r.status_code}", "keys": keys}
            j = r.json()
            keys += [{"path": a["path"], "size": a.get("size") or 0, "asset_id": a["asset_id"]}
                     for a in j["results"]]
            url = j.get("next")
    except Exception as e:  # noqa: BLE001
        return {"status": "failed", "note": f"DANDI failed: {e}", "keys": keys}
    return {"status": "ok", "source": "dandi draft assets", "keys": keys}


def cached_listing(repo, did, fn):
    path = os.path.join(LIST_DIR, repo, did.replace(":", "_").replace("/", "_") + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    res = fn(did)
    res["retrieved"] = RETRIEVED
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if res["status"] == "ok":  # failed listings are not cached, so a rerun tries again
        with open(path, "w") as f:
            json.dump(res, f)
    return res


# ---------------------------------------------------------------------------------------------
# Download and text extraction

def safe_rel(rel):
    """Local relative path from a remote path: no absolute parts, no '..'."""
    parts = [p for p in nfc(rel).split("/") if p not in ("", ".", "..")]
    return os.path.join(*parts)


def download(url, dest, size):
    if os.path.exists(dest) and (not size or os.path.getsize(dest) == size):
        return "cached"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    r = get(url, stream=True, allow_redirects=True)
    if r.status_code != 200:
        return f"HTTP {r.status_code}"
    n, tmp = 0, dest + ".part"
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(65536):
            n += len(chunk)
            if n > MAX_BYTES:
                f.close()
                os.remove(tmp)
                return "larger than 10 MB"
            f.write(chunk)
    os.replace(tmp, dest)
    return "ok"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def have(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


PDFTOTEXT = shutil.which("pdftotext")
GS = shutil.which("gs")
TEXTUTIL = shutil.which("textutil")  # macOS: reads doc, docx, rtf, odt, html


def extract_text(path):
    """Return (text, method) or (None, reason)."""
    low = path.lower()
    try:
        if low.endswith((".txt", ".md")):
            raw = open(path, "rb").read()
            for enc in ("utf-8", "utf-16", "latin-1"):
                try:
                    return raw.decode(enc), f"decode {enc}"
                except UnicodeDecodeError:
                    pass
        if low.endswith(".pdf"):
            if PDFTOTEXT:
                out = subprocess.run([PDFTOTEXT, "-layout", path, "-"], capture_output=True, timeout=120)
                return out.stdout.decode("utf-8", "replace"), "pdftotext"
            if have("pypdf"):
                import pypdf
                return "\n".join(p.extract_text() or "" for p in pypdf.PdfReader(path).pages), "pypdf"
            if GS:  # neither pdftotext nor a Python PDF library is installed; Ghostscript is
                out = subprocess.run([GS, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=txtwrite",
                                      "-sOutputFile=-", path], capture_output=True, timeout=180)
                return out.stdout.decode("utf-8", "replace"), "ghostscript txtwrite"
            return None, "no PDF text extractor available"
        if low.endswith((".doc", ".docx", ".rtf", ".odt", ".html", ".htm")):
            if TEXTUTIL:
                out = subprocess.run([TEXTUTIL, "-convert", "txt", "-stdout", path],
                                     capture_output=True, timeout=120)
                if out.returncode == 0:
                    return out.stdout.decode("utf-8", "replace"), "textutil"
                return None, "textutil could not read the file"
            if low.endswith(".docx") and have("docx"):
                import docx
                return "\n".join(p.text for p in docx.Document(path).paragraphs), "python-docx"
            return None, "no extractor available for this format"
    except Exception as e:  # noqa: BLE001
        return None, f"extraction error: {e}"[:200]
    return None, "not a document format"


# ---------------------------------------------------------------------------------------------

def main(list_only=False):
    df = analysis.load()[["repo", "id"]]
    n_by_repo = df.repo.value_counts().to_dict()
    listings, failures = {}, []
    todo = [(r, i) for r, i in df.itertuples(index=False) if r in ("OpenNeuro", "DANDI")]
    for k, (repo, did) in enumerate(todo, 1):
        fn = list_openneuro if repo == "OpenNeuro" else list_dandi
        res = cached_listing(repo, did, fn)
        listings[(repo, did)] = res
        if res["status"] != "ok":
            failures.append((repo, did, res.get("note", "")))
        if k % 50 == 0:
            print(f"listed {k}/{len(todo)}", flush=True)

    pattern_hits = Counter()              # (repo, pattern) -> number of keys
    rows = []
    for (repo, did), res in listings.items():
        for key in res.get("keys", []):
            hits = match_patterns(key["path"])
            for h in hits:
                pattern_hits[(repo, h)] += 1
            if hits:
                rows.append({"repo": repo, "id": did, "path": nfc(key["path"]), "size": key["size"],
                             "matched_pattern": "; ".join(hits), "_key": key})

    for row in rows:
        key, repo, did = row.pop("_key"), row["repo"], row["id"]
        low = row["path"].lower()
        row.update(downloaded="no", download_note="", sha256="", text_file="", n_chars="",
                   extract_method="", text_first_300="")
        if not low.endswith(FETCH_EXT):
            row["download_note"] = "not a document format"
            continue
        if row["size"] and row["size"] > MAX_BYTES:
            row["download_note"] = "larger than 10 MB"
            continue
        if list_only:
            row["download_note"] = "list-only run"
            continue
        if repo == "OpenNeuro":
            url = key.get("url") or S3 + "/" + urllib.parse.quote(f"{did}/{key['path']}", safe="/")
        else:
            url = f"{DANDI_API}/assets/{key['asset_id']}/download/"
        local_id = did.replace(":", "_")
        dest = os.path.join(BASE, repo, local_id, safe_rel(row["path"]))
        try:
            status = download(url, dest, row["size"])
        except Exception as e:  # noqa: BLE001
            status = f"download error: {e}"[:200]
        if status not in ("ok", "cached"):
            row["download_note"] = status
            continue
        row["downloaded"] = "yes"
        row["size"] = os.path.getsize(dest)
        row["sha256"] = sha256(dest)
        text, method = extract_text(dest)
        row["extract_method"] = method
        if text is None:
            row["download_note"] = "text not extracted: " + method
            continue
        tpath = os.path.join(TEXT_DIR, repo, local_id, safe_rel(row["path"]) + ".txt")
        os.makedirs(os.path.dirname(tpath), exist_ok=True)
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(text)
        row["text_file"] = os.path.join("04_analysis", tpath)
        stripped = re.sub(r"\s+", " ", text).strip()
        row["n_chars"] = len(stripped)
        row["text_first_300"] = stripped[:300]
        if not stripped:
            row["download_note"] = "no text layer (0 characters extracted)"

    cols = ["repo", "id", "path", "size", "matched_pattern", "downloaded", "download_note", "sha256",
            "text_file", "n_chars", "extract_method", "text_first_300"]
    out = pd.DataFrame(rows, columns=cols).sort_values(["repo", "id", "path"])
    out.insert(0, "retrieved", RETRIEVED)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    # ---- summary
    L = [f"Consent-like file names in the audited datasets. Retrieved {RETRIEVED}.",
         "Script: 04_analysis/consent_files.py. Candidate list: "
         "05_validation/generated/consent_file_candidates_2026-11-27.csv",
         "Matching is on file paths only. Nothing here is a judgement of content.", ""]
    L.append("Datasets in the audit and listing status")
    for repo in ("OpenNeuro", "DANDI", "EBRAINS", "Donders"):
        n = n_by_repo.get(repo, 0)
        if repo in ("EBRAINS", "Donders"):
            L.append(f"  {repo}: {n} datasets, not listed (no public file listing; no login attempted)")
            continue
        ok = [v for (r, _), v in listings.items() if r == repo and v["status"] == "ok"]
        nkeys = sum(len(v["keys"]) for v in ok)
        src = Counter(v.get("source", "").split(" ")[0] for v in ok)
        L.append(f"  {repo}: {n} datasets, {len(ok)} listed, {n - len(ok)} not listed, "
                 f"{nkeys} keys listed (sources: {dict(src)})")
    on_ok = [v for (r, _), v in listings.items() if r == "OpenNeuro" and v["status"] == "ok"]
    L.append(f"  OpenNeuro folders not descended (sub-* or deeper than {MAX_DEPTH}): "
             f"{sum(v.get('skipped_dirs', 0) for v in on_ok)}")
    L.append("")
    L.append("Keys hit per pattern (a key can hit several patterns)")
    names = [n for n, _ in NAME_PATTERNS] + FOLDER_PATTERNS
    for repo in ("OpenNeuro", "DANDI"):
        for n in names:
            L.append(f"  {repo:9s} {n:38s} {pattern_hits.get((repo, n), 0)}")
    L.append("")
    L.append("Candidates (keys hitting at least one pattern)")
    for repo in ("OpenNeuro", "DANDI"):
        sub = out[out.repo == repo]
        L.append(f"  {repo}: {len(sub)} candidate files in {sub.id.nunique()} datasets")
    L.append(f"  Total: {len(out)} candidate files in {out.groupby(['repo', 'id']).ngroups} datasets")
    L.append("")
    docs = out[out.path.str.lower().str.endswith(FETCH_EXT)]
    L.append("Documents (pdf, doc, docx, txt, md, rtf, odt, html)")
    L.append(f"  candidate documents: {len(docs)}")
    L.append(f"  over 10 MB, not fetched: {(docs.download_note == 'larger than 10 MB').sum()}")
    got = out[out.downloaded == "yes"]
    readable = got[pd.to_numeric(got.n_chars, errors="coerce").fillna(0) > 0]
    L.append(f"  fetched: {len(got)} in {got.groupby(['repo', 'id']).ngroups if len(got) else 0} datasets")
    L.append(f"  readable (text extracted, more than 0 characters): {len(readable)}")
    L.append(f"  fetched but no text: {len(got) - len(readable)}")
    for note, n in got[got.download_note != ""].download_note.value_counts().items():
        L.append(f"    {note}: {n}")
    L.append(f"  extraction methods: {dict(got.extract_method.value_counts())}")
    fail_dl = docs[(docs.downloaded == "no") & (docs.download_note != "larger than 10 MB")]
    if len(fail_dl):
        L.append(f"  not fetched for other reasons: {len(fail_dl)} "
                 f"({dict(fail_dl.download_note.value_counts())})")
    L.append("")
    L.append(f"Listing failures: {len(failures)}")
    for repo, did, note in failures:
        L.append(f"  {repo} {did}: {note}")
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(list_only="--list-only" in sys.argv)
