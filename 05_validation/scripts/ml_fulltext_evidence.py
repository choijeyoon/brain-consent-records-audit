"""Full-text evidence for the machine-learning check, extracted by script.

Replaces the AI-written summaries used on 5 Nov 2026. For each of the 60 sampled papers the script
fetches the open-access full text from Europe PMC, splits it into sentences with their section titles,
and keeps two kinds of sentence:
  A  sentences that name the OpenNeuro accession or OpenNeuro (did the paper analyse the dataset?)
  B  sentences from methods and results sections that name an analysis method from a fixed list
     (did the paper use machine learning?). The list includes unsupervised methods on purpose, so
     the reader can apply the narrow and the wide definition from the same evidence.
Nothing is judged here. The output sheet has empty judgment columns and no screen flags.

Run from 04_analysis:
    python3 ../05_validation/scripts/ml_fulltext_evidence.py
Inputs : ../05_validation/generated/ml_check_sheet_2026-11-05.xlsx (the blank sheet), reuse_mentions_coded.csv
Outputs: ../05_validation/generated/ml_check_sheet_v2_fulltext_2026-11-06.xlsx
         ../05_validation/generated/ml_fulltext_evidence_log_2026-11-06.csv (source, sentence counts, SHA-256 of each text)
         ../05_validation/ml_fulltext_cache/ (raw responses; kept locally, not for redistribution)
"""
import hashlib
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request

import pandas as pd

BLANK = "../05_validation/generated/ml_check_sheet_2026-11-05.xlsx"
OUT = "../05_validation/generated/ml_check_sheet_v2_fulltext_2026-11-06.xlsx"
LOG = "../05_validation/generated/ml_fulltext_evidence_log_2026-11-06.csv"
CACHE = "../05_validation/ml_fulltext_cache"
API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
MAX_A, MAX_B = 6, 15

METHOD = re.compile(
    r"machine[- ]learning|deep[- ]learning|neural network|\bclassif\w*|\bdecod(e|er|ing)\b|predictive model|prediction model"
    r"|support vector|\bSVM\b|random forest|gradient boost\w*|\bXGBoost\b|cross[- ]validat\w*|held[- ]out|test set|training set"
    r"|\btrain(ed|ing)? (a|the|on|with)\b|\bLASSO\b|ridge regression|elastic net|logistic regression|\bMVPA\b|multivariate pattern"
    r"|searchlight|representational similarity|autoencoder|transformer|convolutional|\bCNN\b|\bLSTM\b|foundation model"
    r"|self-supervised|unsupervised|supervised|\bcluster(ing|ed)?\b|k-means|independent (component|vector) analysis|\bICA\b"
    r"|\btIVA\b|dimensionality reduction", re.I)
METHOD_SECTIONS = re.compile(r"method|material|analys|procedure|approach|participant|experiment|model|statistic|pipeline"
                             r"|preprocess|data|dataset|result|classif|decod|feature|training|evaluation|implementation", re.I)
SKIP_SECTIONS = re.compile(r"introduction|background|discussion|conclusion|limitation|acknowledg|reference|funding"
                           r"|author contribution|conflict|competing|supplementary|abbreviation", re.I)


def fetch(url, path):
    if os.path.exists(path):
        return open(path, "rb").read()
    time.sleep(0.4)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            b = r.read()
    except Exception:
        b = b""
    open(path, "wb").write(b)
    return b


def lookup(title, accession):
    """Find PMCID and PMID by title when the reuse table does not give them."""
    q = f'TITLE:"{title[:180]}"'
    url = f"{API}/search?" + urllib.parse.urlencode(dict(query=q, format="json", resultType="lite", pageSize=3))
    b = fetch(url, os.path.join(CACHE, "search_" + hashlib.sha1(q.encode()).hexdigest()[:12] + ".json"))
    try:
        for r in json.loads(b)["resultList"]["result"]:
            return r.get("pmcid"), r.get("pmid")
    except Exception:
        pass
    return None, None


def clean(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()


def sentences(xml):
    """(section title, sentence) pairs from the JATS body and back matter (data availability statements
    often sit in the back). References, figures and tables are dropped; link targets are kept, because
    accession numbers often appear only in a URL."""
    body = re.search(r"<body[^>]*>(.*)</body>", xml, re.S)
    back = re.search(r"<back[^>]*>(.*)</back>", xml, re.S)
    doc = (body.group(1) if body else "") + (re.sub(r"<ref-list.*?</ref-list>", "", back.group(1), flags=re.S) if back else "")
    doc = re.sub(r"<(fig|table-wrap)[\s>].*?</\1>", " ", doc, flags=re.S)
    doc = re.sub(r"<xref[^>]*>.*?</xref>", "", doc, flags=re.S)
    doc = re.sub(r'<ext-link[^>]*xlink:href="([^"]+)"[^>]*>(.*?)</ext-link>', lambda m: f" {m.group(2)} ({m.group(1)}) ",
                 doc, flags=re.S)
    out, title = [], ""
    for tok in re.finditer(r"<title>(.*?)</title>|<p[\s>](.*?)</p>", doc, re.S):
        if tok.group(1) is not None:
            title = clean(tok.group(1))
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", clean(tok.group(2))):
            if len(s) > 25:
                out.append((title, s))
    return out


def evidence(pairs, accession):
    acc = re.compile(rf"\b{accession}\b|openneuro", re.I)
    a = [f"[{t}] {s}" for t, s in pairs if acc.search(s)][:MAX_A]
    m = [(t, s) for t, s in pairs if METHOD.search(s) and not SKIP_SECTIONS.search(t)]
    m = sorted(m, key=lambda x: 0 if METHOD_SECTIONS.search(x[0]) else 1)[:MAX_B]
    terms = pd.Series([w.lower() for _, s in pairs if not SKIP_SECTIONS.search(_) for w in
                       [g.group(0) for g in METHOD.finditer(s)]]).value_counts()
    return a, [f"[{t}] {s}" for t, s in m], "; ".join(f"{k} {v}" for k, v in terms.head(12).items())


def main():
    os.makedirs(CACHE, exist_ok=True)
    s = pd.read_excel(BLANK, sheet_name="Judgment")
    r = pd.read_csv("reuse_mentions_coded.csv")[["accession", "title", "pmcid", "pmid"]].drop_duplicates()
    s = s.merge(r, left_on=["Dataset", "Title"], right_on=["accession", "title"], how="left")
    rows, log = [], []
    for _, p in s.iterrows():
        pmcid, pmid = p.pmcid if isinstance(p.pmcid, str) else None, p.pmid
        if not pmcid:
            pmcid, pmid2 = lookup(p["Title"], p["Dataset"])
            pmid = pmid if pd.notna(pmid) else pmid2
        xml = fetch(f"{API}/{pmcid}/fullTextXML", os.path.join(CACHE, f"{pmcid}.xml")).decode("utf-8", "ignore") if pmcid else ""
        pairs = sentences(xml) if "<body" in xml else []
        has_full = bool(pairs)
        if has_full:
            source = f"Europe PMC full text ({pmcid})"
        else:
            source = "No open full text: abstract only. Open the link and read the methods."
            pairs = [("Abstract", x) for x in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", str(p["Abstract"])) if len(x) > 25]
        a, b, terms = evidence(pairs, p["Dataset"])
        rows.append({"No": p.No, "Year": p["Year"], "Dataset": p["Dataset"], "Title": p["Title"], "Source of the full text": source,
                     "Link to full text": p["Link to full text"], "A Evidence sentence": "\n\n".join(a) or "(no applicable sentence)",
                     "B Evidence sentence": "\n\n".join(b) or "(no applicable sentence)", "B Term counts": terms,
                     "A Dataset analysed": None, "B Narrow definition": None, "B Wide definition": None, "Note": None})
        log.append(dict(No=p.No, accession=p["Dataset"], pmcid=pmcid, pmid=pmid, source="fulltext" if has_full else "abstract",
                        n_sentences=len(pairs), n_A=len(a), n_B=len(b),
                        sha256=hashlib.sha256(xml.encode()).hexdigest() if xml else "",
                        retrieved=time.strftime("%Y-%m-%d")))
    out = pd.DataFrame(rows)
    guide = [
        "These are 60 papers that mention an OpenNeuro dataset number. The evidence sentences were extracted by a script from the Europe PMC full text using keywords.",
        "Judge from the evidence sentences. If they are insufficient or marked 'no full text', open the full-text link and check. If it cannot be decided, enter ?.",
        "",
        "A. Did this paper actually analyze data from the OpenNeuro dataset it mentions?",
        "   Applies: the data were downloaded and analysed, or included among the data analysed.",
        "   Does not apply: only cited it as related research, only stated that they uploaded their own data to OpenNeuro, only named it as an example of a tool or method.",
        "",
        "B narrow definition. Did it use supervised learning or a trained predictive model",
        "   Applies: classifiers, decoding, predictive models (evaluated with cross-validation or a validation sample), neural networks and deep learning, SVM, random forests, self-supervised learning, foundation models.",
        "   Does not apply: general linear models, in-sample regression (including stepwise regression), correlation, statistical tests, behavioural models such as reinforcement learning, and machine learning mentioned only as background.",
        "   Does not apply: cases using only unsupervised methods (clustering, ICA, tIVA, dimensionality reduction). These are counted only under the wide definition.",
        "",
        "B wide definition. Does it meet the narrow definition, or did it use unsupervised learning (clustering, ICA, tIVA, etc.)?",
        "",
        "Please write the date of judgment and the time taken in the note column.",
    ]
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        pd.DataFrame({"Judgment method": guide}).to_excel(w, sheet_name="Judgment method", index=False)
        out.to_excel(w, sheet_name="Judgment", index=False)
        ws = w.sheets["Judgment"]
        from openpyxl.styles import Alignment
        widths = dict(A=5, B=6, C=10, D=40, E=22, F=22, G=60, H=90, I=28, J=10, K=10, L=10, M=24)
        for col, wd in widths.items():
            ws.column_dimensions[col].width = wd
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        w.sheets["Judgment method"].column_dimensions["A"].width = 120
    pd.DataFrame(log).to_csv(LOG, index=False)
    print(pd.DataFrame(log).source.value_counts().to_dict(), "papers", len(log))


if __name__ == "__main__":
    main()
