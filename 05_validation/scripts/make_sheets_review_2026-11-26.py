"""Judgment sheets that answer the internal review of draft 6 (26 Nov 2026). Nothing here is judged by the script.

A  linked papers: does the paper an OpenNeuro record links to state what participants agreed to? A random sample of
   100 OpenNeuro datasets in the corpus (seed 20261126). For each, the first DOI in ReferencesAndLinks that is not an
   OpenNeuro DOI, or else the first such DOI in the README (which may cite a tool rather than the data paper, so the
   first author also marks whether the paper reports the dataset); Europe PMC gives the open full text, from which every sentence on consent, agreement, permission,
   sharing or withdrawal is kept. Datasets without a linked paper are counted, not judged.
B  inclusion rules after correction: the datasets the corrections changed that the first author has not judged, and
   a fresh blind sample of 5 included and 5 excluded per repository, none from the two earlier samples. The rules'
   decisions go to the answer key.
C  Donders landing pages: 30 random Donders collections in the corpus; the DataCite description that was coded is
   shown, and the first author opens the landing page and marks what it states that the description does not.
D  second-coder disagreements: the 24 sentences on which the two coders differ, with both judgments, for the first
   author to keep or change with a reason (changes become revisions with their reason).

Run from 04_analysis:
    python3 ../05_validation/scripts/make_sheets_review_2026-11-26.py
Outputs (../05_validation/):
    to_judge/review_A_linked_papers_2026-11-26.xlsx
    to_judge/review_B_inclusion3_2026-11-26.xlsx, key_do_not_open/inclusion_check3_key_2026-11-26.csv
    to_judge/review_C_donders_landing_2026-11-26.xlsx
    to_judge/review_D_second_coder_disagreements_2026-11-26.xlsx
    generated/review_A_linked_papers_log_2026-11-26.csv (DOI, PMCID, open text, sentence counts, SHA-256 of each text)
    review_fulltext_cache/ (raw Europe PMC responses; kept locally, not for redistribution)
"""
import csv
import hashlib
import json
import os
import re
import sys
import urllib.parse

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "../05_validation/scripts")
from analysis import load  # noqa: E402
from extract_candidates import sentences2  # noqa: E402
from jurisdiction_papers import DOI, first_doi  # noqa: E402
from make_sheets_inclusion_fix import write  # noqa: E402
from ml_fulltext_evidence import API, fetch, sentences  # noqa: E402

csv.field_size_limit(10 ** 9)
V = "../05_validation/"
SEED = 20261126
CACHE = V + "review_fulltext_cache"
CONSENT = re.compile(r"consent|agree(d|ment)?\b|permission|\bshar(e|ed|ing)\b|withdr[ae]w|public(ly)? (available|release)"
                     r"|data (availability|access)|future (use|research)|secondary (use|analys)", re.I)
MAX_SENT = 12


def sheet_a():
    os.makedirs(CACHE, exist_ok=True)
    df = load()
    on = df[df.repo == "OpenNeuro"].sample(n=100, random_state=SEED)
    recs = {r["id"]: r for r in json.load(open("raw/openneuro.json"))["records"]}
    rows, log = [], []
    for _, r in on.iterrows():
        doi, src = first_doi(recs[r.id]), "ReferencesAndLinks"
        if not doi:
            rd = (recs[r.id].get("latestSnapshot") or {}).get("readme") or ""
            ds = [m.group(0).rstrip(".,;)") for m in DOI.finditer(rd) if not m.group(0).lower().startswith("10.18112")]
            doi, src = (ds[0], "README") if ds else (None, "")
        pmcid, sents, sha = None, [], ""
        if doi:
            q = f'DOI:"{doi}"'
            url = f"{API}/search?" + urllib.parse.urlencode(dict(query=q, format="json", resultType="lite", pageSize=1))
            b = fetch(url, os.path.join(CACHE, "search_" + hashlib.sha1(q.encode()).hexdigest()[:12] + ".json"))
            try:
                hit = json.loads(b)["resultList"]["result"]
                pmcid = hit[0].get("pmcid") if hit and hit[0].get("isOpenAccess") == "Y" else None
            except Exception:
                pmcid = None
            if pmcid:
                xml = fetch(f"{API}/{pmcid}/fullTextXML", os.path.join(CACHE, f"{pmcid}.xml"))
                sha = hashlib.sha256(xml).hexdigest() if xml else ""
                pairs = sentences(xml.decode("utf-8", "ignore")) if xml else []
                sents = [f"[{t}] {s}" for t, s in pairs if CONSENT.search(s)]
        log.append(dict(id=r.id, doi=doi or "", source=src, pmcid=pmcid or "", open_text=bool(sha), n_sentences=len(sents),
                        sha256=sha))
        if doi:
            rows.append(dict(id=r.id, name=r["name"], doi=doi, src=src, pmcid=pmcid or "", sents=sents))
    pd.DataFrame(log).to_csv(V + "generated/review_A_linked_papers_log_2026-11-26.csv", index=False)
    lg = pd.DataFrame(log)
    s = pd.DataFrame(rows)
    sheet = pd.DataFrame({
        "No": range(1, len(s) + 1), "Dataset": s.id, "Title": s.name,
        "Linked paper": ["https://doi.org/" + d for d in s.doi], "Where the DOI was found": s.src,
        "Europe PMC full text": [f"https://europepmc.org/article/PMC/{p}" if p else "No open full text (checked via the paper link)" for p in s.pmcid],
        "Consent, sharing and withdrawal sentences (extracted by script)": ["\n\n".join(x[:MAX_SENT]) + (f"\n\n({len(x) - MAX_SENT} more sentences)" if len(x) > MAX_SENT else "")
                                    if x else "" for x in s.sents],
        "Does the paper report this dataset (1/0)": None, "Q1 Consent to sharing": None, "Q2 Scope of future use": None, "Q3 Withdrawal of shared data": None,
        "How it was read (sentences only / full text / not viewable)": None, "Note": None})
    guide = [
        "Linked paper check (2026-11-26, mock review M1)",
        f"These are the {len(s)} of the 100 datasets randomly drawn from the OpenNeuro corpus whose record has a paper DOI (the remaining {100 - len(s)} have no linked paper and were not judged). "
        f"DOIs were looked for first in the references field (ReferencesAndLinks) and, if absent, in the README ({int((s.src == 'README').sum())}). "
        f"For the {int(lg.open_text.sum())} of these that have open full text in Europe PMC, a script has extracted the sentences about consent, consent forms, permission, sharing and withdrawal.",
        "First write 1 or 0 for 'Does the paper report this dataset (1/0)'. If it is a paper on an analysis tool or method (fMRIPrep, MNE, etc.), it is 0, and the remaining columns are left blank.",
        "Question: does the linked paper say what participants consented to? The criteria are the same as the codebook used for judging all records. 1 if it applies, otherwise leave blank, ? and a note if ambiguous.",
        "Q1 consent to sharing: states that participants consented to data sharing (public release, deposit in a repository, provision to other researchers), or that data from people who did not consent were excluded. "
        "'informed consent was obtained' alone does not apply.",
        "Q2 scope of future use: states which later uses participants consented to. Q3 withdrawal: refers to withdrawal or deletion of data already shared.",
        "If it can be decided from the extracted sentences, decide on that basis; if the sentences are empty or ambiguous, open the full-text link and check. If there is no open full text, check through the paper link, "
        "and if it cannot be viewed, write 'not viewable'.",
        "Expected time: 2 to 3 hours (most can be decided by looking at the sentences alone)."]
    write(V + "to_judge/review_A_linked_papers_2026-11-26.xlsx", guide, sheet,
          dict(A=5, B=11, C=35, D=30, E=12, F=30, G=90, H=12, I=8, J=8, K=8, L=16, M=24), "Judgment")
    print("A:", len(s), "with a linked paper,", int(lg.open_text.sum()), "with open text")


def sheet_b():
    c = pd.read_csv("coded.csv")
    c["included"] = (c.live.astype(str) == "True") & (c.brain.astype(str) == "True") & (c.individual.astype(str) == "True")
    seen = set(pd.read_csv(V + "key_do_not_open/inclusion_check_key_2026-11-06.csv").id) | \
        set(pd.read_csv(V + "key_do_not_open/inclusion_check2_key_2026-11-25.csv").id)
    changed = ["ds005375", "e1a5c70f-6fb9-43bf-8529-4e969f80422e", "6048c7be-1f7d-4c40-ba47-27b03c606a8a",
               "802fcf0c-ba03-47f9-9051-6143600b980a", "306b1877-a5b3-4663-9e38-f82060020f20"]
    pool = c[~c.id.isin(seen | set(changed))]
    parts = [c[c.id.isin(changed)]]
    for repo, g in pool.groupby("repo"):
        parts.append(g[g.included].sample(n=min(5, int(g.included.sum())), random_state=SEED))
        parts.append(g[~g.included].sample(n=min(5, int((~g.included).sum())), random_state=SEED))
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s.insert(0, "No", range(1, len(s) + 1))
    s.assign(changed_by_correction=s.id.isin(changed))[["No", "repo", "id", "included", "live", "brain", "individual",
                                                         "changed_by_correction"]].to_csv(
        V + "key_do_not_open/inclusion_check3_key_2026-11-26.csv", index=False)
    link = {"OpenNeuro": "https://openneuro.org/datasets/{}", "DANDI": "https://dandiarchive.org/dandiset/{}",
            "EBRAINS": "https://search.kg.ebrains.eu/instances/{}", "Donders": "https://doi.org/{}"}
    sheet = pd.DataFrame({"No": s.No, "Repository": s.repo, "Dataset": s.id, "Title": s.name, "Field and technique": s.modality,
                          "Licence": s.licence, "Description (beginning)": s.text.astype(str).str.slice(0, 1500),
                          "Link": [link[r].format(str(i).split(":")[-1]) for r, i in zip(s.repo, s.id)],
                          "Data from living human participants": None, "Recording of the brain (nervous system)": None, "Individual-level data": None, "Note": None})
    guide = [
        "Inclusion criteria re-validation 3 (2026-11-26, mock review M6: validation of the revised rule)",
        f"The {len(sheet)} datasets in the \"Judgment\" sheet are the datasets that changed when the rules were revised but have not yet been judged, mixed with 5 datasets included and 5 excluded by the revised rules for each repository, "
        "drawn at random. Datasets that were in the two earlier validation samples were left out. The rules' decisions were separated into the answer key.",
        "The three columns are judged separately. Datasets included in the audit are those with 1 in all three columns.",
        "Living human participant data: 1 if there are data obtained from living people. Records of tissue surgically removed from living patients are also 1. "
        "Animals, post-mortem tissue, cell culture or organoids only, phantoms, simulations, and placeholders without data are 0. If it cannot be decided, ? and a note.",
        "Brain (nervous system) recording: 1 if there is at least one of brain imaging such as MRI, fMRI or PET; EEG, MEG or NIRS; or intracranial or cellular electrophysiology. 0 if there are only behavior, "
        "questionnaires, eye tracking, or peripheral signals such as EMG or heart rate, or if there was only brain stimulation without recording.",
        "Individual participant level: 1 if there are records for each individual person (raw data, individual-level processing results, individual connectivity matrices, etc.). 0 if there are only atlases combining multiple people, "
        "probability, parcellation or functional maps, or group averages.",
        "If the first cell is 0, the other two cells may be left as '-'. If the description is short, open the link and check.",
        "Estimated time: 30 to 45 minutes."]
    write(V + "to_judge/review_B_inclusion3_2026-11-26.xlsx", guide, sheet,
          dict(A=5, B=10, C=22, D=40, E=16, F=20, G=70, H=30, I=14, J=14, K=14, L=24), "Judgment")
    print("B:", len(sheet), "datasets", s.repo.value_counts().to_dict())


def sheet_c():
    df = load()
    d = df[df.repo == "Donders"].sample(n=30, random_state=SEED)
    sheet = pd.DataFrame({
        "No": range(1, len(d) + 1), "Dataset": d.id.values, "Title": d["name"].values, "Licence": d.licence.values,
        "Description used in the audit (DataCite)": d.text.astype(str).str.slice(0, 2500).values,
        "Landing page": ["https://doi.org/" + i for i in d.id],
        "Only on the landing page: ethics approval": None, "Only on the landing page: consent mentioned": None, "Only on the landing page: consent to sharing": None,
        "Only on the landing page: re-identification ban (description)": None, "Note": None})
    guide = [
        "Donders landing page comparison (2026-11-26, mock review M1)",
        "The audit read Donders records through the descriptions exported by DataCite. We check with 30 records (random) whether the landing pages contain further information not in those descriptions.",
        "Open the link; if there is content that appears only on the page and not in the description on the left, enter 1 in the corresponding cell, otherwise leave it blank. Licenses and data use agreements (DUA) themselves "
        "were counted separately as a different layer, so they are not counted here (1 only when a re-identification ban is written in the descriptive text of the page, not in the wording of the agreement).",
        "Ethics approval: the approving committee or an approval number. Consent mentioned: the word consent. Consent to sharing: a statement that participants consented to sharing.",
        "Expected time: 30 minutes to 1 hour."]
    write(V + "to_judge/review_C_donders_landing_2026-11-26.xlsx", guide, sheet,
          dict(A=5, B=22, C=40, D=30, E=80, F=32, G=12, H=12, I=12, J=14, K=24), "Judgment")
    print("C:", len(sheet), "collections")


def sheet_d():
    dis = pd.read_csv(V + "generated/second_coder_disagreements_2026-11-11.csv")
    text = pd.read_csv("coded.csv", usecols=["id", "text"]).set_index("id").text.astype(str).to_dict()
    ids = set(load().id)
    sent, before, after = [], [], []
    for i, sid in zip(dis.id, dis.sid):
        x = sentences2(text[i])
        sent.append(x[sid] if sid < len(x) else "")
        before.append(x[sid - 1] if 0 < sid <= len(x) else "")
        after.append(x[sid + 1] if sid + 1 < len(x) else "")
    names = {"Q1_sharing": "Q1 Consent to sharing", "Q2_future": "Q2 Scope of future use", "Q3_withdrawal": "Q3 Withdrawal of shared data", "Q4_reid": "Q4 Re-identification ban"}
    show = lambda v: "1" if str(v) in ("1", "1.0") else ("?" if str(v) == "?" else "Does not apply")  # noqa: E731
    sheet = pd.DataFrame({
        "No": range(1, len(dis) + 1), "Repository": dis.repo, "Dataset": dis.id, "In the present corpus": ["Yes" if i in ids else "No" for i in dis.id],
        "Item": dis["item"].map(names), "Sentences": sent, "First author's judgment": dis["first"].map(show),
        "Second coder's judgment": dis["second"].map(show), "Second coder's note": dis.note,
        "Decision (keep / new value)": None, "Reason": None, "Preceding sentence": before, "Following sentence": after})
    guide = [
        "Disagreements with the second coder (2026-11-26, mock review M6)",
        f"These are the {len(sheet)} sentences on which the judgment differs from that of the second coder (Maria). The judgments of both people are shown together.",
        "For each sentence, decide whether to keep the initial judgment or change it. If you keep it, write 'keep'; if you change it, write the new value (1, ?, 0), and give a short reason.",
        "Changed cells are entered in the judgment revision record with the reason, and the initial judgment and the second coder's judgment are kept as they are. The manuscript reports both the pre-adjustment and post-adjustment results.",
        "Sentences where 'In the present corpus' is 'No' come from datasets that dropped out when the scope was narrowed, so they do not affect the results, but they are included in the agreement calculation.",
        "If you want to go over it with Maria, you can send this sheet as it is (no answer key).",
        "Estimated time: 20-40 minutes."]
    write(V + "to_judge/review_D_second_coder_disagreements_2026-11-26.xlsx", guide, sheet,
          dict(A=5, B=10, C=22, D=8, E=14, F=70, G=12, H=12, I=30, J=14, K=30, L=45, M=45), "Judgment")
    print("D:", len(sheet), "disagreements")


if __name__ == "__main__":
    sheet_b()
    sheet_c()
    sheet_d()
    sheet_a()
