"""Evidence for every coded clause of the agreements (layer 2) and site-wide terms (layer 3).

For each document in policy/ the script splits the text into sentences and keeps those that match the
pattern of each clause type. It then compares what it found with the values coded by hand
(code_items.DUA_TERMS and platform_terms.PLATFORM). A pattern can show that a clause is present; only a
reader can tell whom it binds. Disagreements that a reader has settled are listed in SETTLED with the
reason; any other disagreement is printed and makes the script exit with status 1.

Outputs: results_terms_evidence.csv (document, clause, matching sentences)
"""
import html
import re
import sys

import pandas as pd

from code_items import DUA_TERMS
from platform_terms import PLATFORM

CLAUSES = {
    "reid_ban": r"re-?identif|establish the identity|attempt to contact|recontact|identity of the Subject could be derived",
    "no_redistribution": r"redistribut|transfer these Data|third part(y|ies)|disclose, release|share the data with others",
    "ethics_required": r"Institutional Review Board|Ethics Committee|ethics review|research ethics",
    "deletion": r"\bdelet|destroy|discard",
    "purpose_limited": r"solely to conduct|used only for|only use the Data|bona fide|not be used for other",
    "withdrawal": r"withdr[ae]w",
}
ORDER = ["reid_ban", "no_redistribution", "ethics_required", "deletion", "purpose_limited", "withdrawal"]
AGREEMENTS = {
    "ru-di-hd-1.0": "policy/RU-DI-HD-1.0.html", "ru-di-hd-1.1": "policy/RU-DI-HD-1.1.html",
    "ru-hd-1.1": "policy/RU-HD-1.1.html", "ru-hd-2.0": "policy/RU-HD-2.0.html",
    "ru-hd-su-1.0": "policy/RU-HD-SU-1.0.html", "ru-hd-su-2.0": "policy/RU-HD-SU-2.0.html",
    "ru-ra-dua-1.0": "policy/RU-RA-DUA-1.0.html", "ru-ra-dua-2.1": "policy/RU-RA-DUA-2.1.html",
    "rumc-ra-dua-1.0": "policy/RUMC-RA-DUA-1.0.html",
    "ru-di-nh-1.0": "policy/RU-DI-NH-1.0.html",  # added 25 Nov 2026
    "ebrains_data_use_agreement": "policy/EBRAINS_Data_Use_Agreement_90858e7836_ef3ee29d50.txt",
}
P = "policy/platform_terms_2026-11-05/"
PLATFORM_DOCS = {
    "OpenNeuro": [P + "OpenNeuro_download-agreement.ts", P + "OpenNeuro_terms.tsx", P + "OpenNeuro_faq.md"],
    "DANDI": [P + "DANDI_terms_v1.0.1.md", P + "DANDI_policies_v1.3.0.md"],
    "EBRAINS": [P + "EBRAINS_AISBL_Access_Policy_04_2022_85c8e61216.txt",
                P + "EBRAINS_General_Terms_of_use_e457353c1a_d2122f84c2.txt"],
    "Donders": [P + "RDR_Repository_policy_2025_v6.txt"],
}
# Disagreements between pattern and hand coding that a reader settled, with the reason.
SETTLED = {
    ("rumc-ra-dua-1.0", "ethics_required"): "the ethics clause is a warranty by the provider, not a duty of the user",
    ("DANDI", "withdrawal"): "withdrawal of a dataset by its uploader; it does not oblige users who hold the data",
}


def text(path):
    t = open(path, errors="ignore").read()
    if path.endswith(".html"):
        t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S)
        t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"\\\s*\n", " ", t)  # line continuations in the OpenNeuro source
    return [s.strip() for s in re.split(r"(?<=[.;:])\s+|\n\s*\n", re.sub(r"[ \t]+", " ", t)) if len(s.strip()) > 15]


def evidence(name, paths):
    rows = []
    sents = [(p, s) for p in paths for s in text(p)]
    for clause, pat in CLAUSES.items():
        hits = [(p, re.sub(r"\s+", " ", s)) for p, s in sents if re.search(pat, s, re.I)]
        rows.append(dict(document=name, clause=clause, found=int(bool(hits)), n=len(hits),
                         sentences=" || ".join(f"[{p.split('/')[-1]}] {s[:400]}" for p, s in hits[:3])))
    return rows


def main():
    rows = []
    for key, path in AGREEMENTS.items():
        rows += evidence(key, [path])
    for repo, paths in PLATFORM_DOCS.items():
        rows += evidence(repo, paths)
    ev = pd.DataFrame(rows)
    ev.to_csv("results_terms_evidence.csv", index=False)

    open_issues = []
    for key, coded in DUA_TERMS.items():
        for clause, c in zip(ORDER, coded):
            f = int(ev[(ev.document == key) & (ev.clause == clause)].found.iloc[0])
            if f != c:
                note = SETTLED.get((key, clause))
                print(f"{key:28s} {clause:18s} coded {c} found {f}  {'settled: ' + note if note else 'OPEN'}")
                if not note:
                    open_issues.append((key, clause))
    for p in PLATFORM:
        for clause, coded in [("reid_ban", int(p["reid_ban_sitewide"])), ("withdrawal", int(p["withdrawal_to_users"]))]:
            f = int(ev[(ev.document == p["repo"]) & (ev.clause == clause)].found.iloc[0])
            if f != coded:
                note = SETTLED.get((p["repo"], clause))
                print(f"{p['repo']:28s} {clause:18s} coded {coded} found {f}  {'settled: ' + note if note else 'OPEN'}")
                if not note:
                    open_issues.append((p["repo"], clause))
    print(f"documents {ev.document.nunique()}, clauses checked {len(ev)}, open disagreements {len(open_issues)}")
    sys.exit(1 if open_issues else 0)


if __name__ == "__main__":
    main()
