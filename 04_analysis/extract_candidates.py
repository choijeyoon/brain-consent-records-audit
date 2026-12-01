"""Candidate sentences for the rare items, extracted by script, and a rule-based first pass.

Every record of a living-human dataset (coded.csv text) is split into sentences with hard-wrapped and
numbered PDF lines joined (sentences2, as used for the reading sheets). A sentence is a candidate if it
contains any word of a broad net (NET). The first pass then applies the item rules of code_items.py to
each candidate. Nothing here is a final label: the first author judges every candidate.

Outputs
  candidates_v2.csv           one row per (dataset, sentence): repo, id, sid, sent, net terms, rule codes
  candidates_v2_coverage.txt  how the earlier candidate set and the judged sentences fall in this set
"""
import re

import pandas as pd

from analysis import load
from code_items import SHARE

NET = re.compile(  # broad on purpose: the reader, not the net, decides
    r"consent|\bagree(d|s)?\b|permission|withdr[ae]w|re-?identif|identity|recontact"
    r"|(attempt|try|effort)\w* to (contact|identify)|contact (the |any )?(participants|subjects|individuals)"
    r"|declin(ed|ing) to|\bdeclined\b|opt(ed)?[- ]out|did not (agree|consent|wish)|not willing|refus"
    r"|data use agreement|disclose|redistribut"
    r"|re-?us(e|ed|ing)\b|reusers?|secondary (use|analys|research|user)|future (use|research|stud|analys)", re.I)
DRUG = re.compile(r"drug|alcohol|nicotine|opioid|caffeine|antidepress|medication", re.I)
RULES = {  # the item rules of code_items.text_items, applied per sentence
    "Q1_sharing": lambda s: bool((re.search(r"consent", s) or re.search(r"agreed to|gave (their )?permission", s))
                                 and re.search(SHARE, s)),
    "Q2_future": lambda s: bool(re.search(r"consent", s) and re.search(
        r"future|secondary|re-?use|broad|any (research|purpose)|other (research|studies)", s)),
    "Q3_withdrawal": lambda s: bool(re.search(r"withdr[ae]w", s) and re.search(r"data|consent|remov|delet|request", s)
                                    and not DRUG.search(s)),
    "Q4_reid": lambda s: bool(re.search(r"re-?identif\w*|attempt to (identify|contact)|establish the identity", s)),
}


def sentences2(text):
    t = re.sub(r"\n\s*\n|\n(?=\s*(#|[-*•]|\d+[.)]\s))", "   ", text)  # keep paragraphs, headings, list items
    t = re.sub(r"(?<=\w)-\n(?=\w)", "", t)  # de-hyphenate
    t = re.sub(r"\n\s*\d{1,4}\s+(?=\S)", " ", t)  # PDF line numbers at line start
    t = re.sub(r"\s*\n\s*", " ", t)
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|   ", t) if s.strip()]


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def extract(df):
    rows = []
    for _, r in df.iterrows():
        for i, s in enumerate(sentences2(str(r.text))):
            terms = sorted({m.group(0).lower() for m in NET.finditer(s)})
            if terms:
                low = s.lower()
                rows.append(dict(repo=r.repo, id=r.id, sid=i, sent=s, net=";".join(terms),
                                 **{k: int(f(low)) for k, f in RULES.items()}))
    return pd.DataFrame(rows)


def covered(target, pool):
    """Share of target sentences found inside some pool sentence of the same dataset (normalised text)."""
    by = pool.groupby("id").sent.apply(lambda x: [norm(v) for v in x]).to_dict()
    hit = [any(norm(t) in p or p in norm(t) for p in by.get(i, [])) for i, t in zip(target.id, target.sent)]
    return pd.Series(hit, index=target.index)


if __name__ == "__main__":
    df = load()
    c = extract(df)
    c.to_csv("candidates_v2.csv", index=False)
    lines = [f"candidates: {len(c)} sentences in {c.id.nunique()} datasets"]
    old = pd.read_csv("candidate_unique.csv")
    hit = covered(old, c)
    lines.append(f"earlier candidate set (candidate_unique.csv): {int(hit.sum())} of {len(old)} found")
    judged = pd.read_excel("../05_validation/completed/audit_reading_sheet_v3_2026-11-05_rejudged.xlsx", sheet_name="Sentences")
    judged = judged.rename(columns={"Dataset": "id", "Sentences": "sent"})
    jh = covered(judged, c)
    lines.append(f"sentences judged by the first author (v3 sheet): {int(jh.sum())} of {len(judged)} found")
    miss = judged[~jh]
    for _, m in miss.iterrows():
        lines.append(f"  not found: {m.id} | {str(m.sent)[:160]}")
    open("candidates_v2_coverage.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:3]), f"\n(not found: {len(miss)}; see candidates_v2_coverage.txt)")
