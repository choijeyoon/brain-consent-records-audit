"""Recall check for the candidate net: sentences OUTSIDE the net that may still state a rare item.

The rare items were judged only on sentences caught by the broad net of extract_candidates.py (NET).
This script looks at every other sentence of every living-human record and keeps those that match a
second, independent probe written in other words (informed, approved, publicly available, remove, erase,
de-anonymise, any purpose, and so on). The first author judges each probe sentence on the same four
questions. A probe sentence judged positive would be a miss of the net.

The probe is deliberately different from NET: it does not use any NET term, so it can only find
sentences that the net could not have caught.

Run from 04_analysis after extract_candidates.py:
    python3 ../05_validation/scripts/make_sheet_outside_net.py
Output: ../05_validation/to_judge/outside_net_sheet_2026-11-06.xlsx and generated/outside_net_sentences_2026-11-06.csv
"""
import re
import sys

import pandas as pd
from openpyxl.styles import Alignment

sys.path.insert(0, ".")
from analysis import load  # noqa: E402
from extract_candidates import NET, sentences2  # noqa: E402

SEED = 20261106
OUT = "../05_validation/to_judge/outside_net_sheet_2026-11-06.xlsx"
CSV = "../05_validation/generated/outside_net_sentences_2026-11-06.csv"

WHO = r"participant|subject|volunteer|patient|individual|donor|respondent|people"
PROBE = {
    # Q1 sharing: a person-word, a sharing-word and an approval-word in one sentence
    "sharing": lambda s: bool(re.search(WHO, s) and re.search(
        r"shar|public|openly|deposit|upload|distribut|releas|made available|make (the|their) data", s) and re.search(
        r"inform|approv|authori[sz]|allow|permit|willing|accept|sign|assent|aware|told|explain|choice|chose|opt", s)),
    # Q2 future use: purpose words not in NET
    "future": lambda s: bool(re.search(
        r"any (other )?(purpose|research|scientific)|other (purposes|research|scientific)|further (research|studies|analys)"
        r"|later (research|studies|analys)|subsequent (research|studies|analys)|unrelated (research|studies)"
        r"|beyond (the|this) (original|present|current) (study|purpose)|original purpose|purposes? other than", s)),
    # Q3 withdrawal: removal or erasure of a person's data
    "withdrawal": lambda s: bool(re.search(
        r"(remov|delet|eras|destroy)\w* (of )?(their|his|her|the participant'?s?|subject'?s?) data"
        r"|right to (erasure|be forgotten|object)|data (will|would|can|may) be (removed|deleted|erased|destroyed)"
        r"|(request|ask)\w* (that )?(their|his|her) data|erasure", s)),
    # Q4 re-identification: identification words not in NET
    "reid": lambda s: bool(re.search(
        r"de-?anonymi|deanonymi|unmask|link\w* (back )?to (the |an )?(individual|person|identit)|single (out|them out)"
        r"|(must|shall|will|may) not .{0,40}(identif|trace|link)|trace back|traceable to|reverse.?engineer", s)),
}


def main():
    df = load()
    rows = []
    for _, r in df.iterrows():
        sents = sentences2(str(r.text))
        for i, s in enumerate(sents):
            if NET.search(s):
                continue  # inside the net: already judged
            low = s.lower()
            hits = [k for k, f in PROBE.items() if f(low)]
            if hits and len(s) < 1500:
                rows.append(dict(repo=r.repo, id=r.id, sid=i, sent=s, probe=";".join(hits),
                                 before=sents[i - 1] if i > 0 else "", after=sents[i + 1] if i + 1 < len(sents) else ""))
    out = pd.DataFrame(rows)
    out.to_csv(CSV, index=False)  # keeps the probe that fired, for the record; the sheet does not show it
    sh = out.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sheet = pd.DataFrame({"No": range(1, len(sh) + 1), "Repository": sh.repo, "Dataset": sh.id, "Sentences": sh.sent,
                          "Q1 Consent to sharing": None, "Q2 Scope of future use": None, "Q3 Withdrawal of shared data": None, "Q4 Re-identification ban": None,
                          "Note": None, "Preceding sentence": sh.before, "Following sentence": sh.after, "sid": sh.sid})
    guide = ["Judgment of sentences outside the net (recall check, 2026-11-06)",
             f"The {len(sheet)} sentences in the \"Sentences\" sheet were selected from among sentences not caught by the candidate net, as sentences that a different word list "
             "identified as possibly expressing sharing, future use, withdrawal or re-identification in other words.",
             "The judgment criteria are the same as in the full judgment. Write 1 in the cell of the question that applies, and leave it blank if it does not apply. "
             "If ambiguous, ? and a note.",
             "A 1 here means a sentence that the candidate net missed. Most are expected to be blank, but do not judge to fit that expectation."]
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        pd.DataFrame({"Judgment method": guide}).to_excel(w, sheet_name="Judgment method", index=False)
        sheet.to_excel(w, sheet_name="Sentences", index=False)
        ws = w.sheets["Sentences"]
        for col, wd in dict(A=5, B=10, C=16, D=70, E=8, F=8, G=8, H=8, I=24, J=45, K=45, L=5).items():
            ws.column_dimensions[col].width = wd
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        w.sheets["Judgment method"].column_dimensions["A"].width = 120
    print(len(sheet), "sentences in", sheet["Dataset"].nunique(), "datasets ->", OUT)
    print(out.probe.str.split(";").explode().value_counts().to_string())


if __name__ == "__main__":
    main()
