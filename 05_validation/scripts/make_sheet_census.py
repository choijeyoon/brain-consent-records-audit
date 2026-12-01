"""Reading sheet for the candidate sentences the first author has not yet judged.

With this sheet every candidate from extract_candidates.py receives a human judgment, so the final
labels no longer depend on the earlier AI first pass for any sentence. The sheet shows the sentence
with the one before and after it, and nothing else: no rule codes, no earlier codes.

Run from 04_analysis after extract_candidates.py:
    python3 ../05_validation/scripts/make_sheet_census.py
Output: ../05_validation/generated/audit_reading_sheet_census_2026-11-06.xlsx
"""
import sys

import pandas as pd
from openpyxl.styles import Alignment

sys.path.insert(0, ".")
from analysis import load  # noqa: E402
from extract_candidates import covered, sentences2  # noqa: E402

SEED = 20261106
OUT = "../05_validation/generated/audit_reading_sheet_census_2026-11-06.xlsx"

c = pd.read_csv("candidates_v2.csv")
judged = pd.read_excel("../05_validation/completed/audit_reading_sheet_v3_2026-11-05_rejudged.xlsx", sheet_name="Sentences")
judged = judged.rename(columns={"Dataset": "id", "Sentences": "sent"})
todo = c[~covered(c, judged)].copy()

text = load().set_index("id").text.astype(str).to_dict()
cache = {}


def context(i, sid):
    if i not in cache:
        cache[i] = sentences2(text[i])
    s = cache[i]
    return (s[sid - 1] if sid > 0 else ""), (s[sid + 1] if sid + 1 < len(s) else "")


todo[["Preceding sentence", "Following sentence"]] = [context(i, sid) for i, sid in zip(todo.id, todo.sid)]
todo = todo.sample(frac=1, random_state=SEED).reset_index(drop=True)  # order unrelated to repository or rule
sheet = pd.DataFrame({"No": range(1, len(todo) + 1), "Repository": todo.repo, "Dataset": todo.id, "Sentences": todo.sent,
                      "Q1 Consent to sharing": None, "Q2 Scope of future use": None, "Q3 Withdrawal of shared data": None, "Q4 Re-identification ban": None,
                      "Note": None, "Preceding sentence": todo["Preceding sentence"], "Following sentence": todo["Following sentence"], "sid": todo.sid})

guide = pd.read_excel("../05_validation/old/audit_reading_sheet_v3_2026-11-05.xlsx", sheet_name="Judgment method", header=None)[0]
guide = [g for g in guide.dropna().astype(str)
         if not g.startswith(("v2 (", "v3 (", "Note on entries", "Expected time", "Read the ", "If ambiguous", "Sentence judgment instructions", "Rows that are not sentences"))]
guide = ["Sentence judgment instructions (full judgment, 2026-11-06)",
         f"Read the {len(sheet)} sentences in the \"Sentences\" sheet one by one, and write 1 in the cell of whichever of the four questions below applies. "
         "These are all of the candidate sentences extracted by the script that have not yet been judged.",
         "If the sentence alone is ambiguous, judge by looking at the preceding and following sentences. If it still cannot be decided, enter ? in the corresponding cell and write the reason in the note.",
         "For rows that are not sentences (code, table fragments), write 'Cannot judge' in the note."] + guide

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
