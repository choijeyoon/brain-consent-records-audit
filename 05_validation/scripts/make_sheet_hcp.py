"""Sheet for judging which datasets share data derived from the Human Connectome Project (HCP).

Every living-human record that names the HCP is listed with the sentences that name it (extracted by script)
and whether the record refers to the HCP data use terms (text rule). The sheet carries no proposal: the
first author judges, for each dataset, whether the shared data were computed from HCP data.

Run from 04_analysis:
    python3 ../05_validation/scripts/make_sheet_hcp.py           # writes the sheet
    python3 ../05_validation/scripts/make_sheet_hcp.py --count   # counts from the completed sheet
Output: ../05_validation/to_judge/hcp_sheet_2026-11-06.xlsx; counts from completed/hcp_sheet_2026-11-06_completed.xlsx
"""
import re
import sys

import pandas as pd
from openpyxl.styles import Alignment

sys.path.insert(0, ".")
from analysis import load  # noqa: E402
from extract_candidates import sentences2  # noqa: E402

V = "../05_validation/"
OUT = V + "to_judge/hcp_sheet_2026-11-06.xlsx"
DONE = V + "completed/hcp_sheet_2026-11-06_completed_2026-11-25.xlsx"
HCP = re.compile(r"human connectome project|\bHCP\b|connectomedb|humanconnectome", re.I)
TERMS = re.compile(r"data use terms|open access data use|humanconnectome\.org/.{0,80}(terms|data-use)|hcp (data use|terms)", re.I)
COL = "Shared data derived from HCP data (1/0/?)"


def make():
    df = load()
    rows = []
    for _, r in df.iterrows():
        text = str(r.text)
        if not HCP.search(text):
            continue
        sents = [s for s in sentences2(text) if HCP.search(s)]
        rows.append(dict(repo=r.repo, id=r.id, name=r.get("name", ""), licence=r.licence,
                         refers_to_terms=int(bool(TERMS.search(text))), sentences="\n\n".join(sents)[:32000]))
    out = pd.DataFrame(rows)
    sh = pd.DataFrame({"No": range(1, len(out) + 1), "Repository": out.repo, "Dataset": out.id, "Name": out.name,
                       "Licence": out.licence, "Mentions the HCP terms (rule)": out.refers_to_terms, COL: None, "Note": None,
                       "Sentences naming the Human Connectome Project": out.sentences})
    guide = ["Judgment of HCP-derived data (2026-11-06)",
             f"These are the {len(sh)} records that mention HCP. The sentences are only those mentioning HCP, extracted from the records by a script.",
             "1: the shared data were made by processing or computing HCP data (e.g. connectivity matrices of HCP subjects, maps made from HCP images).",
             "0: HCP is mentioned only as a tool, method, pipeline, atlas or point of comparison (e.g. HCP minimal preprocessing pipeline, HCP-MMP1 parcellation, HCP-style acquisition).",
             "?: cannot be decided from the sentence alone. Give the reason in the note. Open the dataset page if needed.",
             "'Mentions the HCP terms (rule)' counts, by rule, whether the record mentions the HCP data use terms; it is separate from the judgment."]
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        pd.DataFrame({"Judgment method": guide}).to_excel(w, sheet_name="Judgment method", index=False)
        sh.to_excel(w, sheet_name="Judgment", index=False)
        ws = w.sheets["Judgment"]
        for col, wd in dict(A=5, B=10, C=20, D=30, E=18, F=10, G=14, H=20, I=90).items():
            ws.column_dimensions[col].width = wd
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        w.sheets["Judgment method"].column_dimensions["A"].width = 120
    print(len(sh), "records ->", OUT)


def count():
    d = pd.read_excel(DONE, sheet_name="Judgment")
    y = d[d[COL].astype(str).str.strip().isin(["1", "1.0"])]
    print("derived from HCP:", len(y), y["Repository"].value_counts().to_dict())
    print("of these, record refers to the HCP terms:", int(y["Mentions the HCP terms (rule)"].sum()))
    print("licences of those that do not:", y[y["Mentions the HCP terms (rule)"] == 0]["Licence"].value_counts().to_dict())


if __name__ == "__main__":
    count() if "--count" in sys.argv else make()
