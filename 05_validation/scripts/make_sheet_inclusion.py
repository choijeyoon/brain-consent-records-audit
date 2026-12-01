"""Reading sheet to check the inclusion rule (datasets of living human participants).

For each repository, 20 datasets the rule included and 20 it excluded are drawn at random (seed fixed) and shown
in shuffled order, without the rule's decision. The first author judges each one; the decisions are kept in
key_do_not_open/ until the judging is done. Precision (included datasets that are correct) and the share of
excluded datasets that should have been included are then computed per repository.

Run from 04_analysis:
    python3 ../05_validation/scripts/make_sheet_inclusion.py
Outputs: ../05_validation/to_judge/inclusion_check_sheet_2026-11-06.xlsx
         ../05_validation/key_do_not_open/inclusion_check_key_2026-11-06.csv
"""
import pandas as pd
from openpyxl.styles import Alignment

SEED, N = 20261106, 20
V = "../05_validation/"
OUT = V + "to_judge/inclusion_check_sheet_2026-11-06.xlsx"
KEY = V + "key_do_not_open/inclusion_check_key_2026-11-06.csv"


def link(repo, i):
    if repo == "OpenNeuro":
        return f"https://openneuro.org/datasets/{i}"
    if repo == "DANDI":
        return f"https://dandiarchive.org/dandiset/{i.split(':')[-1]}"
    if repo == "EBRAINS":
        return f"https://search.kg.ebrains.eu/instances/{i}"
    return f"https://doi.org/{i}"


c = pd.read_csv("coded.csv", low_memory=False)
c["included"] = c.live.astype(str) == "True"
parts = []
for repo in ["OpenNeuro", "DANDI", "EBRAINS", "Donders"]:
    for inc in (True, False):
        pool = c[(c.repo == repo) & (c.included == inc)]
        parts.append(pool.sample(n=min(N, len(pool)), random_state=SEED))
s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
s["No"] = range(1, len(s) + 1)
s[["No", "repo", "id", "included"]].to_csv(KEY, index=False)

sheet = pd.DataFrame({
    "No": s.No, "Repository": s.repo, "Dataset": s.id, "Title": s["name"].fillna(""),
    "Field and technique": s.modality.fillna("").astype(str).str.slice(0, 200), "Licence": s.licence.fillna("").astype(str).str.slice(0, 120),
    "Description (beginning)": s.text.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 1200),
    "Link": [link(r, i) for r, i in zip(s.repo, s.id)],
    "Data from living human participants": None, "Note": None})
guide = [
    "There are 160 datasets. For each repository, 20 that the rule included and 20 that it excluded were chosen at random and shuffled. The rule's decisions are not in the sheet.",
    "Question: does this dataset contain data recorded at the individual level from living human participants?",
    "   Applies (1): contains imaging, physiological signals, behavioral data, etc. recorded from living people at the individual level. Patients, children and healthy adults all apply.",
    "   Does not apply (0): animal data, post-mortem brains or excised tissue, cell cultures, simulations, atlases, maps, models or aggregate statistics without individual-level data, and datasets containing only software.",
    "   If both humans and animals are present, applies (1). If it cannot be told from the description alone whether the data are individual-level or aggregate, open the link. If it still cannot be decided, write ? .",
    "Only the first 1,200 characters of the description are shown. Open the link if this is not enough.",
    "Please write the date of judgment and the time taken in the note column. Do not open the key_do_not_open folder until the judgment is finished.",
]
with pd.ExcelWriter(OUT, engine="openpyxl") as w:
    pd.DataFrame({"Judgment method": guide}).to_excel(w, sheet_name="Judgment method", index=False)
    sheet.to_excel(w, sheet_name="Judgment", index=False)
    ws = w.sheets["Judgment"]
    for col, wd in dict(A=5, B=10, C=16, D=40, E=28, F=22, G=90, H=30, I=12, J=24).items():
        ws.column_dimensions[col].width = wd
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    w.sheets["Judgment method"].column_dimensions["A"].width = 120
print(len(sheet), "datasets ->", OUT)
print(s.groupby(["repo", "included"]).size().unstack())
