"""Two checks on the boundary of the corpus, added after an independent review of draft 22 (30 Nov 2026).

A. Scope. The inclusion rule (code_items.brain_record) reads a recording of the nervous system from the modality
   field, so MRI or EEG of the spinal cord counts as a brain record. This part lists every dataset of the corpus
   whose title or the first 3,000 characters of its record name the spinal cord, the spine, a peripheral nerve,
   the retina or a cochlear implant, and shows which final positives fall among them. It does not decide
   anything: the first author judges in brain_scope_sheet whether each dataset records the brain.

B. EBRAINS exclusions. The validation of the corrected rules estimated about 113 wrongly excluded EBRAINS
   datasets (95% interval 21 to 354). This part runs the candidate net of extract_candidates.py over every
   EBRAINS record outside the corpus, reports the item rules on the sentences it catches, and writes those
   sentences to a sheet for the first author. It then shows the shares of Table 2 if the estimated number of
   wrongly excluded datasets were added without a positive record.

Run from 04_analysis after code_items.py and final_labels.py:
    python3 inclusion_sensitivity.py            # counts only
    python3 inclusion_sensitivity.py --sheets   # also writes the two judgment sheets (done once, 30 Nov 2026)
After the first author's judgments (30 Nov 2026), code_items.py leaves out the datasets judged not to record the
brain, so part A now lists only the datasets kept.
Output: results_inclusion_sensitivity.txt, ../05_validation/to_judge/brain_scope_sheet_2026-11-30.xlsx,
        ../05_validation/to_judge/ebrains_excluded_sheet_2026-11-30.xlsx
"""
import io
import re
import sys
import warnings
from contextlib import redirect_stdout

import pandas as pd
from openpyxl.styles import Alignment

import analysis as A
from extract_candidates import NET, RULES, sentences2

warnings.filterwarnings("ignore")
TODO = "../05_validation/to_judge/"
SHEETS = "--sheets" in sys.argv
NOT_BRAIN = re.compile(r"spinal|\bspine\b|dorsal horn|cervical cord|lumbosacral|\bcord\b|peripheral nerve"
                       r"|microneurograph|\bretina\w*|cochlear implant|vagus nerve|median nerve", re.I)
ITEMS = {"text_consent_sharing": "consent to sharing", "text_future_scope": "scope of future use",
         "text_withdrawal": "withdrawal", "text_reid_ban": "re-identification ban in the record"}


def link(r):
    return {"OpenNeuro": f"https://openneuro.org/datasets/{r.id}",
            "DANDI": f"https://dandiarchive.org/dandiset/{str(r.id).split(':')[-1]}",
            "EBRAINS": f"https://search.kg.ebrains.eu/instances/{r.id}",
            "Donders": f"https://doi.org/{r.id}"}[r.repo]


def excerpt(text, n=700):
    """The record text around the first match, so the reader sees why the dataset is listed."""
    t = re.sub(r"\s+", " ", str(text))
    m = NOT_BRAIN.search(t[:3000])
    if not m:
        return t[:n]
    a = max(0, m.start() - n // 2)
    return ("..." if a else "") + t[a:a + n] + "..."


def write(path, guide, sheet, widths):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame({"Judgment method": guide}).to_excel(w, sheet_name="Judgment method", index=False)
        sheet.to_excel(w, sheet_name="Judgment", index=False)
        ws = w.sheets["Judgment"]
        for col, wd in widths.items():
            ws.column_dimensions[col].width = wd
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        w.sheets["Judgment method"].column_dimensions["A"].width = 120


def part_a(df):
    print("== A. datasets of the corpus that may not record the brain")
    hay = df.name.fillna("") + " " + df.text.fillna("").str[:3000]
    c = df[hay.str.contains(NOT_BRAIN)].copy()
    c["terms"] = [";".join(sorted({m.group(0).lower() for m in NOT_BRAIN.finditer(h)})) for h in hay[c.index]]
    print(f"  listed: {len(c)} of {len(df)}", c.repo.value_counts().to_dict())
    for col, label in ITEMS.items():
        ids = list(c[c[col].astype(bool)].id)
        print(f"  final positives among them, {label}: {len(ids)} {ids}")
    ids = list(c[c.terms_reid_ban == 1].id)
    print(f"  re-identification ban in an attached agreement: {len(ids)} {ids}")
    c = c.sort_values(["repo", "id"])
    sheet = pd.DataFrame({"No": range(1, len(c) + 1), "Repository": c.repo.values, "Dataset": c.id.values,
                          "Title": c.name.values, "Modality field": c.modality.fillna("").values,
                          "Matched words": c.terms.values, "Link": [link(r) for r in c.itertuples()],
                          "Excerpt of the record": [excerpt(t) for t in c.text], "Brain recorded": None, "Note": None})
    guide = ["Judgment of whether the brain was recorded (scope check, 2026-11-30)",
             f"The {len(sheet)} datasets in the \"Judgment\" sheet are currently in the corpus, but words such as spinal cord, peripheral nerve, "
             "retina or cochlear implant appear in their title or the opening part of their record, so they may not have recorded the brain. The script selected them by words alone.",
             "\"Brain recorded\" column: 1 if the shared data include recordings of the brain (brain imaging, EEG, MEG, NIRS, intracranial or cellular recordings, brain tissue), "
             "0 if only the spinal cord, peripheral nerves or similar were recorded, ? and a note if it cannot be decided from the record. 1 if the brain and spinal cord were recorded together.",
             "Open the link to check if needed. When everything is filled in, save the file with _completed added to the end of the name."]
    path = TODO + "brain_scope_sheet_2026-11-30.xlsx"
    if SHEETS:
        write(path, guide, sheet, dict(A=5, B=10, C=16, D=40, E=14, F=16, G=30, H=80, I=10, J=24))
        print("  sheet:", path)


def part_b(df):
    print("\n== B. EBRAINS records outside the corpus")
    d = pd.read_csv("coded.csv", low_memory=False)
    for col in ["live", "brain", "individual"]:
        d[col] = d[col].astype(str) == "True"
    e = d[d.repo == "EBRAINS"]
    x = e[~(e.live & e.brain & e.individual)]
    print(f"  EBRAINS records {len(e)}, in the corpus {len(e) - len(x)}, outside {len(x)}: "
          f"not from living participants {int((~x.live).sum())}, no brain record {int((x.live & ~x.brain).sum())}, "
          f"group-level maps {int((x.live & x.brain & ~x.individual).sum())}")
    rows = []
    for r in x.itertuples():
        ss = sentences2(str(r.text))
        for i, s in enumerate(ss):
            if NET.search(s):
                rows.append(dict(id=r.id, title=r.name, sid=i, sent=s, **{k: int(f(s.lower())) for k, f in RULES.items()},
                                 before=ss[i - 1] if i else "", after=ss[i + 1] if i + 1 < len(ss) else ""))
    s = pd.DataFrame(rows)
    print(f"  candidate net: {len(s)} sentences in {s.id.nunique() if len(s) else 0} records")
    for k in RULES:
        print(f"    item rule {k}: {int(s[k].sum()) if len(s) else 0} sentences")
    sheet = pd.DataFrame({"No": range(1, len(s) + 1), "Dataset": s.id, "Title": s.title, "Sentences": s.sent,
                          "Q1 Consent to sharing": None, "Q2 Scope of future use": None, "Q3 Withdrawal of shared data": None, "Q4 Re-identification ban": None,
                          "Note": None, "Preceding sentence": s.before, "Following sentence": s.after})
    guide = ["Judgment of candidate sentences in EBRAINS records outside the corpus (2026-11-30)",
             f"The {len(sheet)} sentences in the \"Judgment\" sheet are all the sentences caught by the candidate net in EBRAINS records that the inclusion rule excluded.",
             "The judgment criteria are the same as in the full judgment. Write 1 in the cell of the question that applies, and leave it blank if it does not. If ambiguous, ? and a note.",
             "If no 1 appears here, then even if there are wrongly excluded EBRAINS datasets, those records do not state any of the four items."]
    path = TODO + "ebrains_excluded_sheet_2026-11-30.xlsx"
    if SHEETS:
        write(path, guide, sheet, dict(A=5, B=16, C=36, D=70, E=8, F=8, G=8, H=8, I=24, J=40, K=40))
        print("  sheet:", path)

    print("\n  shares if wrongly excluded EBRAINS datasets were added without a positive record")
    eb, n = df[df.repo == "EBRAINS"], len(df)
    for col, label in ITEMS.items():
        k_eb, k = int(eb[col].sum()), int(df[col].sum())
        out = [f"{label}: EBRAINS {k_eb}/{len(eb)} ({100 * k_eb / len(eb):.1f}%), all {k}/{n} ({100 * k / n:.2f}%)"]
        for add in (113, 354):
            out.append(f"+{add}: EBRAINS {100 * k_eb / (len(eb) + add):.1f}%, all {100 * k / (n + add):.2f}%")
        print("    " + "; ".join(out))


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        df = A.load()
        part_a(df)
        part_b(df)
    open("results_inclusion_sensitivity.txt", "w").write(buf.getvalue())
    print(buf.getvalue())
