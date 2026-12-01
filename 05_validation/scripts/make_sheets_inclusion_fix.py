"""Sheets that follow the revision of the inclusion rules and the scope (25 Nov 2026).

The corpus is now individual-level recordings of the nervous system from living human participants (code_items.py:
live, brain and individual). The list of changes against the corpus of 4 Nov 2026 is written first (generated/inclusion_changes_2026-11-25.csv).

1. Datasets that the revised rules add to the corpus: every candidate sentence of extract_candidates.py from those
   datasets, and every sentence outside the net that the outside-net probe keeps, judged on the same four questions.
2. A fresh validation sample of the revised rules: per repository, 20 datasets the rules include and 20 they exclude
   (up to 10 of them living human data without a brain recording or group-level maps, the rest the other exclusions),
   drawn at random from
   those not in the first sample (seed 20261125). The rules' decisions go to the answer key.

Run from 04_analysis after code_items.py and extract_candidates.py:
    python3 ../05_validation/scripts/make_sheets_inclusion_fix.py
Outputs:
    ../05_validation/to_judge/added_datasets_sheet_2026-11-25.xlsx
    ../05_validation/to_judge/inclusion_check2_sheet_2026-11-25.xlsx
    ../05_validation/key_do_not_open/inclusion_check2_key_2026-11-25.csv
"""
import re
import sys

import pandas as pd
from openpyxl.styles import Alignment

sys.path.insert(0, ".")
sys.path.insert(0, "../05_validation/scripts")
from analysis import load  # noqa: E402
from extract_candidates import NET, sentences2  # noqa: E402
from make_sheet_outside_net import PROBE  # noqa: E402

V = "../05_validation/"
SEED = 20261125
CHANGES = V + "generated/inclusion_changes_2026-11-25.csv"
OLD = "old/2026-11-25_before_inclusion_fix/coded.csv"


def changes():
    import csv
    csv.field_size_limit(10 ** 9)
    o = pd.read_csv(OLD, usecols=["repo", "id", "live"])
    n = pd.read_csv("coded.csv", usecols=["repo", "id", "name", "licence", "live", "brain", "individual"])
    m = o.merge(n, on=["repo", "id"], suffixes=("_old", ""))
    m["included"] = m.live.astype(bool) & m.brain.astype(bool) & m.individual.astype(bool)
    rows = []
    for _, r in m.iterrows():
        if r.live_old and not r.included:
            reason = "not living human" if not r.live else "no brain recording" if not r.brain else "group-level map"
            rows.append(dict(change="removed", reason=reason,
                             repo=r.repo, id=r.id, name=r["name"], licence=r.licence))
        elif r.included and not r.live_old:
            rows.append(dict(change="added", reason="", repo=r.repo, id=r.id, name=r["name"], licence=r.licence))
    out = pd.DataFrame(rows)
    out.to_csv(CHANGES, index=False)
    print(out.groupby(["change", "reason", "repo"]).size().to_string())


def write(path, guide, sheet, widths, sheet_name):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame({"Judgment method": guide}).to_excel(w, sheet_name="Judgment method", index=False)
        sheet.to_excel(w, sheet_name=sheet_name, index=False)
        ws = w.sheets[sheet_name]
        for col, wd in widths.items():
            ws.column_dimensions[col].width = wd
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        w.sheets["Judgment method"].column_dimensions["A"].width = 120
    print(len(sheet), "rows ->", path)


def added_sheet():
    added = set(pd.read_csv(CHANGES).query("change == 'added'").id)
    df = load()
    df = df[df.id.isin(added)]
    cand = pd.read_csv("candidates_v2.csv")
    cand = cand[cand.id.isin(added)][["repo", "id", "sid", "sent"]].assign(source="net")
    rows = []
    for _, r in df.iterrows():
        sents = sentences2(str(r.text))
        for i, s in enumerate(sents):
            if not NET.search(s) and any(f(s.lower()) for f in PROBE.values()) and len(s) < 1500:
                rows.append(dict(repo=r.repo, id=r.id, sid=i, sent=s, source="outside net"))
    s = pd.concat([cand, pd.DataFrame(rows)], ignore_index=True)
    text = df.set_index("id").text.astype(str).to_dict()
    ctx = []
    for i, sid in zip(s.id, s.sid):
        x = sentences2(text[i])
        ctx.append(((x[sid - 1] if sid > 0 else ""), (x[sid + 1] if sid + 1 < len(x) else "")))
    s[["before", "after"]] = ctx
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s[["repo", "id", "sid", "source"]].assign(No=range(1, len(s) + 1)).to_csv(V + "generated/added_datasets_sentences_2026-11-25.csv", index=False)
    sheet = pd.DataFrame({"No": range(1, len(s) + 1), "Repository": s.repo, "Dataset": s.id, "Sentences": s.sent,
                          "Q1 Consent to sharing": None, "Q2 Scope of future use": None, "Q3 Withdrawal of shared data": None, "Q4 Re-identification ban": None, "Note": None,
                          "Preceding sentence": s.before, "Following sentence": s.after})
    guide = ["Judgment of sentences in newly included datasets (2026-11-25)",
             f"These are the {len(sheet)} sentences found in the {len(added)} datasets (mostly Donders) newly added when the inclusion rules were revised. Sentences caught by the candidate net and "
             "sentences selected by the outside-the-net check are mixed together.",
             "The judgment criteria are the same as in the full judgment. Write 1 in the cell of the question that applies, and leave it blank if it does not. If ambiguous, ? and a note.",
             "Q2 scope of future use applies only when it says that participants consented to that use. A statement that researchers can use the data further does not apply."]
    write(V + "to_judge/added_datasets_sheet_2026-11-25.xlsx", guide, sheet,
          dict(A=5, B=10, C=22, D=70, E=8, F=8, G=8, H=8, I=24, J=45, K=45), "Sentences")


def inclusion_sample():
    import csv
    csv.field_size_limit(10 ** 9)
    df = pd.read_csv("coded.csv")
    first = set(pd.read_csv(V + "key_do_not_open/inclusion_check_key_2026-11-06.csv").id)
    df = df[~df.id.isin(first)]
    df["included"] = df.live.astype(bool) & df.brain.astype(bool) & df.individual.astype(bool)
    parts = []
    for repo, g in df.groupby("repo"):
        inc = g[g.included]
        parts.append(inc.sample(n=min(20, len(inc)), random_state=SEED))
        nobrain = g[g.live.astype(bool) & ~(g.brain.astype(bool) & g.individual.astype(bool))]
        nb = nobrain.sample(n=min(10, len(nobrain)), random_state=SEED)
        other = g[~g.live.astype(bool)]
        parts += [nb, other.sample(n=min(20 - len(nb), len(other)), random_state=SEED)]
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s.insert(0, "No", range(1, len(s) + 1))
    s[["No", "repo", "id", "included", "live", "brain", "individual"]].to_csv(
        V + "key_do_not_open/inclusion_check2_key_2026-11-25.csv", index=False)

    def link(r):
        return {"OpenNeuro": f"https://openneuro.org/datasets/{r.id}",
                "DANDI": f"https://dandiarchive.org/dandiset/{str(r.id).split(':')[-1]}",
                "EBRAINS": f"https://search.kg.ebrains.eu/instances/{r.id}",
                "Donders": f"https://doi.org/{r.id}"}[r.repo]
    sheet = pd.DataFrame({"No": s.No, "Repository": s.repo, "Dataset": s.id, "Title": s.name, "Field and technique": s.modality,
                          "Licence": s.licence, "Description (beginning)": s.text.astype(str).str.slice(0, 1500),
                          "Link": [link(r) for r in s.itertuples()], "Data from living human participants": None,
                          "Recording of the brain (nervous system)": None, "Individual-level data": None, "Note": None})
    guide = ["Re-validation of inclusion criteria (2026-11-25, revised rules)",
             f"The {len(sheet)} datasets in the \"Judgment\" sheet are, for each repository, 20 that the revised rule included and 20 that it excluded, drawn at random and shuffled. "
             "Datasets that were in the first validation sample were removed. The rule's decisions were separated into the answer key.",
             "The three columns are judged separately. Datasets included in the audit are those with 1 in all three columns (manuscript definition: "
             "data recording the nervous system of living human participants at the individual level).",
             "Living human participant data: 1 if it contains data obtained from living humans. Animals, postmortem tissue, cell cultures and organoids, "
             "phantoms, simulations, and placeholder datasets with no data are 0. If it cannot be decided, ? and a note.",
             "Brain (nervous system) recording: 1 if there is at least one type of data recording the nervous system (brain imaging such as MRI, fMRI or PET; EEG, MEG or NIRS; intracranial or cellular electrophysiology). "
             "0 if there are only behavior, questionnaires, eye tracking, or peripheral signals such as EMG or heart rate, or if there was only brain stimulation without recording.",
             "Individual participant level: 1 if there are records of each individual participant (raw data, per-person processed results, per-person connectivity matrices, etc.). "
             "0 if there are only atlases, probability maps or group averages made by combining multiple people.",
             "Cellular recordings (Patch-seq, etc.) obtained from brain tissue surgically removed from living patients are treated as living human participant data (1).",
             "If the description is short, open the link to check."]
    write(V + "to_judge/inclusion_check2_sheet_2026-11-25.xlsx", guide, sheet,
          dict(A=5, B=10, C=22, D=40, E=16, F=20, G=70, H=30, I=14, J=14, K=14, L=24), "Judgment")
    print(s.repo.value_counts().to_string())


def continue_sheet():
    """The first return judged only the first column; the other two were left blank and eleven notes were written in
    the second column. This sheet keeps the first author's first column, moves those notes to the note column, and
    marks the other two columns '-' (not needed) where the first column is 0, since such a dataset is out of scope
    whatever the other two say. Nothing from the answer key is used."""
    import openpyxl
    src = V + "completed/inclusion_check2_sheet_2026-11-25_returned_2026-11-25.xlsx"
    out = V + "to_judge/inclusion_check2_sheet_2026-11-25_continue.xlsx"
    wb = openpyxl.load_workbook(src)
    ws = wb["Judgment"]
    col = {c.value: c.column for c in ws[1]}
    live, brain, ind, note = (col[k] for k in ["Data from living human participants", "Recording of the brain (nervous system)", "Individual-level data", "Note"])
    moved = todo = 0
    for r in range(2, ws.max_row + 1):
        b = ws.cell(r, brain).value
        if b is not None and str(b).strip() not in {"1", "0", "?", "1.0", "0.0"}:
            ws.cell(r, note).value = b
            ws.cell(r, brain).value = None
            moved += 1
        if str(ws.cell(r, live).value).strip() in {"0", "0.0"}:
            ws.cell(r, brain).value = ws.cell(r, brain).value or "-"
            ws.cell(r, ind).value = ws.cell(r, ind).value or "-"
        else:
            todo += 1
    g = wb["Judgment method"]
    # the returned guide no longer carries the definition of the second column; it is added back from the issued
    # sheet, and the first author's own wording of the other lines is kept as returned
    g.insert_rows(2, 3)
    g.cell(4, 1).value = ("Brain (nervous system) recording (criterion of the sheet sent): 1 if there is at least one set of data recording the nervous system (brain imaging such as MRI, fMRI or PET; EEG, MEG or NIRS; "
                          "intracranial or cellular electrophysiology). 0 if there are only behaviour, questionnaires, eye tracking, or peripheral signals such as electromyography or heart rate, "
                          "or if the brain was only stimulated without recording.")
    g.cell(2, 1).value = (f"Continued judgment (2026-11-25): in the first returned version only the first column was filled in. Please fill in \"Brain (nervous system) recording\" and "
                          f"\"Individual participant level\" for the {todo} datasets whose first column is 1 or ?. Datasets whose first column is 0 are excluded regardless of "
                          "the other two columns, so they are marked '-'.")
    g.cell(3, 1).value = f"The {moved} explanations that had been written in the \"brain (nervous system) recording\" column were moved to the note column. The judgments in the first column are kept unchanged."
    wb.save(out)
    print(moved, "notes moved;", todo, "rows to complete ->", out)


def rule_reason(r):
    """Why the rules decided as they did, from the same rules (code_items.py); shown only after judging."""
    from code_items import AN
    if not r.live:
        if r.repo == "OpenNeuro":
            head = re.sub(r"[_\-]", " ", (str(r["name"]) + " " + str(r.text)[:1500]).lower())
            m = re.search(AN, head)
            return f"animal word '{m.group(0)}' in \"...{head[max(0, m.start() - 40):m.end() + 20]}...\"" if m else "animal ethics or phantom/placeholder"
        return "species field or text not human"
    if not r.brain:
        return "no brain recording in the modality field or text"
    if not r.individual:
        return "title names an atlas or map"
    return "included"


def recheck_sheet():
    """After judging: the datasets where the first author's judgment and the rules differ, with the rules' decision,
    for the first author to look at again. The first judgment is kept as it is; the second look goes in new columns."""
    import csv
    csv.field_size_limit(10 ** 9)
    d = pd.read_csv(V + "generated/inclusion2_disagreements.csv")
    s = pd.read_excel(V + "completed/inclusion_check2_sheet_2026-11-25_completed_2026-11-25.xlsx", sheet_name="Judgment")
    c = pd.read_csv("coded.csv")
    s = s[s.No.isin(d.No)].merge(c[["id", "repo", "name", "text", "live", "brain", "individual"]], left_on="Dataset", right_on="id")
    s["rule"] = s.live & s.brain & s.individual
    yn = {True: "1", False: "0"}
    sheet = pd.DataFrame({
        "No": s.No, "Repository": s["Repository"], "Dataset": s["Dataset"], "Title": s["Title"], "Field and technique": s["Field and technique"],
        "Description (beginning)": s["Description (beginning)"], "Link": s["Link"],
        "First judgment (human / brain / individual)": [f"{a} / {b} / {i}" for a, b, i in zip(
            *(s[h].map(lambda x: "" if pd.isna(x) else str(x).replace(".0", "")) for h in
              ["Data from living human participants", "Recording of the brain (nervous system)", "Individual-level data"]))],
        "First note": s["Note"],
        "Rule (human / brain / individual)": [f"{yn[a]} / {yn[b]} / {yn[i]}" for a, b, i in zip(s.live, s.brain, s.individual)],
        "Rule outcome": s.rule.map({True: "Include", False: "Excluded"}),
        "Basis of the rule": [rule_reason(r) for _, r in s.iterrows()],
        "Second look: living human participants": None, "Second look: brain recording": None, "Second look: individual-level": None, "Reason": None})
    guide = ["Inclusion criteria re-verification: re-examining judgments that differ from the rule (2026-11-25)",
             f"These are the {len(sheet)} of the 160 datasets in the validation sample where the first author's judgment and the rule differ (including ?). Because the judgment is complete, the rule's decision and its evidence are shown alongside.",
             "Look at the link or description again and enter the three cells as 1, 0, or ?. If the first judgment was correct, enter the same value again. Keep the reason short.",
             "The initial judgment is kept unchanged as a record, and the results report both the initial judgment and the re-examined judgment.",
             "If the rule is wrong (e.g. the rule's evidence read a word that is not an animal as an animal), please write this in the reason column. Whether to revise the rule will be decided separately."]
    write(V + "to_judge/inclusion_check2_recheck_sheet_2026-11-25.xlsx", guide, sheet,
          dict(A=5, B=10, C=22, D=40, E=16, F=60, G=30, H=14, I=30, J=14, K=8, L=40, M=10, N=10, O=10, P=30), "Second look")


if __name__ == "__main__":
    if "--recheck" in sys.argv:
        recheck_sheet()
        sys.exit()
    if "--continue" in sys.argv:
        continue_sheet()
        sys.exit()
    changes()
    added_sheet()
    inclusion_sample()
