"""Second-coder sheet for the rare items (consent to sharing, scope of future use, withdrawal, re-identification ban).

The second coder judges, blind to the first author's labels, a sample of the candidate sentences of
extract_candidates.py: every sentence the first author marked 1 or ?, every sentence still flagged by the codebook
check, every candidate sentence of a dataset that is positive in the final labels but has no marked sentence, and
a random sample of 120 of the remaining sentences. The sheet shows the sentence with the sentence before and after
it, in random order, with the codebook in English. It shows no label, rule or stratum.

Run from 04_analysis after extract_candidates.py and final_labels.py:
    python3 ../05_validation/scripts/make_sheet_second_coder.py
Outputs:
    ../05_validation/to_judge/second_coder_sheet_2026-11-11.xlsx      sent to the second coder
    ../05_validation/generated/second_coder_sample_2026-11-11.csv     row number -> candidate sentence and stratum (not sent)
    ../05_validation/generated/first_author_sentence_labels.csv       first author's final label for every candidate
"""
import sys

import pandas as pd
from openpyxl.styles import Alignment

sys.path.insert(0, ".")
from analysis import load  # noqa: E402
from extract_candidates import norm, sentences2  # noqa: E402

V = "../05_validation/"
SEED = 20261111
N_NEGATIVE = 120
SHEET = V + "generated/second_coder_sheet_2026-11-11.xlsx"  # issued 11 Nov 2026; moved here once returned
SAMPLE = V + "generated/second_coder_sample_2026-11-11.csv"
LABELS = V + "generated/first_author_sentence_labels.csv"
ITEMS = ["Q1_sharing", "Q2_future", "Q3_withdrawal", "Q4_reid"]
V3 = {"Q1 Consent to sharing": "Q1_sharing", "Q2 Scope of future use": "Q2_future", "Q3 Withdrawal of shared data": "Q3_withdrawal", "Q4 Re-identification ban": "Q4_reid"}


def norm_value(v):
    s = "" if pd.isna(v) else str(v).strip()
    return {"1.0": "1", "0.0": "", "0": ""}.get(s, s)


def first_author_labels(before=None):
    """Final first-author label for each candidate sentence: the first reading (v3 sheet, matched by text) for the
    candidates it covers, and the census sheet with revisions (final_labels.py output) for the rest.
    before="YYYY-MM-DD" undoes the census revisions dated on or after that day, so that agreement with the second
    coder can be computed on the labels as they stood when the second coder judged (added 27 Nov 2026)."""
    # every candidate sentence the first author judged, including those of datasets that later fell outside the scope
    # (candidates_v2.csv is now limited to the corpus; fixed 27 Nov 2026 so that no sampled sentence loses its label)
    c = pd.read_csv(V + "generated/candidates_judged_2026-11-06.csv")[["repo", "id", "sid", "sent"]]
    for q in ITEMS:
        c[q] = ""
    c["source"] = ""
    v3 = pd.read_excel(V + "completed/audit_reading_sheet_v3_2026-11-05_rejudged.xlsx", sheet_name="Sentences")
    v3 = v3.rename(columns={"Dataset": "id", "Sentences": "sent", **V3})
    v3["n"] = v3.sent.map(norm)
    for i, row in c.iterrows():
        cs = norm(row.sent)
        same = v3[v3.id == row.id]
        hit = same[[(cs in t or t in cs) for t in same.n]]
        if len(hit):
            for q in ITEMS:
                vals = {norm_value(x) for x in hit[q]}
                c.at[i, q] = "1" if "1" in vals else "?" if "?" in vals else ""
            c.at[i, "source"] = "first reading"
    cen = pd.read_csv(V + "generated/final_labels_census_2026-11-06.csv", dtype=str, keep_default_na=False)
    cen = cen.set_index(["id", "sid"])
    for i, row in c.iterrows():
        k = (row.id, str(row.sid))
        if row.source == "" and k in cen.index:
            for q in ITEMS:
                c.at[i, q] = norm_value(cen.loc[k, q])
            c.at[i, "source"] = "census"
    if before:
        rev = pd.read_csv(V + "completed/judgment_revisions_2026-11-27.csv", dtype=str, keep_default_na=False)
        rev = rev[rev.sheet.str.startswith("audit_reading_sheet_census") & (rev.date >= before)]
        sheet = pd.read_excel(V + "completed/audit_reading_sheet_census_2026-11-06_completed.xlsx", sheet_name="Sentences")
        where = {str(n): (d, int(sd)) for n, d, sd in zip(sheet.No, sheet["Dataset"], sheet.sid)}
        for _, r in rev.iloc[::-1].iterrows():
            i, sid = where[r.No]
            m = (c.id == i) & (c.sid == sid) & (c.source == "census")
            c.loc[m, V3[r.column]] = norm_value(r.before)
    return c


def main():
    lab = first_author_labels()
    lab.to_csv(LABELS, index=False)
    marked = lab[ITEMS].isin(["1", "?"]).any(axis=1)
    # flags of the codebook check that are still undecided (they may change a census label)
    flags = pd.read_csv(V + "generated/codebook_flags_2026-11-06.csv", dtype=str)
    rev = pd.read_csv(V + "completed/judgment_revisions_2026-11-27.csv", dtype=str)
    done = set(rev.sheet + "#" + rev.No + "#" + rev.column)
    open_flags = flags[flags.sheet.str.startswith("audit_reading") & ~(flags.sheet + "#" + flags.No + "#" + flags.column).isin(done)]
    cen_sheet = pd.read_excel(V + "completed/audit_reading_sheet_census_2026-11-06_completed.xlsx", sheet_name="Sentences")
    flagged_keys = {(r["Dataset"], int(r["sid"])) for _, r in cen_sheet[cen_sheet.No.astype(str).isin(open_flags.No)].iterrows()}
    flagged = pd.Series([(i, int(s)) in flagged_keys for i, s in zip(lab.id, lab.sid)], index=lab.index)
    # datasets positive in the final labels with no marked sentence (a label set from the full sentence or context)
    from manual_adjudication import CONSENT_SHARING, FUTURE_SCOPE, REID_TEXT, WITHDRAWAL, flat
    positive_ids = set(flat(CONSENT_SHARING)) | set(flat(FUTURE_SCOPE)) | set(flat(REID_TEXT)) | set(flat(WITHDRAWAL))
    unmarked_pos = lab.id.isin(positive_ids - set(lab[marked].id))
    stratum = pd.Series("negative", index=lab.index)
    stratum[unmarked_pos] = "positive dataset, no marked sentence"
    stratum[flagged] = "open codebook flag"
    stratum[marked] = "marked by first author"
    lab["stratum"] = stratum
    pos = lab[lab.stratum != "negative"]
    neg = lab[lab.stratum == "negative"].sample(n=N_NEGATIVE, random_state=SEED)
    s = pd.concat([pos, neg]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    text = load().set_index("id").text.astype(str).to_dict()
    cache = {}

    def context(i, sid):
        if i not in cache:
            cache[i] = sentences2(text[i])
        x = cache[i]
        return (x[sid - 1] if sid > 0 else ""), (x[sid + 1] if sid + 1 < len(x) else "")

    s[["before", "after"]] = [context(i, int(sid)) for i, sid in zip(s.id, s.sid)]
    s.insert(0, "No", range(1, len(s) + 1))
    s[["No", "repo", "id", "sid", "stratum"] + ITEMS].to_csv(SAMPLE, index=False)

    sheet = pd.DataFrame({"No": s.No, "Repository": s.repo, "Dataset": s.id, "Sentence": s.sent,
                          "Q1 Consent to sharing": None, "Q2 Scope of future use": None, "Q3 Withdrawal of shared data": None,
                          "Q4 Re-identification ban": None, "Note": None,
                          "Sentence before": s.before, "Sentence after": s.after})
    with pd.ExcelWriter(SHEET, engine="openpyxl") as w:
        pd.DataFrame({"Instructions": INSTRUCTIONS}).to_excel(w, sheet_name="Instructions", index=False)
        pd.DataFrame(PRACTICE, columns=["Sentence (source)", "Q1", "Q2", "Q3", "Q4", "Why"]).to_excel(
            w, sheet_name="Examples", index=False)
        sheet.to_excel(w, sheet_name="Sentences", index=False)
        for name, widths in [("Sentences", dict(A=5, B=11, C=16, D=70, E=10, F=10, G=10, H=10, I=24, J=45, K=45)),
                             ("Examples", dict(A=70, B=5, C=5, D=5, E=5, F=60)), ("Instructions", dict(A=120))]:
            ws = w.sheets[name]
            for col, wd in widths.items():
                ws.column_dimensions[col].width = wd
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
    print(len(sheet), "sentences ->", SHEET)
    print(s.stratum.value_counts().to_string())


INSTRUCTIONS = [
    "Second coding of consent and use conditions in dataset records (OpenNeuro, DANDI, EBRAINS, Donders Repository)",
    "What to do. The 'Sentences' sheet lists sentences taken from public dataset records. For each sentence, put 1 in every "
    "column whose question it answers, and leave the others empty. One sentence can answer more than one question. "
    "Judge the sentence itself; use the sentence before and after only when the sentence alone is unclear. "
    "If you still cannot decide, write ? and give the reason in Note. Rows that are not sentences (code, table fragments): "
    "write 'not a sentence' in Note.",
    "Please do not look up how the sentences were judged before, and do not discuss them with the first author until "
    "you have finished. The order of the sentences is random.",
    "Q1 Consent to sharing. The sentence says what participants agreed to about sharing their own data (public release, "
    "deposit in a repository, provision to other researchers), or that some did not agree and their data were withheld.",
    "   Not Q1: consent to take part in the study only; a statement that the researchers share the data; a statement that "
    "a consent form is attached.",
    "   'Publication' or 'publish': 1 if it clearly refers to the data themselves ('publication of these data', 'publish "
    "their data'); ? if it may refer to publishing results ('consent with data acquisition and publication', 'use of "
    "their data in research publications').",
    "Q2 Scope of future use. The sentence says for which later uses or purposes participants gave consent (future "
    "research, secondary analysis, any research purpose, a stated field only).",
    "   Not Q2: a licence term (CC0, commercial use allowed); a researcher's statement that the data can be reused. "
    "Participants must be said to have consented to the use or scope.",
    "Q3 Withdrawal of shared data. The sentence says whether participants can withdraw, or have deleted, data that have "
    "already been shared.",
    "   Not Q3: people who dropped out or were excluded during the study; refusal before sharing; drug or medication "
    "withdrawal.",
    "Q4 Re-identification ban. The sentence asks users of the data not to identify participants or not to contact them.",
    "   Not Q4: a description of de-identification or defacing done by the researchers; a mention that a data use "
    "agreement exists without the ban in the sentence; a request to contact the research team.",
    "? is counted twice in the analysis: as not applicable in the main analysis and as applicable in a sensitivity "
    "analysis.",
    "The 'Examples' sheet gives sentences from the codebook with their answers. Read them before you start.",
    "Expected time: 1.5 to 2 hours. When finished, save the file with '_completed' at the end of its name and return it.",
]

PRACTICE = [
    ("All participants provided written informed consent for public data sharing. (OpenNeuro ds007182)",
     "1", "", "", "", "Participants agreed to public sharing of their data."),
    ("Subjects provided written informed consent in accordance with the Declaration of Helsinki. (OpenNeuro ds004280)",
     "", "", "", "", "Consent to take part only; nothing about sharing."),
    ("All patients and/or their parents provided informed consent to reuse their clinical data for research purposes. "
     "(OpenNeuro ds004944)", "", "1", "", "", "Participants consented to a scope of later use (research purposes)."),
    ("This dataset can be reused to reproduce the results presented in Cecchini et al., (2023) ... (EBRAINS 0d145ebe)",
     "", "", "", "", "A researcher's statement about reuse, not participants' consent."),
    ("... some were assigned to participants who did not consent or withdrew before data collection. (OpenNeuro ds008162)",
     "", "", "", "", "Withdrawal before data collection, not withdrawal of shared data."),
    ("... users must not perform analyses aimed at re-identifying individual subjects. (OpenNeuro ds005531)",
     "", "", "", "1", "Users are asked not to re-identify participants."),
    ("Participant identity was protected through automated defacing of the anatomical data ... (OpenNeuro ds001415)",
     "", "", "", "", "Describes de-identification by the researchers; no request to users."),
]

if __name__ == "__main__":
    main()
