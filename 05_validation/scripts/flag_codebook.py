"""Codebook check by script: flag judgments that the written codebook criteria put in doubt.

The codebook is the "Judgment method" sheet of each reading sheet. Each rule below encodes one criterion stated
there, applied to the judgments as entered (the *_completed.xlsx files, never edited). A flag is a question
for the first author, not a correction: the first author decides every flag, and each decided change is
written to judgment_revisions_2026-11-27.csv with its reason. final_labels.py applies those revisions.

Run from 04_analysis:
    python3 ../05_validation/scripts/flag_codebook.py
Outputs (in 05_validation/):
    generated/codebook_flags_2026-11-06.csv   one row per flagged cell: sheet, No, dataset, column, value, rule
    generated/codebook_flags_coverage.txt     how the flags relate to the revisions on record
    to_judge/codebook_flags_sheet_2026-11-06.xlsx   the flags still to be decided
"""
import re

import pandas as pd

V = "../05_validation/"
CENSUS = "audit_reading_sheet_census_2026-11-06_completed.xlsx"
ML = "ml_check_sheet_v2_fulltext_2026-11-06_completed.xlsx"
DONE = V + "completed/"
REV = DONE + "judgment_revisions_2026-11-27.csv"
OUT = V + "generated/codebook_flags_2026-11-06.csv"

# --- word lists, each taken from a criterion in the census codebook --------------------------------------
CONSENT = r"consent|agree|permission|authori[sz]"
PERSON = r"participant|subject|patient|volunteer|parent|guardian|child|donor|individual|respondent|infant|adult"
SHARE = (r"shar|public|deposit|repositor|availab|distribut|openly|open access|upload|releas|disseminat"
         r"|third part|other research|outside|external|database|archiv|openneuro|dandi|ebrains")
PUBLICATION_ONLY = r"publish|publication"
FUTURE = (r"future|secondary|re-?us|further (research|stud|analys)|any (research|purpose)|other (research|stud|purpose)"
          r"|broad|scientific purposes|research purposes")
LICENCE = r"cc0|cc-by|cc by|licen[cs]e|commercial|public domain"
DROPOUT = r"before (data collection|the (study|experiment|scan))|dropp?ed out|drop-?out|excluded|medication|drug|alcohol"
IDENT = r"identif|identity|recontact|re-contact|contact (the |any )?(participant|subject|individual)"
BAN = r"\bnot\b|\bno\b|never|must|shall|prohibit|forbid|refrain|may only"
CONTACT_TEAM = r"contact (us|the (authors?|team|investigators?|corresponding|data (owner|manager)s?))"

# --- word lists for the machine-learning codebook ----------------------------------------------------------
STRONG_ML = (r"classifier|decod|predictive model|prediction model|neural network|deep learning|convolutional|\bcnn"
             r"|transformer|support vector|\bsvm|random forest|self-supervised|foundation model")  # the codebook's list
AMBIGUOUS_ML = (r"supervis\w+ (by|the|session|experiment)|(diagnos\w+|tissue|lesion) classification"
                r"|classif\w+ (of|into) (trials|headache|disorder)|training (session|phase|trials|block)"
                r"|literature|review")
UNSUPERVISED = (r"k-?means|hierarchical clustering|\bward\b|louvain|infomap|community detection|independent component"
                r"|\bica\b|\btiva\b|gaussian mixture|spectral clustering|consensus clustering|dbscan|clustering algorithm"
                r"|unsupervised")
STAT_CLUSTER = (r"tfce|threshold-free|cluster-?(size|level|based|wise|forming|extent|corrected|correction)"
                r"|cluster threshold|searchlight")
ICA_CLEAN = r"(ica|independent component)\w*.{0,60}(artefact|artifact|noise|denois|aroma|\bfix\b|clean|eye|blink|muscle)"
DATA_OR_TOOL = (r"we (present|release|introduce|describe|share|provide)( here)? (a|an|the|this|our)? ?(new )?"
                r"(dataset|database|data set|toolbox|tool|software|package|pipeline|resource)"
                r"|data descriptor|tutorial|example (data|dataset)|test (data|dataset)|demo")
REUSE = r"sub-\d{2,3}|downloaded|obtained from|retrieved from|available (on|from|at|through) openneuro|we used (data|the dataset)"


def has(p, s):
    return bool(re.search(p, s, re.I))


def val(v):
    s = "" if pd.isna(v) else str(v).strip()
    return {"1.0": "1", "0.0": "0"}.get(s, s)


def census_flags():
    d = pd.read_excel(DONE + CENSUS, sheet_name="Sentences")
    rows = []
    for _, r in d.iterrows():
        s = " ".join(str(r[c]) for c in ["Sentences"] if pd.notna(r[c]))
        def add(col, rule):
            rows.append(dict(sheet=CENSUS, No=r.No, dataset=r["Dataset"], column=col, value=val(r[col]), rule=rule))
        q1, q2, q3, q4 = (val(r[c]) for c in ["Q1 Consent to sharing", "Q2 Scope of future use", "Q3 Withdrawal of shared data", "Q4 Re-identification ban"])
        # Q1: participants' agreement about sharing their data
        if q1 in ("1", "?"):
            if not has(PERSON, s):
                add("Q1 Consent to sharing", "Q1 marked but no participant is the subject of the agreement")
            if not has(SHARE, s) and has(PUBLICATION_ONLY, s):
                add("Q1 Consent to sharing", "Q1 marked but the only sharing word is publication (codebook: ? if it may mean results)")
            elif not has(SHARE, s) and not has(PUBLICATION_ONLY, s):
                add("Q1 Consent to sharing", "Q1 marked but no sharing word (consent to take part only)")
            if not has(CONSENT, s) and not has(r"withh|did not|declin|refus|not (all|every)", s):
                add("Q1 Consent to sharing", "Q1 marked but no consent or agreement word")
        elif q1 == "" and has(CONSENT, s) and has(PERSON, s) and (has(SHARE, s) or has(PUBLICATION_ONLY, s)):
            add("Q1 Consent to sharing", "Q1 blank but participant, consent and sharing or publication words co-occur")
        # Q2: participants consented to a use or scope (a licence or a researcher's statement is not)
        if q2 in ("1", "?"):
            if not has(CONSENT, s):
                add("Q2 Scope of future use", "Q2 marked but no consent or agreement word (codebook: participants must have consented)")
            elif has(LICENCE, s) and not has(PERSON, s):
                add("Q2 Scope of future use", "Q2 marked but the scope is a licence term")
        elif q2 == "" and has(CONSENT, s) and has(PERSON, s) and has(FUTURE, s):
            add("Q2 Scope of future use", "Q2 blank but participant, consent and future-use words co-occur")
        # Q3: withdrawal of data already shared (not dropout, not drug withdrawal)
        if q3 in ("1", "?") and has(DROPOUT, s):
            add("Q3 Withdrawal of shared data", "Q3 marked but the sentence speaks of dropout, exclusion or drugs")
        elif q3 == "" and has(r"withdr[ae]w|delet|remov", s) and has(r"shared|deposit|repositor|publish|release", s):
            add("Q3 Withdrawal of shared data", "Q3 blank but withdrawal or deletion of released data is mentioned")
        # Q4: users are asked not to identify or contact participants
        if q4 in ("1", "?"):
            if not has(IDENT, s):
                add("Q4 Re-identification ban", "Q4 marked but no identification or participant-contact word")
            elif has(CONTACT_TEAM, s):
                add("Q4 Re-identification ban", "Q4 marked but the contact is with the team, not with participants")
        elif q4 == "" and has(IDENT, s) and has(BAN, s):
            add("Q4 Re-identification ban", "Q4 blank but an identification word appears with a prohibition aimed at users")
    return rows


def ml_flags():
    d = pd.read_excel(DONE + ML, sheet_name="Judgment")
    rows = []
    for _, r in d.iterrows():
        a_ev = "" if pd.isna(r["A Evidence sentence"]) else str(r["A Evidence sentence"])
        b_ev = "" if pd.isna(r["B Evidence sentence"]) else str(r["B Evidence sentence"])
        a, n, w = val(r["A Dataset analysed"]), val(r["B Narrow definition"]), val(r["B Wide definition"])
        def add(col, rule):
            rows.append(dict(sheet=ML, No=r.No, dataset=r["Dataset"], column=col,
                             value={"A Dataset analysed": a, "B Narrow definition": n, "B Wide definition": w}[col], rule=rule))
        if str(r["Source of the full text"]).startswith("No open"):
            for col in ("A Dataset analysed", "B Narrow definition", "B Wide definition"):
                add(col, "No open full text: decide from the publisher's full text")
        # A: the paper analysed the named dataset (a data or tool paper that names its own data does not count)
        if a == "1" and has(DATA_OR_TOOL, a_ev + " " + b_ev):
            add("A Dataset analysed", "A marked but the evidence describes a data or tool paper")
        own = [x for x in re.split(r"\s{2,}|(?=\[)", a_ev) if x.strip()]
        if a == "1" and own and all(re.search(r"\[(data (availability|records)|code availability|availability)", x, re.I)
                                    or has(r"(are|is) (openly |publicly )?available (on|in|at|from|through) (the )?openneuro", x) for x in own):
            add("A Dataset analysed", "A marked but every evidence sentence only says the authors' own data are on OpenNeuro")
        if a == "1" and has(r"\[data records?\]", a_ev):
            add("A Dataset analysed", "A marked but the paper has a Data Records section, so it may describe the authors' own data")
        if a == "1" and has(r"test(s|ing)?\b|example|tutorial|demonstrat|unit test", a_ev) and not has(REUSE, a_ev):
            add("A Dataset analysed", "A marked but the dataset is named as a test or example")
        if a == "0" and has(REUSE, a_ev + " " + b_ev):
            add("A Dataset analysed", "A blank or 0 but the evidence names subjects or a download of the dataset")
        # B narrow: supervised learning or a learned predictive model
        if n == "1":
            # the narrow definition carries the main machine-learning result, so every positive is re-read
            add("B Narrow definition", "Narrow marked: every positive of the main definition is re-read against the codebook")
            if not has(STRONG_ML, b_ev):
                add("B Narrow definition", "Narrow marked but no term for a supervised or predictive model in the evidence")
            elif has(AMBIGUOUS_ML, b_ev):
                add("B Narrow definition", "Narrow marked but a matching word is used in another sense (session, diagnosis, tissue, review)")
        if n == "0" and (has(STRONG_ML, b_ev) or has(r"train\w*.{0,80}predict|encoding model", b_ev)):
            add("B Narrow definition", "Narrow 0 but the evidence names a supervised or predictive model")
        # B wide: narrow, or unsupervised learning used in the analysis (not artefact removal, not cluster statistics)
        if w == "1" and n != "1":
            unsup = has(UNSUPERVISED, b_ev) and not (has(ICA_CLEAN, b_ev) and not has(r"cluster|tiva|community", b_ev))
            if not unsup:
                add("B Wide definition", "Wide marked without narrow and no unsupervised method used in the analysis")
            if has(STAT_CLUSTER, b_ev) and not has(r"k-?means|hierarchical|louvain|infomap|community|independent component|\bica\b|tiva|mixture", b_ev):
                add("B Wide definition", "Wide marked but the clustering words are cluster-based statistics")
        if w == "1" and n == "0" and has(ICA_CLEAN, b_ev):
            add("B Wide definition", "Wide marked but ICA appears as artefact removal")
        if n == "1" and w == "0":
            add("B Wide definition", "Wide 0 although narrow is 1 (wide includes narrow)")
        if w == "0" and has(UNSUPERVISED, b_ev) and not has(ICA_CLEAN, b_ev):
            add("B Wide definition", "Wide 0 but the evidence names an unsupervised method")
    return rows


def main():
    f = pd.DataFrame(census_flags() + ml_flags())
    # the wide definition includes the narrow one, so a flagged narrow cell puts the wide cell in question too
    narrow = f[(f.sheet == ML) & (f.column == "B Narrow definition")]
    m = pd.read_excel(DONE + ML, sheet_name="Judgment").set_index("No")
    extra = [dict(sheet=ML, No=n, dataset=m.loc[n, "Dataset"], column="B Wide definition", value=val(m.loc[n, "B Wide definition"]),
                  rule="Narrow flagged; the wide definition includes the narrow one") for n in narrow.No.unique()]
    f = pd.concat([f, pd.DataFrame(extra)], ignore_index=True)
    f = f.groupby(["sheet", "No", "dataset", "column", "value"], as_index=False).rule.agg(" | ".join)
    f.to_csv(OUT, index=False)
    rev = pd.read_csv(REV, dtype=str, keep_default_na=False)
    key = lambda x: x.sheet + "#" + x.No.astype(str) + "#" + x.column
    fk, rk = set(key(f.astype(str))), set(key(rev))
    lines = [f"flags: {len(f)} cells ({f.sheet.eq(CENSUS).sum()} census, {f.sheet.eq(ML).sum()} machine learning)",
             f"revisions on record: {len(rk)}; flagged by script: {len(rk & fk)}; not flagged: {len(rk - fk)}",
             f"flags without a revision (to be decided by the first author): {len(fk - rk)}"]
    for k in sorted(rk - fk):
        r = rev[key(rev) == k].iloc[0]
        lines.append(f"  not flagged: {r.sheet[:12]} No {r.No} {r.dataset} {r.column} {r.before}->{r.after} | {r.reason[:110]}")
    open(V + "generated/codebook_flags_coverage.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


def decision_sheet():
    """Sheet for the flags that have no decision on record yet. Shows the sentence or evidence, the value as
    entered and the rule that fired; nothing else (no earlier reasons, no proposals)."""
    from openpyxl.styles import Alignment
    f = pd.read_csv(OUT, dtype=str, keep_default_na=False)
    rev = pd.read_csv(REV, dtype=str, keep_default_na=False)
    done = set(rev.sheet + "#" + rev.No + "#" + rev.column)
    f = f[~(f.sheet + "#" + f.No + "#" + f.column).isin(done)].copy()
    cen = pd.read_excel(DONE + CENSUS, sheet_name="Sentences").astype({"No": str}).set_index("No")
    ml = pd.read_excel(DONE + ML, sheet_name="Judgment").astype({"No": str}).set_index("No")
    def text(r):
        if r.sheet == CENSUS:
            c = cen.loc[r.No]
            return f"{c['Sentences']}\n\n[Before] {c['Preceding sentence']}\n[After] {c['Following sentence']}"
        m = ml.loc[r.No]
        return f"{m['Title']}\n{m['Source of the full text']} {m['Link to full text']}\n\n[A evidence] {m['A Evidence sentence']}\n\n[B evidence] {m['B Evidence sentence']}"[:32000]
    sh = pd.DataFrame({"No": range(1, len(f) + 1), "Sheet": ["All sentences" if s == CENSUS else "Machine learning" for s in f.sheet],
                       "Row number": f.No.values, "Dataset": f.dataset.values, "Cell": f.column.values, "Value as entered": f.value.values,
                       "Rule": f.rule.values, "Decision (keep / new value)": None, "Reason": None,
                       "Sentence or evidence": [text(r) for r in f.itertuples()]})
    out = V + "to_judge/codebook_flags_sheet_2026-11-06.xlsx"
    guide = ["Codebook check (script, 2026-11-06)",
             f"The {len(sh)} cells in the \"Judgment\" sheet are those, among the cells that flag_codebook.py pointed out for re-examination against the codebook, that do not yet have a decision.",
             "Decide whether to keep the first judgment value of each cell or change it. In the 'Decision' column write keep, or the value to change to (1, 0, ?), and if you change it, write the reason.",
             "The rule is only a question, not the correct answer. Most will likely be kept as they are.",
             "The machine learning cell is decided from the evidence sentences; if they are insufficient, open the main-text link. The criteria are the same as the 'Judgment method' in the original sheet."]
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        pd.DataFrame({"Judgment method": guide}).to_excel(w, sheet_name="Judgment method", index=False)
        sh.to_excel(w, sheet_name="Judgment", index=False)
        ws = w.sheets["Judgment"]
        for col, wd in dict(A=5, B=9, C=7, D=16, E=12, F=8, G=40, H=14, I=24, J=90).items():
            ws.column_dimensions[col].width = wd
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        w.sheets["Judgment method"].column_dimensions["A"].width = 120
    print(len(sh), "undecided flags ->", out)


if __name__ == "__main__":
    decision_sheet()
