"""Final human labels and the validation figures that depend on them.

Inputs (in ../05_validation/completed/, except the key):
  audit_reading_sheet_census_2026-11-06_completed.xlsx   first author's census judgments (pasted 6 Nov 2026)
  ml_check_sheet_v2_fulltext_2026-11-06_completed.xlsx   first author's machine-learning judgments
  judgment_revisions_2026-11-27.csv                      later decisions by the first author, one row per changed cell
  key_do_not_open/ml_check_key_2026-11-05.csv            screen flags, opened only after judging was complete
The completed sheets are never edited: revisions are applied here, so both the original judgment and the
change remain on record.

Checks that every census positive is carried into manual_adjudication.py (the lists analysis.py uses),
and writes:
  ../05_validation/generated/final_labels_census_2026-11-06.csv
  ../05_validation/generated/final_labels_ml_2026-11-06.csv
  results_validation_rules.csv   item rules (extract_candidates.py) against final labels, dataset level
  results_ml_check.csv           machine-learning screen against final labels
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

V = "../05_validation/"
CENSUS = V + "completed/audit_reading_sheet_census_2026-11-06_completed.xlsx"
ML = V + "completed/ml_check_sheet_v2_fulltext_2026-11-06_completed.xlsx"
REV = V + "completed/judgment_revisions_2026-11-27.csv"
Q = {"Q1 Consent to sharing": "Q1_sharing", "Q2 Scope of future use": "Q2_future", "Q3 Withdrawal of shared data": "Q3_withdrawal", "Q4 Re-identification ban": "Q4_reid"}


def norm(v):
    if pd.isna(v) or str(v).strip() == "":
        return ""
    s = str(v).strip()
    return "1" if s in ("1", "1.0") else "0" if s in ("0", "0.0") else s


def apply(df, sheet_file, cols):
    rev = pd.read_csv(REV, dtype=str, keep_default_na=False)
    rev = rev[rev.sheet == sheet_file.split("/")[-1]]
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(norm)
    for _, r in rev.iterrows():
        i = out.index[out.No == int(r.No)][0]
        if out.at[i, r.column] != norm(r.before):
            sys.exit(f"revision log does not match the sheet: No {r.No} {r.column}")
        out.at[i, r.column] = norm(r.after)
    return out, len(rev)


def census():
    df = pd.read_excel(CENSUS, sheet_name="Sentences")
    lab, n = apply(df, CENSUS, list(Q))
    lab = lab[["No", "Repository", "Dataset", "sid", "Sentences"] + list(Q)].rename(columns={"Repository": "repo", "Dataset": "id", "Sentences": "sent", **Q})
    lab.to_csv(V + "generated/final_labels_census_2026-11-06.csv", index=False)
    pos = {q: sorted(lab.loc[lab[q] == "1", "id"].unique()) for q in Q.values()}
    unc = {q: sorted(lab.loc[lab[q] == "?", "id"].unique()) for q in Q.values()}
    print(f"census: {len(lab)} sentences, {n} revisions applied")
    print("  positive datasets:", {k: v for k, v in pos.items() if v})
    print("  '?' datasets:", {k: v for k, v in unc.items() if v})
    from manual_adjudication import CONSENT_SHARING, FUTURE_SCOPE, REID_TEXT, UNCERTAIN_SHARING, WITHDRAWAL, flat
    need = [(pos["Q1_sharing"], flat(CONSENT_SHARING)), (unc["Q1_sharing"], set(UNCERTAIN_SHARING)),
            (pos["Q2_future"], flat(FUTURE_SCOPE)), (pos["Q3_withdrawal"], flat(WITHDRAWAL)), (pos["Q4_reid"], flat(REID_TEXT))]
    missing = [i for ids, lst in need for i in ids if i not in lst]
    if missing:
        sys.exit(f"census positives not in manual_adjudication.py: {missing}")
    print("  all census positives are in manual_adjudication.py")
    # The reverse direction (added 27 Nov 2026 after the independent review): every dataset in the lists must come
    # from a judgment sheet as entered plus the recorded revisions, i.e. the census sheet, the outside-net sheet or
    # the sheet of datasets added on 25 Nov. Anything else stops the run.
    other = {q: set() for q in ["Q1_sharing", "Q1_uncertain", "Q2_future", "Q3_withdrawal", "Q4_reid"]}
    qcols = {"Q1 Consent to sharing": "Q1_sharing", "Q2 Scope of future use": "Q2_future", "Q3 Withdrawal of shared data": "Q3_withdrawal", "Q4 Re-identification ban": "Q4_reid"}
    for f in ["outside_net_sheet_2026-11-06_completed_2026-11-25.xlsx", "added_datasets_sheet_2026-11-25_completed_2026-11-25.xlsx"]:
        sh = pd.read_excel(V + "completed/" + f, sheet_name="Sentences")
        for c, q in qcols.items():
            vals = sh[c].map(norm)
            other[q] |= set(sh.loc[vals == "1", "Dataset"])
            if q == "Q1_sharing":
                other["Q1_uncertain"] |= set(sh.loc[vals == "?", "Dataset"])
    sys.path.insert(0, V + "scripts")
    from make_sheet_second_coder import first_author_labels
    fa = first_author_labels()  # every candidate sentence: first reading (v3 sheet) and census with revisions
    fpos = {q: set(fa.loc[fa[q] == "1", "id"]) for q in ["Q1_sharing", "Q2_future", "Q3_withdrawal", "Q4_reid"]}
    func = set(fa.loc[fa["Q1_sharing"] == "?", "id"])
    # first-author decisions made outside the sheets, each with its source (transcribed 27 Nov 2026)
    dec = pd.read_csv(V + "completed/dataset_level_decisions_2026-11-27.csv")
    for q in fpos:
        fpos[q] |= set(dec.loc[(dec.item == q) & (dec.value.astype(str) == "1"), "dataset"])
    # the consent-to-sharing list holds ambiguous ("?") statements too; the main analysis takes them out
    sources = [("consent to sharing", flat(CONSENT_SHARING), fpos["Q1_sharing"] | func | other["Q1_sharing"] | other["Q1_uncertain"]),
               ("ambiguous sharing", set(UNCERTAIN_SHARING), func | other["Q1_uncertain"]),
               ("scope of future use", flat(FUTURE_SCOPE), fpos["Q2_future"] | other["Q2_future"]),
               ("withdrawal", flat(WITHDRAWAL), fpos["Q3_withdrawal"] | other["Q3_withdrawal"]),
               ("re-identification ban", flat(REID_TEXT), fpos["Q4_reid"] | other["Q4_reid"])]
    # and the forward direction over all sheets: a positive judgment whose dataset is in the corpus must be in the lists
    lack = {name: sorted(judged - set(lst)) for name, lst, judged in sources if judged - set(lst)}
    from analysis import load
    corpus = set(load().id)
    lack = {k: [i for i in v if i in corpus] for k, v in lack.items()}
    lack = {k: v for k, v in lack.items() if v}
    if any(k != "ambiguous sharing" for k in lack):
        sys.exit(f"positive judgments of corpus datasets missing from manual_adjudication.py: {lack}")
    print("  corpus datasets judged '?' but settled later (in the decisions file):", lack.get("ambiguous sharing", []))
    extra = {name: sorted(set(lst) - judged) for name, lst, judged in sources if set(lst) - judged}
    if extra:
        sys.exit(f"datasets in manual_adjudication.py without a positive judgment in any sheet: {extra}")
    print("  every dataset in manual_adjudication.py has a positive judgment in a sheet (census, outside net, added)")


def rules_vs_final():
    from analysis import load
    df = load().set_index("id")
    c = pd.read_csv("candidates_v2.csv")
    rule = c.groupby("id")[["Q1_sharing", "Q2_future", "Q3_withdrawal", "Q4_reid"]].max().reindex(df.index).fillna(0).astype(int)
    fin = pd.DataFrame({"Q1_sharing": df.text_consent_sharing, "Q2_future": df.text_future_scope,
                        "Q3_withdrawal": df.text_withdrawal, "Q4_reid": df.text_reid_ban}).astype(int)
    rows = []
    for q in fin:
        a, b = fin[q], rule[q]
        rows.append(dict(item=q, final_pos=int(a.sum()), rule_pos=int(b.sum()), both=int((a & b).sum()),
                         rule_only=int(((1 - a) & b).sum()), final_only=int((a & (1 - b)).sum()),
                         kappa=cohen_kappa_score(a, b) if a.sum() + b.sum() else np.nan, n=len(a)))
    r = pd.DataFrame(rows)
    r.to_csv("results_validation_rules.csv", index=False)
    print(r.round(2).to_string(index=False))


def ml():
    df = pd.read_excel(ML, sheet_name="Judgment")
    cols = ["A Dataset analysed", "B Narrow definition", "B Wide definition"]
    lab, n = apply(df, ML, cols)
    key = pd.read_csv(V + "key_do_not_open/ml_check_key_2026-11-05.csv")[["No", "flag"]]
    lab = lab[["No", "Dataset", "Title"] + cols].merge(key, on="No")
    lab.to_csv(V + "generated/final_labels_ml_2026-11-06.csv", index=False)
    rows = []
    for f, g in lab.groupby("flag"):
        rows.append(dict(screen="flagged" if f else "not flagged", n=len(g),
                         narrow_yes=int((g["B Narrow definition"] == "1").sum()), wide_yes=int((g["B Wide definition"] == "1").sum()),
                         analysed_dataset=int((g["A Dataset analysed"] == "1").sum()), unclear=int((g[cols] == "?").any(axis=1).sum())))
    r = pd.DataFrame(rows)
    r.to_csv("results_ml_check.csv", index=False)
    print(f"machine-learning check: {n} revisions applied")
    print(r.to_string(index=False))


if __name__ == "__main__":
    census()
    rules_vs_final()
    ml()
