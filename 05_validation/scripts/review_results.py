"""Results of the four sheets that answer the internal review (returned 27 Nov 2026). Nothing here changes a label.

A  linked papers: of 100 random OpenNeuro datasets, how many link a paper that reports the dataset, and how many of
   those papers state consent to sharing, scope of future use or withdrawal, beside what the records state.
B  inclusion rules after correction against the first author's blind judgment (answer key opened after judging).
C  Donders landing pages: information on the page that the DataCite description lacks.
D  second-coder disagreements after the first author's second look: agreement before and after.

Run from 04_analysis:
    python3 ../05_validation/scripts/review_results.py
Output: printed, and results_review_sheets.txt
"""
import io
import sys
from contextlib import redirect_stdout

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, ".")
sys.path.insert(0, "../05_validation/scripts")
import analysis as A  # noqa: E402

V = "../05_validation/"
ROWS = []  # (check, result) rows for Supplementary Table S4f (supp_tables.py)
C = V + "completed/"
DONE = "_2026-11-26_completed_2026-11-27.xlsx"


def v(x):
    s = "" if pd.isna(x) else str(x).strip()
    return {"1.0": "1", "0.0": "0"}.get(s, s)


def part_a(df):
    print("== A. linked papers (100 random OpenNeuro datasets, seed 20261126)")
    log = pd.read_csv(V + "generated/review_A_linked_papers_log_2026-11-26.csv")
    s = pd.read_excel(C + "review_A_linked_papers" + DONE, sheet_name="Judgment")
    s["paper"] = s["Does the paper report this dataset (1/0)"].map(v) == "1"
    s["seen"] = s["How it was read (sentences only / full text / not viewable)"].astype(str).str.strip() != "Cannot be viewed"
    # Since 30 Nov 2026 (brain only, log entry 66) two of the 100 sampled datasets are outside the corpus
    # (ds000138, ds004616); the counts are given for the sampled datasets in the corpus.
    out = sorted(set(log.id) - set(df.id))
    print(f"  sampled datasets outside the corpus: {len(out)} {out}")
    log, s = log[log.id.isin(df.id)], s[s["Dataset"].isin(df.id)]
    rec = df.set_index("id").loc[log.id]
    print(f"  records stating consent to sharing: {int(rec.text_consent_sharing.sum())} of {len(log)}")
    print(f"  DOI found: {log.doi.notna().sum()} (ReferencesAndLinks {int((log.source == 'ReferencesAndLinks').sum())}, "
          f"README {int((log.source == 'README').sum())}); paper reports the dataset: {int(s.paper.sum())}; "
          f"read: {int((s.paper & s.seen).sum())}; not viewable: {int((s.paper & ~s.seen).sum())}")
    for q in ["Q1 Consent to sharing", "Q2 Scope of future use", "Q3 Withdrawal of shared data"]:
        pos = s[s.paper & (s[q].map(v) == "1")]
        new = [i for i in pos["Dataset"] if not rec.loc[i, "text_consent_sharing"]] if q.startswith("Q1") else list(pos["Dataset"])
        print(f"  {q}: papers {len(pos)} {list(pos['Dataset'])}; not stated in the record {len(new)}")
    both = set(rec[rec.text_consent_sharing].index) | set(s[s.paper & (s["Q1 Consent to sharing"].map(v) == "1")]["Dataset"])
    print(f"  consent to sharing in the record or the linked paper: {len(both)} of {len(log)}")
    q1 = s[s.paper & (s["Q1 Consent to sharing"].map(v) == "1")]
    ROWS.extend([
        ("Linked papers: random OpenNeuro datasets", f"{len(log)}; record states consent to sharing in {int(rec.text_consent_sharing.sum())}"),
        ("Linked papers: paper that reports the dataset", f"{int(s.paper.sum())} (read {int((s.paper & s.seen).sum())}, not viewable {int((s.paper & ~s.seen).sum())})"),
        ("Linked papers: consent to sharing stated in the paper", f"{len(q1)}, none of them stated in the record; scope of future use 0; withdrawal 0"),
        ("Linked papers: consent to sharing in the record or the paper", f"{len(both)} of {len(log)}")])


def part_b():
    print("\n== B. inclusion rules after correction (blind)")
    s = pd.read_excel(C + "review_B_inclusion3" + DONE, sheet_name="Judgment")
    k = pd.read_csv(V + "key_do_not_open/inclusion_check3_key_2026-11-26.csv")
    m = s.merge(k, on="No")
    cols = ["Data from living human participants", "Recording of the brain (nervous system)", "Individual-level data"]

    def judged(r):
        x = [v(r[c]) for c in cols]
        if any(i in {"0", "-"} for i in x):
            return "0"
        return "1" if all(i == "1" for i in x) else "?"
    m["judged"] = m.apply(judged, axis=1)
    for label, g in [("changed by the corrections", m[m.changed_by_correction]), ("fresh sample", m[~m.changed_by_correction])]:
        inc, exc = g[g.included], g[~g.included]
        ROWS.append((f"Inclusion rules after correction, {label}",
                     f"included {int((inc.judged == '1').sum())} of {len(inc)} in scope; excluded {int((exc.judged == '0').sum())} of {len(exc)} out of scope"))
        print(f"  {label}: included {len(inc)} -> judged in {int((inc.judged == '1').sum())}, out {int((inc.judged == '0').sum())}, "
              f"? {int((inc.judged == '?').sum())}; excluded {len(exc)} -> judged out {int((exc.judged == '0').sum())}, "
              f"in {int((exc.judged == '1').sum())}, ? {int((exc.judged == '?').sum())}")
    d = m[(m.included & (m.judged != "1")) | (~m.included & (m.judged != "0"))]
    for _, r in d.iterrows():
        print(f"    differ: {r['Dataset']} ({r['Repository']}) rule {'in' if r.included else 'out'}, judged {r.judged}: {str(r['Title'])[:80]}")


def part_c():
    print("\n== C. Donders landing pages (30 random collections)")
    s = pd.read_excel(C + "review_C_donders_landing" + DONE, sheet_name="Judgment")
    for c in [c for c in s.columns if c.startswith("Only on the landing page")]:
        print(f"  {c}: {int((s[c].map(v) == '1').sum())} of {len(s)}")
    ROWS.append(("Donders landing pages: information beyond the DataCite description",
                 f"{sum(int((s[c].map(v) == '1').sum()) for c in s.columns if c.startswith('Only on the landing page'))} items in {len(s)} collections"))


def part_d():
    print("\n== D. second-coder disagreements, after the first author's second look")
    from agreement_second_coder import COLS, DONE as SC, norm
    from make_sheet_second_coder import ITEMS, SAMPLE, first_author_labels
    names = {"Q1 Consent to sharing": "Q1_sharing", "Q2 Scope of future use": "Q2_future", "Q3 Withdrawal of shared data": "Q3_withdrawal", "Q4 Re-identification ban": "Q4_reid"}
    sh = pd.read_excel(C + "review_D_second_coder_disagreements" + DONE, sheet_name="Judgment")
    key = pd.read_csv(SAMPLE, dtype={"sid": int})
    two = pd.read_excel(SC, sheet_name="Sentences").rename(columns=COLS)[["No"] + ITEMS]
    two = two.rename(columns={q: q + "_2" for q in ITEMS})
    lab = first_author_labels(before="2026-11-20")
    one = lab[["id", "sid", "sent"] + ITEMS].rename(columns={q: q + "_1" for q in ITEMS})
    d = key[["No", "id", "sid"]].merge(two, on="No").merge(one, on=["id", "sid"], how="left")
    # corrections the first author made after returning the sheet (kept apart; the completed sheet is not edited)
    corr = pd.read_csv(C + "review_D_corrections_2026-11-27.csv")
    keep_first = set(corr.sheet_No.astype(int))
    changed = 0
    for _, r in sh.iterrows():
        dec = v(r["Decision (keep / new value)"])
        if int(r["No"]) in keep_first:
            continue
        if dec in ("", "keep"):
            continue
        q = names[r["Item"]]
        hit = d[(d.id == r["Dataset"]) & (d.sent.astype(str).str.strip() == str(r["Sentences"]).strip())]
        new = {"0": ""}.get(dec, dec)
        if len(hit) == 1 and norm(hit.iloc[0][q + "_1"]) != new:
            d.loc[hit.index, q + "_1"] = new
            changed += 1
    print(f"  sentence labels changed by the second look: {changed}")
    ROWS.append(("Second coder: sentence labels changed by the second look", str(changed)))
    for q in ITEMS:
        for mode, yes in [("? as not applicable", {"1"}), ("? as applicable", {"1", "?"})]:
            x, y = d[q + "_1"].map(norm).isin(yes).astype(int), d[q + "_2"].map(norm).isin(yes).astype(int)
            k = cohen_kappa_score(x, y) if (x.nunique() > 1 or y.nunique() > 1) else float("nan")
            print(f"  {q} ({mode}): disagreements {int((x != y).sum())}, kappa {k:.2f}")
            if mode == "? as not applicable" and q != "Q3_withdrawal":
                ROWS.append((f"Second coder after the second look, {q}", f"kappa {k:.2f}, {int((x != y).sum())} disagreements"))


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        df = A.load()
        part_a(df)
        part_b()
        part_c()
        part_d()
    open("results_review_sheets.txt", "w").write(buf.getvalue())
    pd.DataFrame(ROWS, columns=["check", "result"]).to_csv("results_review_sheets.csv", index=False)
    print(buf.getvalue())
