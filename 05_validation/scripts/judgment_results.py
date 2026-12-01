"""Results of the four judgment sheets returned by the first author (re-judged 25 Nov 2026).

  codebook check   decisions on the flags of flag_codebook.py, and what they do to the machine-learning check
  inclusion check  the first author's judgment against the inclusion rule (answer key, opened after judging)
  outside the net  sentences outside the candidate net judged positive (misses of the net)
  HCP              datasets judged to share data derived from the Human Connectome Project

Nothing here changes a final label. Changes reach the labels only through judgment_revisions and
manual_adjudication.py, after the first author has decided them.

Run from 04_analysis:
    python3 ../05_validation/scripts/judgment_results.py
Outputs: results_codebook_decisions.csv, results_inclusion_check.csv, results_outside_net.csv (in 04_analysis/)
"""
import sys

import pandas as pd

sys.path.insert(0, ".")
V = "../05_validation/"
C = V + "completed/"
DATE = "2026-11-25"


def v(x):
    s = "" if pd.isna(x) else str(x).strip()
    return {"1.0": "1", "0.0": "0"}.get(s, s)


def codebook():
    d = pd.read_excel(C + f"codebook_flags_sheet_2026-11-06_completed_{DATE}.xlsx", sheet_name="Judgment")
    d["decision"] = d["Decision (keep / new value)"].map(v)
    d["entered"] = d["Value as entered"].map(v)
    d["final"] = [e if dec == "keep" else dec for e, dec in zip(d.entered, d.decision)]
    d[["Sheet", "Row number", "Dataset", "Cell", "entered", "decision", "final", "Reason"]].to_csv("results_codebook_decisions.csv", index=False)
    print("== codebook check:", len(d), "flags;", int((d.decision != "keep").sum()), "changed")
    print(d.groupby(["Sheet", "Cell", "decision"]).size().to_string())
    # machine-learning check: current final labels with these decisions applied
    ml = pd.read_csv(V + "generated/final_labels_ml_2026-11-06.csv", dtype=str, keep_default_na=False)
    for _, r in d[(d["Sheet"] == "Machine learning") & (d.decision != "keep")].iterrows():
        ml.loc[ml.No == str(r["Row number"]), r["Cell"]] = r.decision
    rows = []
    for name, g in [("flagged", ml[ml.flag == "True"]), ("not flagged", ml[ml.flag != "True"])]:
        rows.append(dict(screen=name, n=len(g), **{f"{c} {x}": int((g[c] == x).sum())
                                                   for c in ["A Dataset analysed", "B Narrow definition", "B Wide definition"] for x in ["1", "?"]}))
    print(pd.DataFrame(rows).to_string(index=False))


def inclusion():
    s = pd.read_excel(C + f"inclusion_check_sheet_2026-11-06_completed_{DATE}.xlsx", sheet_name="Judgment")
    k = pd.read_csv(V + "key_do_not_open/inclusion_check_key_2026-11-06.csv")
    m = s.merge(k[["No", "included"]], on="No")
    m["judged"] = m["Data from living human participants"].map(v)
    rows = []
    for repo, g in m.groupby("Repository"):
        inc, exc = g[g.included], g[~g.included]
        rows.append(dict(repo=repo,
                         included_by_rule=len(inc), included_judged_1=int((inc.judged == "1").sum()),
                         included_judged_0=int((inc.judged == "0").sum()), included_judged_q=int((inc.judged == "?").sum()),
                         excluded_by_rule=len(exc), excluded_judged_1=int((exc.judged == "1").sum()),
                         excluded_judged_0=int((exc.judged == "0").sum()), excluded_judged_q=int((exc.judged == "?").sum())))
    r = pd.DataFrame(rows)
    r.to_csv("results_inclusion_check.csv", index=False)
    print("\n== inclusion check (rule against first author)")
    print(r.to_string(index=False))
    m[(m.included & (m.judged != "1")) | (~m.included & (m.judged != "0"))][
        ["No", "Repository", "Dataset", "included", "judged", "Note"]].to_csv(V + "generated/inclusion_disagreements.csv", index=False)


def inclusion2():
    """Validation of the revised rules (scope of 25 Nov 2026) on the fresh sample of 160 datasets.

    A dataset is judged in scope when all three columns are 1; it is judged out of scope when any column is 0 (or '-',
    which marks the two later columns when the first is 0); otherwise (a '?' and no 0) it is counted as undecided."""
    s = pd.read_excel(C + "inclusion_check2_sheet_2026-11-25_completed_2026-11-25.xlsx", sheet_name="Judgment")
    k = pd.read_csv(V + "key_do_not_open/inclusion_check2_key_2026-11-25.csv")
    m = s.merge(k, on="No")
    cols = {"live": "Data from living human participants", "brain": "Recording of the brain (nervous system)", "individual": "Individual-level data"}
    for c, h in cols.items():
        m["j_" + c] = m[h].map(v)

    def judged(r):
        x = [r["j_" + c] for c in cols]
        if any(i in {"0", "-"} for i in x):
            return "0"
        return "1" if all(i == "1" for i in x) else "?"
    m["judged_first"] = m.apply(judged, axis=1)
    # second look at the disagreements (first author, after the rules' decisions were shown)
    rc = pd.read_excel(C + "inclusion_check2_recheck_sheet_2026-11-25_completed_2026-11-25.xlsx", sheet_name="Second look")
    for c, h in zip(cols, ["Second look: living human participants", "Second look: brain recording", "Second look: individual-level"]):
        new = dict(zip(rc.No, rc[h].map(v)))
        m["j_" + c] = [new.get(n, x) for n, x in zip(m.No, m["j_" + c])]
    m["judged"] = m.apply(judged, axis=1)
    print("first judgment, before the second look:")
    print(pd.crosstab(m.included, m.judged_first))
    rows = []
    for which, col in [("first judgment", "judged_first"), ("after second look", "judged")]:
        for repo, g in list(m.groupby("Repository")) + [("all", m)]:
            inc, exc = g[g.included], g[~g.included]
            rows.append(dict(judgment=which, repo=repo,
                             included_by_rule=len(inc), included_judged_1=int((inc[col] == "1").sum()),
                             included_judged_0=int((inc[col] == "0").sum()), included_judged_q=int((inc[col] == "?").sum()),
                             excluded_by_rule=len(exc), excluded_judged_1=int((exc[col] == "1").sum()),
                             excluded_judged_0=int((exc[col] == "0").sum()), excluded_judged_q=int((exc[col] == "?").sum())))
    r = pd.DataFrame(rows)
    r.to_csv("results_inclusion_check2.csv", index=False)
    r = r[r.judgment == "after second look"]
    print("\n== inclusion check 2 (revised rules against first author)")
    print(r.to_string(index=False))
    # column by column, on the datasets where the first author judged the column (not '-')
    for c in cols:
        g = m[m["j_" + c] != "-"]
        t = pd.crosstab(g[c].astype(bool), g["j_" + c])
        print(f"\n{c} (rule rows, first author columns)\n{t}")
    m[(m.included & (m.judged != "1")) | (~m.included & (m.judged != "0"))][
        ["No", "Repository", "Dataset", "included", "live", "brain", "individual", "j_live", "j_brain", "j_individual", "Note"]
    ].to_csv(V + "generated/inclusion2_disagreements.csv", index=False)


def outside_net():
    from manual_adjudication import CONSENT_SHARING, FUTURE_SCOPE, REID_TEXT, WITHDRAWAL, flat
    s = pd.read_excel(C + f"outside_net_sheet_2026-11-06_completed_{DATE}.xlsx", sheet_name="Sentences")
    have = {"Q1 Consent to sharing": set(flat(CONSENT_SHARING)), "Q2 Scope of future use": set(flat(FUTURE_SCOPE)),
            "Q3 Withdrawal of shared data": set(flat(WITHDRAWAL)), "Q4 Re-identification ban": set(flat(REID_TEXT))}
    # ds002550 was labelled positive because of this check (25 Nov 2026); "already positive" means positive from the
    # net, so labels added from this check are left out of the comparison (30 Nov 2026)
    added_here = {"Q1 Consent to sharing": {"ds002550"}}
    rows = []
    for q, ids in have.items():
        for _, r in s[s[q].notna()].iterrows():
            rows.append(dict(item=q, value=v(r[q]), repo=r["Repository"], id=r["Dataset"],
                             already_positive=r["Dataset"] in ids - added_here.get(q, set()), sentence=str(r["Sentences"])[:300], note=r["Note"]))
    r = pd.DataFrame(rows)
    r.to_csv("results_outside_net.csv", index=False)
    print("\n== outside the net:", len(s), "sentences judged")
    print(r[["item", "value", "repo", "id", "already_positive"]].to_string(index=False) if len(r) else "no positive")


def hcp():
    import subprocess
    print("\n== HCP")
    subprocess.run([sys.executable, V + "scripts/make_sheet_hcp.py", "--count"], check=True)


if __name__ == "__main__":
    codebook()
    inclusion()
    outside_net()
    hcp()
