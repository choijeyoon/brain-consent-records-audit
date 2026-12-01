"""Agreement between the first author and the second coder on the rare items.

Reads the completed second-coder sheet and the sample key written by make_sheet_second_coder.py, rebuilds the first
author's current sentence labels (so decisions taken after the sheet was issued are used), and reports, per item:
Cohen's kappa at the sentence level with ? counted as not applicable (main) and as applicable (sensitivity), the
two-by-two counts, and, because the sample over-represents the first author's positives, the agreement within each
stratum. Every disagreement is listed for the two coders to discuss; the discussion does not change either set of
judgments as entered.

Run from 04_analysis:
    python3 ../05_validation/scripts/agreement_second_coder.py
Outputs:
    results_second_coder_agreement.csv
    ../05_validation/generated/second_coder_disagreements_2026-11-11.csv
"""
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, ".")
sys.path.insert(0, "../05_validation/scripts")
from make_sheet_second_coder import ITEMS, SAMPLE, V, first_author_labels  # noqa: E402

# issued 11 Nov 2026 (generated/second_coder_sheet_2026-11-11.xlsx); returned by the second coder on 19 Nov 2026,
# saved under the name it was returned with
DONE = V + "completed/second_coder_sheet_2026-11-19_Completed.xlsx"
COLS = {"Q1 Consent to sharing": "Q1_sharing", "Q2 Scope of future use": "Q2_future",
        "Q3 Withdrawal of shared data": "Q3_withdrawal", "Q4 Re-identification ban": "Q4_reid"}


def ac1_pabak(x, y):
    """Gwet's AC1 and the prevalence-adjusted bias-adjusted kappa (PABAK) for two binary ratings. Both depend less
    on prevalence than Cohen's kappa, which is unstable when an item has very few positives (added 27 Nov 2026)."""
    po = float((x == y).mean())
    q = (x.mean() + y.mean()) / 2
    pe = 2 * q * (1 - q)
    return (po - pe) / (1 - pe), 2 * po - 1


def norm(v):
    s = "" if pd.isna(v) else str(v).strip()
    return {"1.0": "1", "0": "", "0.0": ""}.get(s, s)


def main():
    key = pd.read_csv(SAMPLE, dtype={"sid": int})
    two = pd.read_excel(DONE, sheet_name="Sentences").rename(columns=COLS)
    two = two[["No"] + ITEMS + ["Note"]].rename(columns={q: q + "_2" for q in ITEMS})
    one = first_author_labels(before="2026-11-20")[["id", "sid"] + ITEMS].rename(columns={q: q + "_1" for q in ITEMS})
    d = key[["No", "repo", "id", "sid", "stratum"]].merge(two, on="No").merge(one, on=["id", "sid"], how="left")
    rows, dis = [], []
    for q in ITEMS:
        a, b = d[q + "_1"].map(norm), d[q + "_2"].map(norm)
        for mode, yes in [("? as not applicable", {"1"}), ("? as applicable", {"1", "?"})]:
            x, y = a.isin(yes).astype(int), b.isin(yes).astype(int)
            k = cohen_kappa_score(x, y) if (x.nunique() > 1 or y.nunique() > 1) else float("nan")
            ac1, pabak = ac1_pabak(x, y)
            rows.append(dict(item=q, mode=mode, n=len(d), both_yes=int((x & y).sum()), first_only=int((x & ~y.astype(bool)).sum()),
                             second_only=int((~x.astype(bool) & y).sum()), both_no=int(((1 - x) & (1 - y)).sum()), kappa=round(k, 3),
                             ac1=round(ac1, 3), pabak=round(pabak, 3),
                             **{f"agree_{s}": round(float((x[d.stratum == s] == y[d.stratum == s]).mean()), 3)
                                for s in sorted(d.stratum.unique())}))
        for _, r in d[a != b].iterrows():
            dis.append(dict(No=r.No, repo=r.repo, id=r.id, sid=r.sid, item=q, first=norm(r[q + "_1"]), second=norm(r[q + "_2"]),
                            note=r.Note))
    res = pd.DataFrame(rows)
    res.to_csv("results_second_coder_agreement.csv", index=False)
    pd.DataFrame(dis).to_csv(V + "generated/second_coder_disagreements_2026-11-11.csv", index=False)
    print(res.to_string(index=False))
    print(len(dis), "disagreements ->", V + "generated/second_coder_disagreements_2026-11-11.csv")


if __name__ == "__main__":
    main()
