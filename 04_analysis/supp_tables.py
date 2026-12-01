"""Supplementary Tables S1 to S5, written as LaTeX bodies to ../01_manuscript/latex/tables/ (supp_s*.tex).

S1  inclusion flow by repository (code_items.py columns live, brain, individual)
S2  OpenNeuro datasets from EU/EEA and US institutions (results_openneuro_eu_vs_us.csv)
S3  recording by half-year of creation and the segmented regression (results_field_trend.csv, results_field_effect.csv)
S4  validation: inclusion rules, item rules against final labels, frequent-item rules, second coder,
    the check outside the net, and the revisions to the judgments as entered
S5  consent to sharing by repository given record length: odds ratios from the Firth logistic model with profile
    penalised likelihood intervals (added 27 Nov 2026), and Bonferroni-adjusted intervals for the three post hoc
    contrasts (30 Nov 2026)

Run from 04_analysis after analysis.py, field_effect.py, final_labels.py and judgment_results.py:
    python3 supp_tables.py
"""
import csv

import numpy as np
import pandas as pd

import analysis as A
from tables import TEX, tex

csv.field_size_limit(10 ** 9)
V = "../05_validation/"
REPOS = A.REPOS


def n(x):
    return f"{int(x):,}"


def s1():
    c = pd.read_csv("coded.csv", usecols=["repo", "id", "live", "brain", "individual"])
    for k in ["live", "brain", "individual"]:
        c[k] = c[k].astype(str) == "True"
    rows = []
    steps = [("Records retrieved", lambda d: d),
             ("Not data from living human participants", lambda d: d[~d.live]),
             ("Living human participants, no recording of the brain", lambda d: d[d.live & ~d.brain]),
             ("Recording of the brain, group-level map only", lambda d: d[d.live & d.brain & ~d.individual]),
             ("Included", lambda d: d[d.live & d.brain & d.individual])]
    for label, f in steps:
        rows.append([label] + [n(len(f(c[c.repo == r]))) for r in REPOS] + [n(len(f(c)))])
    df = pd.DataFrame(rows, columns=["Step"] + REPOS + ["All"])
    open(TEX + "supp_s1.tex", "w").write(tex(df, r">{\raggedright\arraybackslash}Xrrrrr"))
    return df


def s2():
    r = pd.read_csv("results_openneuro_eu_vs_us.csv")

    def ci(x):
        if pd.isna(x.OR):
            return "not estimable"
        if 0 in (x.eu_k, x.us_k, x.eu_n - x.eu_k, x.us_n - x.us_k):  # same 0.5 correction for point and interval
            a, b, c, d = x.eu_k + .5, x.eu_n - x.eu_k + .5, x.us_k + .5, x.us_n - x.us_k + .5
            return f"{(a * d) / (b * c):.2f} ({x.OR_lo:.2f}–{x.OR_hi:.2f})*"
        return f"{x.OR:.2f} ({x.OR_lo:.2f}–{x.OR_hi:.2f})"
    df = pd.DataFrame({
        "Item": r["item"],
        "EU/EEA": [f"{int(k)} of {int(m)} ({p:.1f}%)" for k, m, p in zip(r.eu_k, r.eu_n, r.eu_pct)],
        "United States": [f"{int(k)} of {int(m)} ({p:.1f}%)" for k, m, p in zip(r.us_k, r.us_n, r.us_pct)],
        "Odds ratio (95% CI)": [ci(x) for x in r.itertuples()],
        "p": [f"{p:.3f}" for p in r.p],
        "q": ["" if pd.isna(q) else f"{q:.3f}" for q in r.q]})
    open(TEX + "supp_s2.tex", "w").write(tex(df, r">{\raggedright\arraybackslash}Xlllll"))
    return df


def s3():
    t = pd.read_csv("results_field_trend.csv")
    a = pd.DataFrame({"Half-year": t.half, "Datasets": t.n.map(n),
                      "Ethics field (%)": t.ethics_field.map("{:.1f}".format),
                      "Funding field (%)": t.funding_field.map("{:.1f}".format),
                      "Ethics in free text only (%)": t.ethics_text_only.map("{:.1f}".format),
                      "Consent to sharing (%)": t.consent_sharing.map("{:.1f}".format)})
    open(TEX + "supp_s3a.tex", "w").write(tex(a, r"l*{5}{>{\raggedleft\arraybackslash}X}"))
    e = pd.read_csv("results_field_effect.csv")
    names = {"ethics_field": "Ethics field", "funding_field": "Funding field", "ethics_text_only": "Ethics in free text only",
             "consent_sharing": "Consent to sharing", "ethics vs funding": "Ethics field minus funding field"}
    brk = {"2020-11-17": "OpenNeuro page entry (17 Nov 2020)", "2020-04-14": "BIDS v1.3.0 (14 Apr 2020)"}
    b = pd.DataFrame({"Break": e.break_date.map(brk), "Outcome": e.outcome.map(names),
                      "Term": e.term.str.replace(", ethics minus funding", "", regex=False),
                      "Odds ratio (95% CI)": [f"{o:.2f} ({lo:.2f}–{hi:.2f})" for o, lo, hi in zip(e.OR, e.lo, e.hi)],
                      "p": e.p.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")})
    open(TEX + "supp_s3b.tex", "w").write(tex(b, r">{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}Xlll", group_col=0))

    # (c) sensitivity of the level change at the OpenNeuro date (field_effect_sensitivity.py, 27 Nov 2026)
    sv = pd.read_csv("results_field_effect_sensitivity.csv")
    # every model of field_effect_sensitivity.py that estimates the level change at the OpenNeuro date (30 Nov 2026,
    # after review: M1, M1b, M3c and M4d were missing)
    keep = ["M0 main (latest snapshot)", "M1 first snapshot", "M1b first snapshot, time = first snapshot date",
            "M2 two breaks", "M2b two level changes, slope change at 2020-11-17 only",
            "M3 clustered by last author", "M3b one dataset per depositor (earliest)", "M3c leave one depositor out",
            "M4 adjusted (modality, country)", "M4c adjusted (modality only)",
            "M4d adjusted (modality, country without the ethics-field route)",
            "M5c first snapshot, from 2020-04-14, clustered",
            "M5d first snapshot, from 2020-04-14, flat before, clustered", "M6 local windows, latest snapshot, clustered",
            "M6 local windows, first snapshot, clustered",
            "M6b local windows, first snapshot, without the largest depositor, clustered"]
    sv = sv[sv.model.isin(keep) & sv.outcome.isin(["ethics_field", "funding_field"])
            & sv.term.str.contains("level change") & ~sv.term.str.contains("2020-04-14")
            & sv.break_date.isin(["2020-11-17", "both"])]
    fmt = lambda r: "not estimable" if pd.isna(r.OR) else f"{r.OR:.2f} ({r.lo:.2f}–{r.hi:.2f})"  # noqa: E731
    sv = sv.assign(v=sv.apply(fmt, axis=1))
    # M3c has several rows (smallest, largest, without the largest depositor): shown as the range of the estimate
    m3c = sv[sv.model == "M3c leave one depositor out"]
    rng_rows = []
    for y, g in m3c.groupby("outcome"):
        lo_, hi_ = g[g.term.str.contains("smallest")], g[g.term.str.contains("largest")]
        if len(lo_) and len(hi_):
            rng_rows.append(dict(model="M3c leave one depositor out", outcome=y,
                                 v=f"{lo_.OR.iloc[0]:.2f} to {hi_.OR.iloc[0]:.2f} (range of estimates)"))
    sv = pd.concat([sv[sv.model != "M3c leave one depositor out"], pd.DataFrame(rng_rows)])
    c = sv.pivot_table(index="model", columns="outcome", values="v", aggfunc="first")
    c = c.reindex([m for m in keep if m in c.index]).reset_index()
    c.columns = ["Model", "Ethics field", "Funding field"]
    open(TEX + "supp_s3c.tex", "w").write(tex(c, r">{\raggedright\arraybackslash}Xll"))
    return a, b


def s4():
    out = {}
    # (a) inclusion rules
    r = pd.read_csv("results_inclusion_check2.csv")
    a = pd.DataFrame({"Judgment": r.judgment.str.capitalize(), "Repository": r.repo.replace({"all": "All"}),
                      "Included by rules: in / out / undecided": [f"{x} / {y} / {z}" for x, y, z in
                                                                 zip(r.included_judged_1, r.included_judged_0, r.included_judged_q)],
                      "Excluded by rules: in / out / undecided": [f"{x} / {y} / {z}" for x, y, z in
                                                                 zip(r.excluded_judged_1, r.excluded_judged_0, r.excluded_judged_q)]})
    out["a"] = a
    open(TEX + "supp_s4a.tex", "w").write(tex(a, r"ll>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X", group_col=0))
    # (b) item rules against final labels, dataset level
    v = pd.read_csv("results_validation_rules.csv")
    lab = {"Q1_sharing": "Consent to sharing", "Q2_future": "Scope of future use", "Q3_withdrawal": "Withdrawal of shared data",
           "Q4_reid": "Re-identification ban in the record"}
    b = pd.DataFrame({"Item": v["item"].map(lab), "Final positives": v.final_pos, "Rule positives": v.rule_pos,
                      "Both": v.both, "Rule only": v.rule_only, "Final only": v.final_only,
                      "Kappa": v.kappa.map(lambda k: "" if k == 0 and True else f"{k:.2f}")})
    b.loc[v.final_pos == 0, "Kappa"] = "not defined"
    out["b"] = b
    open(TEX + "supp_s4b.tex", "w").write(tex(b, r">{\raggedright\arraybackslash}Xrrrrrr"))
    # (c) frequent-item rules (sample of 5 Nov 2026: 15 rule positives and 15 near misses per item)
    s = pd.read_excel(V + "completed/frequent_items_sheet_2026-11-05_completed.xlsx", sheet_name="Judgment")
    k = pd.read_csv(V + "key_do_not_open/frequent_items_key_2026-11-05.csv")
    m = s.merge(k[["No", "item", "rule_positive"]], on="No")
    m["j"] = m["Judgment"].map(lambda x: "blank" if pd.isna(x) else str(x).replace(".0", ""))
    ids = set(A.load().id)
    rows = []
    for item, label in [("ethics_doc", "Ethics approval documented"), ("text_consent_any", "Consent mentioned"),
                        ("text_deid", "De-identification described")]:
        g = m[m.item == item]
        pos, neg = g[g.rule_positive], g[~g.rule_positive]
        gi = g[g["Dataset"].isin(ids)]
        pi, ni = gi[gi.rule_positive], gi[~gi.rule_positive]
        rows.append([label, f"{(pos.j == '1').sum()} of {len(pos)}", f"{(neg.j == '1').sum()} of {len(neg)}",
                     f"{(g.j == '?').sum()}", f"{(pi.j == '1').sum()} of {len(pi)}", f"{(ni.j == '1').sum()} of {len(ni)}"])
    c = pd.DataFrame(rows, columns=["Item", "Rule yes, confirmed", "Near miss, reader yes", "Reader ?",
                                    "Rule yes, confirmed (in corpus)", "Near miss, reader yes (in corpus)"])
    out["c"] = c
    open(TEX + "supp_s4c.tex", "w").write(tex(c, r">{\raggedright\arraybackslash}p{3.2cm}*{5}{>{\raggedright\arraybackslash}X}"))
    # (d) second coder
    sc = pd.read_csv("results_second_coder_agreement.csv")
    labq = {"Q1_sharing": "Consent to sharing", "Q2_future": "Scope of future use", "Q3_withdrawal": "Withdrawal of shared data",
            "Q4_reid": "Re-identification ban"}
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    d = pd.DataFrame({"Item": sc["item"].map(labq), "? counted as": sc["mode"].str.replace("? as ", "", regex=False),
                      "Both yes": sc.both_yes, "First only": sc.first_only, "Second only": sc.second_only, "Both no": sc.both_no,
                      "Kappa": sc.kappa.map(lambda k: "not defined" if pd.isna(k) else f"{k:.2f}"),
                      "AC1": sc.ac1.map(lambda k: f"{k:.2f}"), "PABAK": sc.pabak.map(lambda k: f"{k:.2f}"),
                      "Agreement, marked by first author": sc["agree_marked by first author"].map(pct),
                      "Agreement, random negatives": sc.agree_negative.map(pct)})
    out["d"] = d
    open(TEX + "supp_s4d.tex", "w").write(tex(d, r">{\raggedright\arraybackslash}p{2.4cm}lrrrrlll>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X", group_col=0))
    # (e) outside the net and (f) revisions
    on = pd.read_csv("results_outside_net.csv")
    on = on[on.id.isin(ids)]
    osent = pd.read_csv(V + "generated/outside_net_sentences_2026-11-06.csv")
    e_rows = [["Sentences judged (in the corpus)", f"{osent.id.isin(ids).sum()} ({osent[osent.id.isin(ids)].id.nunique()} datasets)"]]
    for item in ["Q1 Consent to sharing", "Q2 Scope of future use", "Q3 Withdrawal of shared data", "Q4 Re-identification ban"]:
        g = on[on["item"] == item]
        name = {"Q1 Consent to sharing": "Consent to sharing", "Q2 Scope of future use": "Scope of future use", "Q3 Withdrawal of shared data": "Withdrawal of shared data",
                "Q4 Re-identification ban": "Re-identification ban"}[item]
        new = g[(g.value.astype(str) == "1") & ~g.already_positive.astype(bool)]
        e_rows.append([name, f"yes {int((g.value.astype(str) == '1').sum())} (new dataset {len(new)}"
                       + (": " + ", ".join(new.id) if len(new) else "") + f"), ? {int((g.value.astype(str) == '?').sum())}"])
    rev = pd.read_csv(V + "completed/judgment_revisions_2026-11-27.csv")
    for sheet, label in [("audit_reading_sheet_census_2026-11-06_completed.xlsx", "Revisions, sentence judgments (cells)"),
                         ("ml_check_sheet_v2_fulltext_2026-11-06_completed.xlsx", "Revisions, machine-learning check (cells)")]:
        e_rows.append([label, str(int((rev.sheet == sheet).sum()))])
    e = pd.DataFrame(e_rows, columns=["Check", "Result"])
    out["e"] = e
    open(TEX + "supp_s4e.tex", "w").write(tex(e, r">{\raggedright\arraybackslash}p{6cm}X"))
    # (f) checks added after the internal review (review_results.py)
    f = pd.read_csv("results_review_sheets.csv").rename(columns={"check": "Check", "result": "Result"})
    f["Check"] = f.Check.str.replace("Q1_sharing", "consent to sharing").str.replace("Q2_future", "scope of future use") \
        .str.replace("Q4_reid", "re-identification ban")
    out["f"] = f
    open(TEX + "supp_s4f.tex", "w").write(tex(f, r">{\raggedright\arraybackslash}p{6.5cm}X"))
    # (g) checks added after the independent review of draft 14 (review2_analyses.py, 27 Nov 2026)
    g = pd.read_csv("results_review2_summary.csv").rename(columns={"check": "Check", "result": "Result"})
    out["g"] = g
    open(TEX + "supp_s4g.tex", "w").write(tex(g, r">{\raggedright\arraybackslash}p{6.5cm}X"))
    return out


def fmt(v):
    return "<0.01" if v < 0.005 else f"{v:.2f}"


def s5():
    """Post hoc pairwise contrasts behind the overall penalised likelihood-ratio test reported in the Results."""
    from scipy import stats
    df = A.load()
    y = df.text_consent_sharing.astype(float).values
    X = np.column_stack([np.ones(len(df)), df.log_chars.values] + [(df.repo == r).astype(float).values for r in REPOS[1:]])
    b, se, ll = A.firth(X, y)
    lr = 2 * (ll - A.firth(X[:, :2], y)[2])
    rows = [dict(Repository=REPOS[0], Datasets=n((df.repo == REPOS[0]).sum()), **{"Stating consent to sharing": int(y[(df.repo == REPOS[0]).values].sum())},
                 **{"Odds ratio (95% profile interval)": "reference", "Bonferroni-adjusted profile interval (98.3%)": "", "95% Wald interval": ""})]
    for k, r in enumerate(REPOS[1:]):
        j = 2 + k
        lo, hi = A.firth_profile_ci(X, y, j)
        # Three contrasts against OpenNeuro: a Bonferroni-adjusted interval (level 1 - 0.05/3) keeps the family-wise
        # coverage at 95%. BH-FDR, used for the tests, does not give intervals, so Bonferroni is used here (30 Nov 2026).
        blo, bhi = A.firth_profile_ci(X, y, j, level=1 - 0.05 / (len(REPOS) - 1))
        rows.append({"Repository": r, "Datasets": n((df.repo == r).sum()), "Stating consent to sharing": int(y[(df.repo == r).values].sum()),
                     "Odds ratio (95% profile interval)": f"{np.exp(b[j]):.2f} ({np.exp(lo):.2f}–{np.exp(hi):.2f})",
                     "Bonferroni-adjusted profile interval (98.3%)": f"{fmt(np.exp(blo))}–{fmt(np.exp(bhi))}",
                     "95% Wald interval": f"{np.exp(b[j] - 1.96 * se[j]):.2f}–{np.exp(b[j] + 1.96 * se[j]):.2f}"})
    t = pd.DataFrame(rows)
    open(TEX + "supp_s5.tex", "w").write(tex(t, r"l>{\raggedleft\arraybackslash}p{1.5cm}>{\raggedleft\arraybackslash}p{1.9cm}"
                                                 r">{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X"))
    return t, lr, float(stats.chi2.sf(lr, len(REPOS) - 1))


if __name__ == "__main__":
    print(s1().to_string(index=False))
    print(s2().to_string(index=False))
    a, b = s3()
    print(len(a), "half-years;", len(b), "model terms")
    for k, v in s4().items():
        print(f"\nS4{k}\n", v.to_string(index=False))
    t, lr, p = s5()
    print(f"\nS5 (penalised LR {lr:.2f}, df {len(REPOS) - 1}, p = {p:.4f})\n", t.to_string(index=False))
