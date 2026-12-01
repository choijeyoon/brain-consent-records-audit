"""Every count in the manuscript text that is not printed by analysis.py or field_effect.py.

Run from 04_analysis after code_items.py, final_labels.py, analysis.py and field_effect.py:
    python3 manuscript_numbers.py
Output: printed, and results_manuscript_numbers.txt
"""
import csv
import io
import re
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, ".")
sys.path.insert(0, "../05_validation/scripts")
import analysis as A  # noqa: E402

csv.field_size_limit(10 ** 9)
V = "../05_validation/"


def upper(n):
    return 100 * proportion_confint(0, n, method="wilson")[1]


def main():
    df = A.load()
    ids = set(df.id)
    n = len(df)
    print("== corpus", n, df.repo.value_counts().reindex(A.REPOS).to_dict())
    print("upper 95% bound for 0 of", n, f"{upper(n):.2f}%")

    print("\n== licences")
    on = df[df.repo == "OpenNeuro"]
    pd_ = on.access_model == "open, public domain"
    empty = on.licence.isna() | (on.licence.astype(str).str.strip() == "")
    print("OpenNeuro public domain", int(pd_.sum()), "of", len(on), "; empty licence", int((pd_ & empty).sum()),
          "; named", int((pd_ & ~empty).sum()))
    for repo in ["DANDI", "EBRAINS", "Donders"]:
        print(repo, df[df.repo == repo].access_model.value_counts().to_dict())
    print("Donders licences", df[df.repo == "Donders"].licence.value_counts().to_dict())

    # Ethics approval documented in the text only, where every sentence that the ethics rule counts names the
    # Declaration of Helsinki: an upper bound on records that rest on a mention of the Declaration alone (30 Nov 2026)
    from code_items import RULES
    from extract_candidates import sentences2
    eth = re.compile(RULES["ethics"], re.I)
    hel = []
    for r in df[df.ethics_doc.astype(bool) & ~df.ethics_field.astype(bool)].itertuples():
        ss = [x for x in sentences2(str(r.text)) if eth.search(x)]
        if ss and all("helsinki" in x.lower() for x in ss):
            hel.append(r.repo)
    print("\n== ethics approval documented:", int(df.ethics_doc.sum()), "; in the field", int(df.ethics_field.astype(bool).sum()),
          "; every counted sentence names Helsinki (upper bound of Helsinki-only):", len(hel), pd.Series(hel).value_counts().to_dict())

    # Datasets used to pre-train models of brain dynamics in Thomas, Re & Poldrack (arXiv 2206.11417v3, Table A1 and
    # Appendix A.1: "publicly available (under a Creative Commons CC0 license) through OpenNeuro.org"), read on
    # 1 Dec 2026. The authors state that the data were "collected and shared with human consent".
    THOMAS = """ds000003 ds000009 ds000030 ds000113 ds000140 ds000157 ds000212 ds000224 ds001132 ds001145 ds001499
                ds001612 ds001715 ds001734 ds001882 ds001883 ds001921 ds001923 ds002306 ds002345 ds002685 ds002785
                ds002790 ds002841 ds002995 ds003085 ds003089 ds003148 ds003242 ds003338 ds003340 ds003342 ds003521
                ds003524""".split()
    t = df[df.id.isin(THOMAS)]
    print("\n== Thomas et al. pre-training datasets:", len(THOMAS), "; in the corpus", len(t),
          "; consent to sharing", int(t.text_consent_sharing.sum()), "; incl. ?", int(t.text_consent_sharing_incl_uncertain.sum()),
          "; scope of future use", int(t.text_future_scope.sum()), "; withdrawal", int(t.text_withdrawal.sum()),
          "; consent mentioned", int(t.text_consent_any.astype(bool).sum()), "; public domain",
          int((t.access_model == "open, public domain").sum()))

    print("\n== record length (characters), median")
    print(df.groupby("repo").text_chars.median().reindex(A.REPOS).to_dict())

    # Ordinary (unpenalised) logistic model, kept for comparison only: DANDI has no positive record, so this model is
    # quasi-separated. The paper reports the Firth model of review_analyses.py part 1 and supp_tables.py S5 (30 Nov 2026).
    print("\n== consent to sharing given length: ORDINARY logistic model, for comparison only (not reported; the paper uses Firth)")
    d = df.assign(y=df.text_consent_sharing.astype(int))
    m = smf.logit("y ~ C(repo, Treatment('OpenNeuro')) + log_chars", data=d).fit(disp=0, method="bfgs", maxiter=500)
    ci = m.conf_int()
    for t in m.params.index:
        if "repo" in t:
            print(f"  {t}: OR {np.exp(m.params[t]):.2f} ({np.exp(ci.loc[t, 0]):.2f}-{np.exp(ci.loc[t, 1]):.2f})")
    d2 = d[d.repo != "DANDI"]
    full = smf.logit("y ~ C(repo, Treatment('OpenNeuro')) + log_chars", data=d2).fit(disp=0, method="bfgs", maxiter=500)
    base = smf.logit("y ~ log_chars", data=d2).fit(disp=0, method="bfgs", maxiter=500)
    print("  without DANDI: LR p", f"{stats.chi2.sf(2 * (full.llf - base.llf), full.df_model - base.df_model):.4f}")
    print("  positives:", int(d.y.sum()), d[d.y == 1].repo.value_counts().to_dict())
    print("  incl. ?:", int(df.text_consent_sharing_incl_uncertain.sum()))
    print("  withheld type:", int(df.partial_withheld.sum()) if "partial_withheld" in df else "see analysis.py layers")

    print("\n== EBRAINS agreement by access level")
    eb = df[df.repo == "EBRAINS"]
    print(pd.crosstab(eb.access, eb.terms_reid_ban > 0).to_string())

    print("\n== HCP")
    hcp = re.compile(r"human connectome project|\bHCP\b|connectomedb|humanconnectome", re.I)
    terms = re.compile(r"data use terms|open access data use|humanconnectome\.org/.{0,80}(terms|data-use)|hcp (data use|terms)", re.I)
    named = df[df.text.astype(str).str.contains(hcp)]
    print("records naming HCP", len(named), "; referring to its terms", int(named.text.astype(str).str.contains(terms).sum()))
    s = pd.read_excel(V + "completed/hcp_sheet_2026-11-06_completed_2026-11-25.xlsx", sheet_name="Judgment")
    y = s[s["Shared data derived from HCP data (1/0/?)"].astype(str).str.strip().isin(["1", "1.0"])]
    y = y[y["Dataset"].isin(ids)]
    print("derived", len(y), y["Repository"].value_counts().to_dict(), "; refer to terms", int(y["Mentions the HCP terms (rule)"].sum()))

    print("\n== country of origin (OpenNeuro)")
    c = pd.read_csv("coded_with_country.csv", keep_default_na=False)
    c = c[c.id.isin(ids) & (c.repo == "OpenNeuro")]
    grp = np.where(c.country_final.isin(A.EU), "EU/EEA", np.where(c.country_final == "US", "US",
                                                                    np.where(c.country_final == "", "unresolved", "other")))
    c = c.assign(grp=grp)
    print(c.grp.value_counts().to_dict(), "resolved", int((c.grp != "unresolved").sum()), "of", len(c))
    c["eth"] = c.ethics_doc.astype(str) == "True"
    print("ethics documented %", c.groupby("grp").eth.mean().mul(100).round(0).to_dict())
    print("EU/EEA created 2020 or later", int(((c.grp == "EU/EEA") & (c.year.astype(int) >= 2020)).sum()))
    both = c[(c.country != "") & (c.country_paper != "")]
    eu = lambda x: x.isin(A.EU)  # noqa: E731
    print("both routes", len(both), "; same country", f"{100 * (both.country == both.country_paper).mean():.0f}%",
          "; same EU/EEA status", f"{100 * (eu(both.country) == eu(both.country_paper)).mean():.0f}%")
    print("country source", c.country_source.value_counts().to_dict())

    print("\n== reuse (datasets in the corpus)")
    r = pd.read_csv("reuse_mentions_coded.csv", keep_default_na=False)
    r = r[r.accession.isin(ids)]
    p = r.drop_duplicates("paper")
    p = p[p.year.astype(str).str.isdigit()].assign(year=lambda x: x.year.astype(int))
    print("papers", r.paper.nunique(), "; datasets named", r.accession.nunique())
    yr = p[p.year >= 2019].groupby("year").ai.agg(lambda s: (s.astype(str) == "True").sum()).to_frame("ml")
    yr["n"] = p[p.year >= 2019].groupby("year").size()
    yr["pct"] = (100 * yr.ml / yr.n).round(0)
    print(yr.to_string())
    mc = pd.read_csv("results_ml_check.csv").set_index("screen")
    ppv = mc.loc["flagged", "narrow_yes"] / mc.loc["flagged", "n"]
    fnr = mc.loc["not flagged", "narrow_yes"] / mc.loc["not flagged", "n"]
    lo, hi = proportion_confint(mc.loc["not flagged", "narrow_yes"], mc.loc["not flagged", "n"], method="wilson")
    print(f"screen check: flagged {ppv:.3f} used a learned model, unflagged {fnr:.3f} ({100 * lo:.0f}-{100 * hi:.0f}%)")
    yr["corrected_pct"] = (100 * (yr.ml / yr.n * ppv + (1 - yr.ml / yr.n) * fnr)).round(0)
    print(yr[["corrected_pct"]].T.to_string())
    print("papers before 2024", int((p.year < 2024).sum()))
    cs = set(df[df.text_consent_sharing].id)
    print("datasets named that state consent to sharing", len(set(r.accession) & cs), "of", r.accession.nunique())
    ml = r[r.ai.astype(str) == "True"]
    print("datasets named in ML papers", ml.accession.nunique(), "; of these stating consent", len(set(ml.accession) & cs))
    k = pd.read_csv(V + "generated/final_labels_ml_2026-11-06.csv", dtype=str, keep_default_na=False)
    print("ML check papers whose dataset is in the corpus", int(k["Dataset"].isin(ids).sum()) if "Dataset" in k else k.columns.tolist())

    print("\n== candidates and outside-net check (corpus)")
    cand = pd.read_csv("candidates_v2.csv")
    print("candidate sentences", len(cand), "datasets", cand.id.nunique())
    o = pd.read_csv(V + "generated/outside_net_sentences_2026-11-06.csv")
    oi = o[o.id.isin(ids)] if "id" in o else o
    print("outside-net sentences", len(o), "->in corpus", len(oi), "datasets", oi.id.nunique() if "id" in oi else "")
    rn = pd.read_csv("results_outside_net.csv")
    print(rn[rn.id.isin(ids)][["item", "value", "repo", "id", "already_positive"]].to_string(index=False))

    print("\n== frequent-item validation sample in the corpus")
    vs = pd.read_csv("validation_sheet.csv") if True else None
    idc = [c for c in vs.columns if c in ("id", "dataset", "accession")]
    if idc:
        print("validation sheet rows", len(vs), "; in corpus", int(vs[idc[0]].isin(ids).sum()))


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    open("results_manuscript_numbers.txt", "w").write(buf.getvalue())
    print(buf.getvalue())
