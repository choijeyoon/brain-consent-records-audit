"""Analyses added in answer to the internal review of draft 6 (26 Nov 2026).

1. Consent to sharing across repositories given record length, with Firth's penalised likelihood, because DANDI has
   no positive record and the ordinary logistic model is quasi-separated there.
2. Clustering of the consent-to-sharing positives by depositor: distinct senior (last) authors in OpenNeuro.
3. Country of origin without the funding route (the funder's country is not where data were collected).
4. Corrected machine-learning share with a bootstrap interval that carries the uncertainty of the 60-paper check.
5. The field analysis between the two dated events: datasets created before the BIDS release, between the BIDS
   release and the OpenNeuro page entry, and after the entry, in windows of equal length.
6. Agreement with the second coder at the dataset level.
7. EBRAINS data descriptors retrieved for the datasets in the corpus.

Run from 04_analysis after analysis.py, field_effect.py, final_labels.py and agreement_second_coder.py:
    python3 review_analyses.py
Output: printed, and results_review_analyses.txt
"""
import io
import json
import os
import sys
import warnings
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
sys.path.insert(0, "../05_validation/scripts")
import analysis as A  # noqa: E402

V = "../05_validation/"


from analysis import firth  # noqa: E402


def design(d, repos):
    cols = [np.ones(len(d)), d.log_chars.values] + [(d.repo == r).astype(float).values for r in repos[1:]]
    return np.column_stack(cols)


def part1(df):
    print("== 1. consent to sharing by repository given length (Firth)")
    for label, d, repos in [("all four", df, A.REPOS), ("without DANDI", df[df.repo != "DANDI"], ["OpenNeuro", "EBRAINS", "Donders"])]:
        y = d.text_consent_sharing.astype(float).values
        bf, se, llf = firth(design(d, repos), y)
        _, _, llr = firth(design(d, repos[:1]), y)
        lr = 2 * (llf - llr)
        p = stats.chi2.sf(lr, len(repos) - 1)
        print(f"  {label}: penalised LR {lr:.2f}, df {len(repos) - 1}, p = {p:.4f}")
        for k, r in enumerate(repos[1:]):
            j = 2 + k
            lo, hi = A.firth_profile_ci(design(d, repos), y, j)
            print(f"    {r} vs OpenNeuro: OR {np.exp(bf[j]):.2f}, profile penalised likelihood CI "
                  f"({np.exp(lo):.2f}-{np.exp(hi):.2f}); Wald ({np.exp(bf[j] - 1.96 * se[j]):.2f}-{np.exp(bf[j] + 1.96 * se[j]):.2f})")


def part2(df):
    print("\n== 2. consent-to-sharing positives by depositor")
    pos = df[df.text_consent_sharing]
    print("  positives", len(pos), pos.repo.value_counts().to_dict())
    recs = {r["id"]: r for r in json.load(open("raw/openneuro.json"))["records"]}
    last, first = [], []
    for i in pos[pos.repo == "OpenNeuro"].id:
        au = ((recs[i].get("latestSnapshot") or {}).get("description") or {}).get("Authors") or []
        au = [str(a).strip() for a in au if str(a).strip()]
        # surname parser shared with field_effect_sensitivity.py (30 Nov 2026; the last word gave initials)
        from field_effect_sensitivity import last_author
        last.append(last_author(au, i))
        first.append(last_author(au[:1], i))
    s = pd.Series(last)
    print(f"  OpenNeuro {len(last)} positives: {s.nunique()} distinct last authors (surname); largest groups",
          s.value_counts().head(5).to_dict())
    print("  datasets without an author list:", sum(x.startswith("(none") for x in last))


def part3(df):
    print("\n== 3. country of origin without the funding route")
    c = pd.read_csv("coded_with_country.csv", keep_default_na=False)
    on = df[df.repo == "OpenNeuro"].merge(c[["repo", "id", "country_final", "country_source"]], on=["repo", "id"], how="left")
    on["pd"] = on.access_model == "open, public domain"
    for label, d in [("all routes", on), ("without funding", on[on.country_source != "funding"])]:
        eu = d[d.country_final.isin(A.EU)]
        us = d[d.country_final == "US"]
        print(f"  {label}: EU/EEA {len(eu)}, US {len(us)}")
        from statsmodels.stats.multitest import multipletests
        rows = []
        for it in list(A.ITEMS) + ["pd"]:
            a, b = int(eu[it].sum()), int(us[it].sum())
            o, p = stats.fisher_exact([[a, len(eu) - a], [b, len(us) - b]])
            rows.append((it, a, b, o, p))
        # items with no positive record in either group are left out of the family (27 Nov 2026)
        fam = [i for i, r in enumerate(rows[:-1]) if r[1] + r[2] > 0]
        qv = multipletests([rows[i][4] for i in fam], method="fdr_bh")[1]
        qmap = dict(zip(fam, qv))
        q = [qmap.get(i, np.nan) for i in range(len(rows) - 1)]
        for (it, a, b, o, p), qq in zip(rows, list(q) + [np.nan]):
            print(f"    {it}: {a}/{len(eu)} vs {b}/{len(us)}, OR {o:.2f}, p = {p:.3f}, q = {qq:.3f}")
    print("  EU/EEA list:", " ".join(sorted(A.EU)), "(United Kingdom and Switzerland not included)")


def part4(df):
    print("\n== 4. corrected machine-learning share, bootstrap over the 60-paper check")
    mc = pd.read_csv("results_ml_check.csv").set_index("screen")
    kf, nf = int(mc.loc["flagged", "narrow_yes"]), int(mc.loc["flagged", "n"])
    ku, nu = int(mc.loc["not flagged", "narrow_yes"]), int(mc.loc["not flagged", "n"])
    r = pd.read_csv("reuse_mentions_coded.csv", keep_default_na=False)
    r = r[r.accession.isin(set(df.id))].drop_duplicates("paper")
    r = r[r.year.astype(str).str.isdigit()].assign(year=lambda x: x.year.astype(int))
    rng = np.random.default_rng(20261126)
    for yr in [2019, 2026]:
        g = r[r.year == yr]
        n, k = len(g), int((g.ai.astype(str) == "True").sum())
        sims = []
        for _ in range(10000):
            s = rng.binomial(n, k / n) / n
            sims.append(s * rng.binomial(nf, kf / nf) / nf + (1 - s) * rng.binomial(nu, ku / nu) / nu)
        est = k / n * kf / nf + (1 - k / n) * ku / nu
        lo, hi = np.percentile(sims, [2.5, 97.5])
        print(f"  {yr}: screen {k}/{n}; corrected {100 * est:.0f}% (95% interval {100 * lo:.0f}-{100 * hi:.0f}%)")
    # Pooled over all years (30 Nov 2026): the two rates come from 60 papers pooled across years, so the corrected
    # share is reported for all papers together; per-year corrected shares assume the rates are constant over time.
    n, k = len(r), int((r.ai.astype(str) == "True").sum())
    sims = []
    for _ in range(10000):
        s_ = rng.binomial(n, k / n) / n
        sims.append(s_ * rng.binomial(nf, kf / nf) / nf + (1 - s_) * rng.binomial(nu, ku / nu) / nu)
    est = k / n * kf / nf + (1 - k / n) * ku / nu
    lo, hi = np.percentile(sims, [2.5, 97.5])
    print(f"  all years: screen {k}/{n} ({100 * k / n:.0f}%); corrected {100 * est:.0f}% (95% interval {100 * lo:.0f}-{100 * hi:.0f}%)")
    k = pd.read_csv(V + "generated/final_labels_ml_2026-11-06.csv", dtype=str, keep_default_na=False)
    print("  checked papers whose dataset is in the corpus:", int(k["Dataset"].isin(set(df.id)).sum()), "of", len(k))


def part5():
    print("\n== 5. ethics field between the two dated events (OpenNeuro)")
    import field_effect as FE
    d = FE.table()
    bids, page = pd.Timestamp("2020-04-14"), pd.Timestamp("2020-11-17")
    span = page - bids  # 217 days
    wins = [("before BIDS release", bids - span, bids), ("BIDS release to page entry", bids, page),
            ("after page entry", page, page + span)]
    for label, a, b in wins:
        g = d[(d.created >= a) & (d.created < b)]
        for col in ["ethics_field", "funding_field"]:
            k, n = int(g[col].sum()), len(g)
            lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
            print(f"  {label} ({a.date()} to {(b - pd.Timedelta(days=1)).date()}): {col} {k}/{n} "
                  f"({100 * k / n:.1f}%, {100 * lo:.1f}-{100 * hi:.1f})")
    g = d[(d.created >= bids) & (d.created < page)]
    edited = g[g.ethics_field & (g.snapshot >= page)]
    print("  of the filled fields between the two dates, latest snapshot after the page entry:", len(edited))


def part6():
    print("\n== 6. agreement with the second coder at the dataset level")
    from agreement_second_coder import COLS, DONE, norm
    from make_sheet_second_coder import ITEMS, SAMPLE, first_author_labels
    key = pd.read_csv(SAMPLE, dtype={"sid": int})
    two = pd.read_excel(DONE, sheet_name="Sentences").rename(columns=COLS)[["No"] + ITEMS]
    two = two.rename(columns={q: q + "_2" for q in ITEMS})
    one = first_author_labels(before="2026-11-20")[["id", "sid"] + ITEMS].rename(columns={q: q + "_1" for q in ITEMS})
    d_all = key[["No", "id", "sid"]].merge(two, on="No").merge(one, on=["id", "sid"], how="left")
    corpus = set(A.load().id)
    from agreement_second_coder import ac1_pabak
    # The manuscript reports the corpus datasets (30 Nov 2026), so that the kappa, the positive specific agreement and
    # the counts under each coder's labels share one denominator; the whole sample is kept for comparison.
    for label, d in [("datasets of the sample in the corpus", d_all[d_all.id.isin(corpus)]),
                     ("all datasets in the sample", d_all)]:
        print(f"  {label}: {d.id.nunique()}")
        for q in ITEMS:
            for mode, yes in [("? as not applicable", {"1"}), ("? as applicable", {"1", "?"})]:
                g = d.assign(a=d[q + "_1"].map(norm).isin(yes), b=d[q + "_2"].map(norm).isin(yes)).groupby("id")[["a", "b"]].max()
                x, y = g.a.astype(int), g.b.astype(int)
                k = cohen_kappa_score(x, y) if (x.nunique() > 1 or y.nunique() > 1) else float("nan")
                ac1, pabak = ac1_pabak(x, y)
                print(f"    {q} ({mode}): both {int((x & y).sum())}, first only {int((x & (1 - y)).sum())}, "
                      f"second only {int(((1 - x) & y).sum())}, kappa {k:.2f}, AC1 {ac1:.2f}, PABAK {pabak:.2f}")


def part7(df):
    print("\n== 7. EBRAINS data descriptors")
    eb = df[df.repo == "EBRAINS"]
    raw = json.load(open("raw/ebrains_slim.json"))
    recs = {r["id"]: r for r in (raw["records"] if isinstance(raw, dict) else raw)}
    has_link = [i for i in eb.id if (recs.get(i, {}).get("fields") or {}).get("dataDescriptor")]
    got = [i for i in has_link if os.path.exists(f"raw/ebrains_dd/{i}.txt")]
    print(f"  EBRAINS datasets {len(eb)}; with a data descriptor listed {len(has_link)}; text retrieved {len(got)}")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        df = A.load()
        part1(df)
        part2(df)
        part3(df)
        part4(df)
        part5()
        part6()
        part7(df)
    open("results_review_analyses.txt", "w").write(buf.getvalue())
    print(buf.getvalue())
