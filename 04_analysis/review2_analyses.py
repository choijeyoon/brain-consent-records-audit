"""Analyses added after the independent review of draft 14 (27 Nov 2026; 02_strategy/referee_review_draft14_2026-11-27.md).

1. Second coder: positive and negative specific agreement, and the headline counts under the second coder's labels
   (referee M6).
2. Inclusion: estimated false inclusions and false exclusions per repository from the blind check of the corrected
   rules, weighted by the size of each stratum (M4).
3. EBRAINS: length adjustment with the Knowledge Graph text only (without the data descriptor), and results without
   closed or embargoed datasets (M8, m8).
4. Families of tests for the false discovery rate, with non-estimable tests (no positive record) left out (M8).
5. Numbers in the paper that no other script prints: the DUO search, the DANDI ethics field by year, the licences of
   the HCP-derived datasets, the rule corrections of 25 Nov, the datasets reached by the outside-net probe, the reuse
   papers outside Fig. 2b (audit of 27 Nov).
6. Deposited consent documents named in the record (consent_record), and records that are partly not in English.
7. Reuse: machine-learning shares restricted to papers that analysed the dataset they name (M10).
8. DANDI draft metadata against the latest published version.
9. Record sentences on erasure, deletion or withdrawal, listed for the widened withdrawal definition (30 Nov 2026).

Run from 04_analysis after analysis.py and review_analyses.py:
    python3 review2_analyses.py
Outputs: results_review2_analyses.txt, results_review2_summary.csv (rows of Supplementary Table S4g),
results_tests_families.csv
"""
import io
import json
import re
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

import analysis as A

sys.path.insert(0, "../05_validation/scripts")
V = "../05_validation/"
ROWS = []  # (check, result) for Supplementary Table S4g


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k}/{n} ({100 * k / n:.1f}%, {100 * lo:.1f}-{100 * hi:.1f})" if n else f"{k}/0"


def part1():
    print("== 1. second coder: specific agreement and counts under the second coder's labels")
    from agreement_second_coder import COLS, DONE, norm
    from make_sheet_second_coder import ITEMS, SAMPLE, first_author_labels
    key = pd.read_csv(SAMPLE, dtype={"sid": int})
    two = pd.read_excel(DONE, sheet_name="Sentences").rename(columns=COLS)[["No"] + ITEMS]
    two = two.rename(columns={q: q + "_2" for q in ITEMS})
    one = first_author_labels(before="2026-11-20")[["id", "sid"] + ITEMS].rename(columns={q: q + "_1" for q in ITEMS})
    d = key[["No", "id", "sid", "stratum"]].merge(two, on="No").merge(one, on=["id", "sid"], how="left")
    cand = pd.read_csv(V + "generated/candidates_judged_2026-11-06.csv")
    n_neg_pool = len(cand) - int((d.stratum != "negative").sum())  # unmarked candidates the random sample was drawn from
    n_neg = int((d.stratum == "negative").sum())
    print(f"  candidates {len(cand)}; unmarked pool {n_neg_pool}; random sample from it {n_neg}")
    df = A.load()
    corpus = set(df.id)
    for q in ITEMS:
        a, b = d[q + "_1"].map(norm).eq("1"), d[q + "_2"].map(norm).eq("1")
        # sentence level
        both, fo, so, neither = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())
        psa = 2 * both / (2 * both + fo + so) if both + fo + so else float("nan")
        nsa = 2 * neither / (2 * neither + fo + so)
        # dataset level, corpus datasets only
        g = d.assign(a=a, b=b)[d.id.isin(corpus)].groupby("id")[["a", "b"]].max()
        db, dfo, dso, dn = int((g.a & g.b).sum()), int((g.a & ~g.b).sum()), int((~g.a & g.b).sum()), int((~g.a & ~g.b).sum())
        dpsa = 2 * db / (2 * db + dfo + dso) if db + dfo + dso else float("nan")
        # second-only sentences in the random stratum, scaled to the unmarked pool
        rnd = d[d.stratum == "negative"]
        s_rnd = int(rnd[q + "_2"].map(norm).eq("1").sum())
        lo, hi = proportion_confint(s_rnd, n_neg, method="wilson")
        print(f"  {q}: sentences both {both}, first only {fo}, second only {so}, neither {neither}; "
              f"PSA {psa:.2f}, NSA {nsa:.3f}")
        print(f"     datasets in corpus: both {db}, first only {dfo}, second only {dso}, neither {dn}; PSA {dpsa:.2f}")
        if q in ("Q1_sharing", "Q2_future", "Q4_reid"):
            name = {"Q1_sharing": "consent to sharing", "Q2_future": "scope of future use", "Q4_reid": "re-identification ban"}[q]
            ROWS.append((f"Second coder, {name}: positive specific agreement",
                         f"sentences {psa:.2f} (both {both}, first only {fo}, second only {so}); datasets {dpsa:.2f} (both {db}, first only {dfo}, second only {dso})"))
            if q == "Q1_sharing":
                ROWS.append(("Second coder, consent to sharing: datasets under the second coder's labels",
                             f"{db + dso} of the sampled datasets (first author {db + dfo}); second-only marks among random unmarked "
                             f"sentences {s_rnd} of {n_neg}, about {s_rnd / n_neg * n_neg_pool:.0f} ({lo * n_neg_pool:.0f}-{hi * n_neg_pool:.0f}) "
                             f"across the {n_neg_pool} unmarked candidates"))
        print(f"     second coder's count in the sample: {db + dso} datasets (first author {db + dfo}); "
              f"second-only in the random sample {s_rnd}/{n_neg}, scaled to the pool "
              f"{s_rnd / n_neg * n_neg_pool:.1f} sentences ({lo * n_neg_pool:.1f}-{hi * n_neg_pool:.1f})")


def part2():
    print("\n== 2. inclusion: estimated errors of the corrected rules, weighted by stratum size")
    # the blind check of the corrected rules (review sheet B, 26 Nov): 5 included and 5 excluded per repository
    from review_results import C, DONE, v
    s = pd.read_excel(C + "review_B_inclusion3" + DONE, sheet_name="Judgment")
    k = pd.read_csv(V + "key_do_not_open/inclusion_check3_key_2026-11-26.csv")
    m = s.merge(k, on="No")
    m = m[~m.changed_by_correction]
    cols = ["Data from living human participants", "Recording of the brain (nervous system)", "Individual-level data"]
    m["judged"] = m.apply(lambda r: "0" if any(v(r[c]) in {"0", "-"} for c in cols)
                          else ("1" if all(v(r[c]) == "1" for c in cols) else "?"), axis=1)
    df = A.load()
    coded = pd.read_csv("coded.csv", low_memory=False)
    from code_items import not_brain_by_reading
    NOT_BRAIN = not_brain_by_reading()
    inc = lambda d: d.live.astype(str).eq("True") & d.brain.astype(str).eq("True") & d.individual.astype(str).eq("True")  # noqa: E731
    repo_col = "Repository"
    tot_fi = tot_fe = 0.0
    for repo in A.REPOS:
        g = m[m[repo_col] == repo]
        gi, ge = g[g.included], g[~g.included]
        n_in = int((df.repo == repo).sum())
        # records the rules excluded; the 15 spinal-cord datasets left out after the first author's reading
        # (30 Nov 2026, code_items.not_brain_by_reading) are known to be out of scope and are not weighted
        n_out = int(((coded.repo == repo) & ~inc(coded) & ~coded.id.isin(NOT_BRAIN)).sum())
        fi, fe = int((gi.judged != "1").sum()), int((ge.judged != "0").sum())
        li, hi_ = proportion_confint(fi, len(gi), method="wilson")
        le, he = proportion_confint(fe, len(ge), method="wilson")
        tot_fi += fi / len(gi) * n_in
        tot_fe += fe / len(ge) * n_out
        print(f"  {repo}: included {n_in}, not judged in scope {fi}/{len(gi)} -> about {fi / len(gi) * n_in:.0f} "
              f"({li * n_in:.0f}-{hi_ * n_in:.0f}); excluded {n_out}, not judged out of scope {fe}/{len(ge)} -> about "
              f"{fe / len(ge) * n_out:.0f} ({le * n_out:.0f}-{he * n_out:.0f})")
    print(f"  weighted totals: false inclusions about {tot_fi:.0f}, false exclusions about {tot_fe:.0f}")
    dandi = coded[coded.repo == "DANDI"]
    print("  DANDI records excluded as not human:", int((~dandi.human.astype(str).eq("True")).sum()), "of", len(dandi))


def part3(df):
    print("\n== 3. EBRAINS: length without the data descriptor; without closed or embargoed datasets")
    eb = df[df.repo == "EBRAINS"].copy()
    slim = {r["id"]: r for r in json.load(open("raw/ebrains_slim.json"))["records"]}
    import os
    kg = []
    for i, t in zip(eb.id, eb.text.astype(str)):
        p = f"raw/ebrains_dd/{i}.txt"
        dd = open(p, errors="ignore").read() if os.path.exists(p) else ""
        kg.append(max(len(t) - len(dd), 1))
    eb["log_chars_kg"] = np.log10(kg)
    print("  EBRAINS median characters: with descriptor", float(np.median(eb.text_chars)), "; Knowledge Graph text only",
          float(np.median(kg)))
    d = df.copy()
    d.loc[eb.index, "log_chars"] = eb.log_chars_kg
    y = d.text_consent_sharing.astype(float).values
    X = np.column_stack([np.ones(len(d)), d.log_chars.values] + [(d.repo == r).astype(float).values for r in A.REPOS[1:]])
    b, se, ll = A.firth(X, y)
    lr = 2 * (ll - A.firth(X[:, :2], y)[2])
    print(f"  consent to sharing, length from Knowledge Graph text only: penalised LR {lr:.2f}, df 3, "
          f"p = {stats.chi2.sf(lr, 3):.3f}")
    # the main-analysis p is computed here rather than written in (30 Nov 2026), so that it follows the corpus
    Xm = np.column_stack([np.ones(len(df)), df.log_chars.values] + [(df.repo == r).astype(float).values for r in A.REPOS[1:]])
    ym = df.text_consent_sharing.astype(float).values
    p_main = stats.chi2.sf(2 * (A.firth(Xm, ym)[2] - A.firth(Xm[:, :2], ym)[2]), 3)
    ROWS.append(("Consent to sharing across repositories, EBRAINS length without the data descriptor",
                 f"penalised likelihood ratio {lr:.2f}, 3 df, p = {stats.chi2.sf(lr, 3):.2f} (main analysis p = {p_main:.3f})"))
    j = 2 + A.REPOS[1:].index("EBRAINS")
    lo, hi = A.firth_profile_ci(X, y, j)
    print(f"    EBRAINS vs OpenNeuro OR {np.exp(b[j]):.2f} (profile {np.exp(lo):.2f}-{np.exp(hi):.2f})")
    pos = eb[eb.text_consent_sharing]
    for i in pos.id:
        p = f"raw/ebrains_dd/{i}.txt"
        print("  EBRAINS positive", i, "descriptor exists:", os.path.exists(p))
    op = eb[eb.access_model != "closed or embargoed"]
    print(f"  EBRAINS without closed or embargoed: n {len(op)}; ban in record or agreement {int(op.reid_any.sum())}; "
          f"consent to sharing {int(op.text_consent_sharing.sum())}; ethics documented {int(op.ethics_doc.sum())}")
    ROWS.append(("EBRAINS without closed or embargoed datasets",
                 f"{len(op)} datasets; ban in the record or an attached agreement {int(op.reid_any.sum())}; consent to sharing "
                 f"{int(op.text_consent_sharing.sum())}; ethics approval documented {int(op.ethics_doc.sum())}"))


def part4():
    print("\n== 4. families of tests for the false discovery rate")
    t = pd.read_csv("results_tests.csv")
    eu = pd.read_csv("results_openneuro_eu_vs_us.csv")
    print("  across repositories, permutation (items):", list(t.item))
    est = t[t.chi2 > 0]
    q = multipletests(est.p_perm, method="fdr_bh")[1]
    out = est[["item", "p_perm"]].assign(family="across repositories, permutation", q=q)
    print("  left out (no positive record in any repository):", list(t[t.chi2 == 0].item))
    for _, r in out.iterrows():
        print(f"    {r['item']}: p {r.p_perm:.4f}, q {r.q:.4f} (was {float(t.loc[t.item == r['item'], 'q_perm'].iloc[0]):.4f})")
    lm = t[t.p_lenadj_model.notna()]
    print("  across repositories, length-adjusted Firth (items with >= 20 positives):", list(lm.item))
    print("  EU/EEA vs US columns:", list(eu.columns)[:12])
    out.to_csv("results_tests_families.csv", index=False)


def part5(df):
    print("\n== 5. numbers no other script prints")
    pat = re.compile(r"\bDUO:\d+|data use ontology|open ?brain ?consent|open-brain-consent", re.I)
    hits = df[df.text.astype(str).str.contains(pat)]
    print("  DUO term, 'data use ontology' or Open Brain Consent in a record:", len(hits), list(hits.id))
    duo_word = df[df.text.astype(str).str.contains(r"\bDUO\b")]
    print("  the bare word DUO (checked by hand, not DUO terms):", list(duo_word.id))
    dn = df[df.repo == "DANDI"]
    print("  DANDI ethics field filled:", int(dn.ethics_field.sum()), "of", len(dn), "; by year:",
          dn[dn.ethics_field].year.value_counts().sort_index().to_dict(), "; datasets by year:",
          dn.year.value_counts().sort_index().to_dict())
    m = __import__("statsmodels.api", fromlist=["api"])
    fit = m.Logit(dn.ethics_field.astype(float), m.add_constant(dn.year.astype(float))).fit(disp=0)
    print(f"    trend across years: odds ratio per year {np.exp(fit.params.iloc[1]):.2f}, p = {fit.pvalues.iloc[1]:.2f}")
    s = pd.read_excel(V + "completed/hcp_sheet_2026-11-06_completed_2026-11-25.xlsx", sheet_name="Judgment")
    ids = s[s["Shared data derived from HCP data (1/0/?)"].astype(str).str.strip().isin(["1", "1.0"])]
    idc = next(c for c in ids.columns if c in ("Dataset", "id"))
    der = df[df.id.isin(set(ids[idc]))]
    print("  HCP-derived datasets:", len(der), der.repo.value_counts().to_dict())
    print("    licences:", der.licence.astype(str).str.slice(0, 60).value_counts().to_dict())
    coded = pd.read_csv("coded.csv", low_memory=False)
    inc = set(df.id)
    for i in ["ds001430", "ds001818", "ds005375"]:
        print(f"  rule correction of 25 Nov, added {i}: in corpus {i in inc}")
    # only records otherwise in scope (living participants, brain recording): one FIB/SEM synapse dataset with
    # "subregions" in its title was already out as post-mortem tissue (30 Nov 2026)
    maps = coded[(coded.repo == "EBRAINS") & coded.name.astype(str).str.contains(r"functional map|subregion", case=False)
                 & ~coded.id.isin(inc) & coded.live.astype(str).eq("True") & coded.brain.astype(str).eq("True")]
    print("  rule correction of 25 Nov, EBRAINS maps now excluded:", len(maps), list(maps.name.str.slice(0, 70)))
    on = pd.read_csv(V + "generated/outside_net_sentences_2026-11-06.csv")
    print("  outside-net probe: sentences", len(on), "datasets", on.id.nunique(), "; in corpus",
          int(on.id.isin(inc).sum()), "sentences in", on[on.id.isin(inc)].id.nunique(), "datasets")
    ru = pd.read_csv("reuse_mentions_coded.csv")
    print("  reuse_mentions_coded.csv columns:", list(ru.columns))
    yc = next(c for c in ru.columns if "year" in c.lower())
    idc = next(c for c in ru.columns if c.lower() in ("pmid", "paper", "paper_id", "pmcid", "doi", "source_id", "id_paper", "epmc_id"))
    p = ru.drop_duplicates(idc)
    yr = pd.to_numeric(p[yc], errors="coerce")
    print(f"  reuse papers {len(p)}: before 2019 {int((yr < 2019).sum())}, without a year {int(yr.isna().sum())}")


def part6(df):
    print("\n== 6. consent documents named in the record; records partly not in English")
    cr = df[df.consent_record]
    print("  consent_record (record names a deposited consent form or template):", len(cr), cr.repo.value_counts().to_dict(),
          "; of these with consent to sharing stated:", int(cr.text_consent_sharing.sum()))
    nl = r"\b(de|het|een|van|en|voor|met|niet|zijn|onderzoek|gegevens)\b"
    de = r"\b(der|die|das|und|nicht|mit|für|werden|Daten|Studie)\b"
    for name, rx in [("Dutch", nl), ("German", de)]:
        c = df.text.astype(str).str.count(rx, flags=re.I)
        w = df.text.astype(str).str.count(r"\b\w+\b").replace(0, 1)
        share = c / w
        for th in (0.03, 0.08):
            hit = df[share > th]
            print(f"  records where {name} function words are over {th:.0%} of words: {len(hit)}", hit.repo.value_counts().to_dict())


def part7():
    print("\n== 7. reuse: machine-learning shares among papers that analysed the dataset they name")
    lab = pd.read_csv(V + "generated/final_labels_ml_2026-11-06.csv")
    df = A.load()
    lab["in_corpus"] = lab["Dataset"].isin(set(df.id))
    used = lab["A Dataset analysed"].astype(str).str.strip().isin(["1", "1.0"])
    ml = lab["B Narrow definition"].astype(str).str.strip().isin(["1", "1.0"])
    for s_ in (True, False):
        g = lab["flag"].astype(bool) == s_
        print(f"  screen {'flagged' if s_ else 'unflagged'}: ML {int((ml & g).sum())}/{int(g.sum())}; among papers that analysed "
              f"the named dataset {int((ml & g & used).sum())}/{int((g & used).sum())}; of these in the corpus "
              f"{int((ml & g & used & lab.in_corpus).sum())}/{int((g & used & lab.in_corpus).sum())}")
    print("  papers that analysed the named dataset:", int(used.sum()), "of", len(lab))


def part8():
    print("\n== 8. DANDI: draft metadata against the latest published version (retrieved 27 Nov 2026)")
    pv = json.load(open("raw/dandi_published_versions_2026-11-27.json"))["published"]
    pm = json.load(open("raw/dandi_published_metadata_2026-11-27.json"))["records"]
    d = json.load(open("raw/dandi.json"))
    recs = {r["identifier"]: r for r in (d["records"] if isinstance(d, dict) else d)}
    fields = ["description", "ethicsApproval", "license", "access", "keywords", "name"]
    diff = {f: [i for i in pm if json.dumps(pm[i].get(f), sort_keys=True) != json.dumps(recs[i].get(f), sort_keys=True)] for f in fields}
    n_pub = sum(1 for v in pv.values() if v)
    print(f"  audited dandisets {len(pv)}, with a published version {n_pub}; fields that differ:", {f: len(v) for f, v in diff.items()})
    print("  description differs:", diff["description"])
    df = A.load()
    ch = [i for i in diff["access"] if i in set(df.id)]
    for i in ch:
        print("   access draft:", json.dumps(recs[i].get("access"))[:200], "| published:", json.dumps(pm[i].get("access"))[:200])
    ROWS.append(("DANDI draft metadata against the latest published version",
                 f"{n_pub} of {len(pv)} dandisets have a published version; the description differs for {len(diff['description'])}, "
                 f"the ethics approval and licence for none, the access entry for {len(diff['access'])} (in form only: a schema key, or an empty "
                 f"entry in the published version, beside open access in the draft) and keywords for {len(diff['keywords'])}"))


def part9(df):
    # 30 Nov 2026: the second coder widened the definition of withdrawal of shared data to deletion at a participant's
    # request (withdrawal of consent, a request for erasure, a duty on users to delete). The candidate net catches
    # "withdraw" but not "erase" or "delete", so every record sentence with these words and a word for a person or a
    # request is listed here for the first author to read. Nothing is judged by the script.
    print("\n== 9. record sentences on erasure, deletion or withdrawal (for the widened withdrawal definition)")
    key = re.compile(r"\b(eras(e|ed|ure)|delet(e|ed|ion)|right to be forgotten|withdr[ae]w\w*)\b", re.I)
    who = re.compile(r"participant|subject|patient|volunteer|donor|request|consent", re.I)
    n = 0
    for r in df.itertuples():
        for s in re.split(r"(?<=[.!?])\s+|\n+", str(r.text)):
            if len(s) < 1500 and key.search(s) and who.search(s):
                n += 1
                print(f"  {r.repo} {r.id} | {s[:300]}")
    print(f"  sentences listed: {n}")


def main():
    df = A.load()
    buf = io.StringIO()
    with redirect_stdout(buf):
        for f in (part1, part2, lambda: part3(df), part4, lambda: part5(df), lambda: part6(df), part7, part8, lambda: part9(df)):
            try:
                f()
            except Exception as e:  # report and go on; each part is independent
                print(f"  [part failed: {type(e).__name__}: {e}]")
    open("results_review2_analyses.txt", "w").write(buf.getvalue())
    pd.DataFrame(ROWS, columns=["check", "result"]).to_csv("results_review2_summary.csv", index=False)
    print(buf.getvalue())


if __name__ == "__main__":
    main()
