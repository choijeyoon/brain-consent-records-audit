"""Descriptive estimates and tests across repositories.

Unit: datasets of living human participants.
Proportions carry 95% Wilson intervals. Repository differences are tested per
item with a permutation chi-square test (10,000 permutations of the repository
labels), then, for items with at least 20 positives, adjusted for text length with
a penalised likelihood-ratio test of the repository terms in a Firth logistic model.
Conditions are kept in three layers: the dataset record (text_*), the licence or
agreement attached to the dataset (terms_*), and the site-wide terms of the
platform (platform_terms.py). Only the first two vary within a repository, so only
they are tested; the third is reported as a table.
All p values within one family are corrected with Benjamini-Hochberg FDR:
the items are positively correlated measures of one construct (documentation),
the analysis is exploratory, and the aim is to bound the share of false
discoveries rather than the chance of any one, so Bonferroni would be needlessly
conservative.
"""
import json
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

EU = {"AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV",
      "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE", "IS", "LI", "NO"}
ITEMS = {
    "ethics_doc": "Ethics approval documented",
    "text_consent_any": "Consent mentioned",
    "text_consent_sharing": "Consent to sharing stated",
    "text_future_scope": "Scope of future use stated",
    "text_withdrawal": "Withdrawal of shared data addressed",
    "reid_any": "Re-identification ban attached to the dataset (record or agreement)",
    "text_deid": "De-identification described",
}
REPOS = ["OpenNeuro", "DANDI", "EBRAINS", "Donders"]


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return 100 * k / n, 100 * lo, 100 * hi


def load():
    df = pd.read_csv("coded.csv")
    for c in df.columns:
        if df[c].dtype == object and set(df[c].dropna().unique()) <= {"True", "False"}:
            df[c] = df[c] == "True"
    # scope of 25 Nov 2026: individual-level recordings of the brain from living human participants (spinal cord only left out on 30 Nov, code_items.not_brain_by_reading)
    df = df[df.live.astype(bool) & df.brain.astype(bool) & df.individual.astype(bool)].copy()
    from manual_adjudication import (CONSENT_SHARING, FUTURE_SCOPE, WITHDRAWAL, REID_TEXT, PARTIAL,
                                     CONSENT_RECORD, CONSENT_ANY_FALSE, UNCERTAIN_SHARING, flat)
    df["text_consent_sharing_incl_uncertain"] = df.id.isin(flat(CONSENT_SHARING))
    df["text_consent_sharing"] = df.text_consent_sharing_incl_uncertain & ~df.id.isin(UNCERTAIN_SHARING)
    df["text_future_scope"] = df.id.isin(flat(FUTURE_SCOPE))
    df["text_withdrawal"] = df.id.isin(flat(WITHDRAWAL))
    df["text_reid_ban"] = df.id.isin(flat(REID_TEXT))
    df["partial"] = df.id.isin(flat(PARTIAL))
    df["consent_record"] = df.id.isin(flat(CONSENT_RECORD))
    df.loc[df.id.isin(CONSENT_ANY_FALSE), "text_consent_any"] = False
    df["reid_any"] = df.text_reid_ban.astype(bool) | (df.terms_reid_ban == 1)
    df["log_chars"] = np.log10(df.text_chars.clip(lower=1))
    # "partial": the record says that some participants did not consent to sharing and their data were
    # withheld. Such statements count as consent to sharing (codebook Q1) and are also reported apart.
    df["consent_sharing_affirmed"] = df.text_consent_sharing & ~df.partial
    from platform_terms import add_layer
    df = add_layer(df)
    df["reid_any_layer"] = df.reid_any | df.reid_platform
    return df


LAYERS = {  # column: label, for the per-repository table of where conditions sit
    "text_reid_ban": "Re-identification ban in the record",
    "terms_reid_ban": "Re-identification ban in an attached agreement",
    "reid_platform": "Re-identification ban in site-wide terms",
    "reid_any_layer": "Re-identification ban in any layer",
    "terms_no_redistribution": "No redistribution (agreement)",
    "terms_purpose_limited": "Purpose limited (agreement)",
    "terms_deletion": "Deletion after use (agreement)",
    "terms_withdrawal": "Participant withdrawal binds the user (agreement)",
    "text_withdrawal": "Withdrawal of shared data in the record",
    "text_consent_sharing": "Consent to sharing stated",
    "consent_sharing_affirmed": "Consent to sharing stated, not a withholding statement",
    "partial": "Some participants' data withheld for lack of consent",
}


def layers(df):
    rows = []
    for repo in REPOS:
        d = df[df.repo == repo]
        for col, label in LAYERS.items():
            k, n = int((d[col] == 1).sum()), len(d)
            p, lo, hi = wilson(k, n)
            rows.append(dict(repo=repo, item=label, k=k, n=n, pct=p, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def eu_vs_us(df):
    """OpenNeuro datasets from EU/EEA versus US institutions: Fisher exact test per item, BH-FDR across
    the seven items. Odds ratios with 95% intervals (0.5 added to every cell when a cell is zero)."""
    from statsmodels.stats.contingency_tables import Table2x2
    c = pd.read_csv("coded_with_country.csv", keep_default_na=False)[["repo", "id", "country_final"]]
    on = df[df.repo == "OpenNeuro"].merge(c, on=["repo", "id"], how="left")
    on["grp"] = np.where(on.country_final.isin(EU), "EU", np.where(on.country_final == "US", "US", "other"))
    on["public_domain"] = on.access_model == "open, public domain"
    eu, us = on[on.grp == "EU"], on[on.grp == "US"]
    rows = []
    for item, label in list(ITEMS.items()) + [("public_domain", "Public-domain licence")]:
        a, b = int(eu[item].sum()), int(us[item].sum())
        tb = np.array([[a, len(eu) - a], [b, len(us) - b]])
        odds, p = stats.fisher_exact(tb)
        t2 = Table2x2(tb + 0.5 if (tb == 0).any() else tb)
        lo, hi = t2.oddsratio_confint()
        rows.append(dict(item=label, eu_k=a, eu_n=len(eu), eu_pct=round(100 * a / len(eu), 1), us_k=b, us_n=len(us),
                         us_pct=round(100 * b / len(us), 1), OR=odds, OR_lo=lo, OR_hi=hi, p=p))
    r = pd.DataFrame(rows)
    # descriptive row and items with no positive record in either group are outside the FDR family
    fam = (r.item != "Public-domain licence") & ((r.eu_k + r.us_k) > 0)
    r.loc[fam, "q"] = multipletests(r.loc[fam, "p"], method="fdr_bh")[1]
    return r


def firth(X, y, iters=200, tol=1e-9):
    """Firth-penalised logistic regression (Jeffreys prior). Returns coefficients, standard errors and the penalised
    log-likelihood, log L + 0.5 log|I|."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        Ii = np.linalg.inv(X.T @ (X * W[:, None]))
        sw = X * np.sqrt(W)[:, None]
        h = np.einsum("ij,jk,ik->i", sw, Ii, sw)
        step = Ii @ (X.T @ (y - p + h * (0.5 - p)))
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    p = 1 / (1 + np.exp(-X @ b))
    W = p * (1 - p)
    I = X.T @ (X * W[:, None])
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.linalg.slogdet(I)[1]
    return b, np.sqrt(np.diag(np.linalg.inv(I))), ll



def firth_profile_ci(X, y, j, level=0.95):
    """Profile penalised likelihood confidence interval for coefficient j of a Firth logistic model, as recommended
    over Wald intervals by Heinze & Schemper (2002, Stat Med 21:2409). Coefficient j is fixed on a grid and the
    penalised log-likelihood (penalty from the full design) is maximised over the others; the interval is where
    2 * (max - profile) stays below the chi-square(1) quantile (added 27 Nov 2026)."""
    from scipy import optimize
    b0, _, l0 = firth(X, y)
    crit = stats.chi2.ppf(level, 1)

    def pll(b):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.linalg.slogdet(X.T @ (X * W[:, None]))[1]

    others = [k for k in range(X.shape[1]) if k != j]

    def prof(v):
        def neg(z):
            b = np.empty(X.shape[1]); b[j] = v; b[others] = z
            return -pll(b)
        r = optimize.minimize(neg, b0[others], method="BFGS")
        return 2 * (l0 + r.fun) - crit

    def root(direction):
        step, a = 0.5, b0[j]
        while prof(a + direction * step) < 0:
            step *= 2
            if step > 64:
                return np.inf * direction
        return optimize.brentq(prof, a + direction * step / 2 if step > 0.5 else a, a + direction * step)
    return root(-1), root(1)

def table(df):
    rows = []
    for repo in REPOS:
        d = df[df.repo == repo]
        for item, label in ITEMS.items():
            k, n = int(d[item].sum()), len(d)
            p, lo, hi = wilson(k, n)
            rows.append(dict(repo=repo, item=label, k=k, n=n, pct=p, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def compare(df):
    out = []
    for item, label in ITEMS.items():
        ct = pd.crosstab(df.repo, df[item]).reindex(REPOS).fillna(0)
        if ct.shape[1] < 2:
            out.append(dict(item=label, chi2=0.0, p_perm=1.0, p_lenadj_model=np.nan))
            continue
        chi2, p_chi, dof, _ = stats.chi2_contingency(ct, correction=False)
        # exact p by permutation of repository labels (10,000 draws)
        rng = np.random.default_rng(1)
        y, g = df[item].astype(int).values, df.repo.values
        obs = chi2
        cnt = 0
        for _ in range(10000):
            ct2 = pd.crosstab(rng.permutation(g), y)
            if ct2.shape[1] < 2:
                continue
            cnt += stats.chi2_contingency(ct2, correction=False)[0] >= obs - 1e-12
        p_perm = (cnt + 1) / 10001
        # adjusted for the amount of text each record carries
        if df[item].sum() < 20:
            out.append(dict(item=label, chi2=chi2, p_perm=p_perm, p_lenadj_model=np.nan))
            continue
        # repository effect given text length: penalised likelihood-ratio test of the repository terms in a
        # Firth logistic model, since a repository with no positive record makes the ordinary model quasi-separated
        # (changed 26 Nov 2026 after review)
        y = df[item].astype(float).values
        full = np.column_stack([np.ones(len(df)), df.log_chars.values] + [(df.repo == r).astype(float).values for r in REPOS[1:]])
        try:
            lr = 2 * (firth(full, y)[2] - firth(full[:, :2], y)[2])
            p_adj = float(stats.chi2.sf(lr, len(REPOS) - 1))
        except np.linalg.LinAlgError:
            p_adj = np.nan
        out.append(dict(item=label, chi2=chi2, p_perm=p_perm, p_lenadj_model=p_adj))
    r = pd.DataFrame(out)
    # items with no positive record in any repository cannot be tested and are left out of the family
    # (changed 27 Nov 2026 after the independent review)
    est = r.chi2 > 0
    r.loc[est, "q_perm"] = multipletests(r.loc[est, "p_perm"], method="fdr_bh")[1]
    ok = r.p_lenadj_model.notna()
    r.loc[ok, "q_lenadj"] = multipletests(r.loc[ok, "p_lenadj_model"], method="fdr_bh")[1]
    return r


if __name__ == "__main__":
    df = load()
    print(df.groupby("repo").size())
    t = table(df)
    t.to_csv("results_by_repo.csv", index=False)
    print(t.round(1).to_string())
    sens = df.assign(text_consent_sharing=df.text_consent_sharing_incl_uncertain)
    s = table(sens)
    s = s[s["item"] == ITEMS["text_consent_sharing"]].assign(analysis="sensitivity: ? counted as yes")
    s.to_csv("results_sensitivity.csv", index=False)
    print(s.round(1).to_string())
    lay = layers(df)
    lay.to_csv("results_layers_by_repo.csv", index=False)
    print(lay.round(1).to_string())
    eb = df[df.repo == "EBRAINS"]
    acc = pd.crosstab(eb.access, eb.terms_reid_ban.map({1: "agreement attached", 0: "no agreement"}))
    acc.to_csv("results_ebrains_by_access.csv")
    print(acc)
    import platform_terms
    platform_terms.table().to_csv("results_platform_terms.csv", index=False)
    ev = eu_vs_us(df)
    ev.to_csv("results_openneuro_eu_vs_us.csv", index=False)
    print(ev.round(3).to_string())
    c = compare(df)
    c.to_csv("results_tests.csv", index=False)
    print(c.round(4).to_string())
