"""Sensitivity analyses for the interrupted time series of field_effect.py (added 27 Nov 2026 in answer to a referee).

The referee raised four points about the segmented logistic models of field_effect.py:
  (a) the pre-period of the main break (2020-11-17, OpenNeuro page entry) contains the BIDS v1.3.0 release
      (2020-04-14), so the pre-break slope and the level change at the main break may be contaminated;
  (b) datasets are classified by their LATEST snapshot, so later edits can fill a field after the break;
  (c) laboratories reuse dataset_description.json templates, so datasets are not independent;
  (d) concurrent changes in the mix of modalities and depositor countries.
Each point is quantified by one model, fitted to the four outcomes of field_effect.py where estimable:
  M0  the main model of field_effect.py, reproduced exactly (break 2020-11-17; also 2020-04-14 for reference)
  M1  outcome read from the FIRST snapshot (earliest created) instead of the latest; ethics_field and
      funding_field only, since the free-text and consent outcomes come from the latest README and the final
      human labels and are unchanged. Time axis: dataset creation date as in M0. M1b uses the first snapshot's
      creation date instead, the date its content was fixed.
  M2  both breaks in one model: three segments, each with its own intercept and slope (level change and slope
      change at 2020-04-14 and at 2020-11-17). This is equivalent to separate fits per segment.
  M2b two level changes, slope change at 2020-11-17 only (the 217-day middle segment shares the pre-BIDS slope),
      because the middle segment is too short to estimate its own slope with precision.
  M3  M0 with standard errors clustered by depositor: surname of the last author in the BIDS Authors list of the
      latest snapshot, as in review_analyses.py part 2; datasets without authors are singleton clusters.
  M3b one dataset per depositor (the earliest), since clustering corrects standard errors but not the estimate.
  M3c leave one depositor out: range of the level change over all depositors with more than one dataset.
  M4  M0 adjusted for modality and depositor country group (codings in modality_group and country_group).
      Caution: for 284 OpenNeuro datasets country_final was read from the ethics field itself, so 'unresolved'
      is partly a consequence of an empty ethics field; M4 therefore over-adjusts for ethics_field. M4c adjusts for
      modality only; M4d uses a country without the ethics-field route (those datasets take the cited paper's
      country, else unresolved).
  M4b as M4 with modality collapsed to MRI versus not MRI, fitted when M4 does not converge or is separated.
  M5  M1 + M2 + clustering (as M3), for ethics_field and funding_field; M5b the same with M2b. Neither is
      estimable for ethics_field: no first snapshot before 2020-04-14 has the field (it did not exist yet).
  M5c first snapshot, datasets created from 2020-04-14 on (the two estimable segments of M5), break 2020-11-17,
      own slope before the break, clustered; M5d the same with a flat segment before the break.
  M6  local comparison of the two 217-day windows on either side of 2020-11-17, no trend terms, clustered, for
      the latest and the first snapshot; M6b the same at first deposit without the depositor with most fields filled
      at first deposit after the page entry.
It also reports the share of datasets with the ethics (and funding) field filled in the first and in the latest
snapshot in the three 217-day windows of review_analyses.py part 5.
No multiplicity correction is applied: these models re-estimate the same pre-specified quantities of
field_effect.py under different assumptions; they are read for consistency of direction and size, not as a new
family of tests.

Inputs: coded.csv via analysis.load(); raw/openneuro.json (the fields of field_effect.table(), read in memory, plus
        modalities and authors of the latest snapshot); coded_with_country.csv (country_final);
        raw/openneuro_first_snapshots_2026-11-27.json (retrieved by retrieve() from the public OpenNeuro GraphQL
        API, https://openneuro.org/crn/graphql; snapshots are immutable, so the first snapshot's content is fixed).
Outputs: results_field_effect_sensitivity.csv (outcome x model x term: OR, CI, p, n, notes)
         results_field_effect_sensitivity.txt (readable summary)
Run from 04_analysis:
    python3 field_effect_sensitivity.py                  # retrieves only datasets missing from the cache
    python3 field_effect_sensitivity.py --skip-retrieval # uses the cache as it is, no network access
    python3 field_effect_sensitivity.py --retrieve-only  # fills the cache and stops
"""
import io
import json
import re
import os
import sys
import time
import warnings
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
import analysis as A  # noqa: E402
import field_effect as FE  # noqa: E402

ENDPOINT = "https://openneuro.org/crn/graphql"
CACHE = "raw/openneuro_first_snapshots_2026-11-27.json"
BIDS, PAGE = pd.Timestamp(FE.BREAKS["bids_1_3_0"]), pd.Timestamp(FE.BREAKS["openneuro_ui"])
OUTCOMES = FE.OUTCOMES
TERMS = [("post", "level change"), ("t_post", "yearly trend change"), ("t", "yearly trend before")]


# ---------------------------------------------------------------- retrieval

def _post(query, tries=5):
    """One GraphQL request with retries and exponential backoff. Returns the parsed JSON body."""
    for k in range(tries):
        try:
            r = requests.post(ENDPOINT, json={"query": query}, timeout=60,
                              headers={"User-Agent": "research-metadata-audit/1.0 (python-requests)"})
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** k * 2)
                continue
            return {"http_status": r.status_code, "body": r.text[:500]}
        except (requests.RequestException, ValueError) as e:
            err = str(e)
            time.sleep(2 ** k * 2)
    return {"failed": f"no answer after {tries} tries", "last_error": locals().get("err", "")}


def retrieve(ids, path=CACHE, sleep=0.25):
    """For each dataset id, fetch the list of snapshots (tag, created) and the EthicsApprovals and Funding fields of
    the first (earliest created) snapshot. Every response is cached in `path`; ids already in the cache are not
    requested again, so an interrupted run resumes. Requests are sequential with a short sleep."""
    cache = json.load(open(path)) if os.path.exists(path) else {
        "retrieved": time.strftime("%Y-%m-%d"), "endpoint": ENDPOINT,
        "queries": ["dataset(id){ snapshots { tag created } }",
                    "snapshot(datasetId, tag){ tag created description { EthicsApprovals Funding } }"],
        "records": {}}
    recs = cache["records"]
    todo = [i for i in ids if i not in recs or "first" not in recs[i]]
    print(f"retrieval: {len(ids)} datasets, {len(ids) - len(todo)} in cache, {len(todo)} to request")
    for n, i in enumerate(todo, 1):
        rec = recs.get(i) or {}
        if "snapshots_response" not in rec:
            rec["snapshots_response"] = _post('{ dataset(id:"%s"){ id snapshots { tag created } } }' % i)
            time.sleep(sleep)
        snaps = ((rec["snapshots_response"].get("data") or {}).get("dataset") or {}).get("snapshots") or []
        if snaps:
            first = sorted(snaps, key=lambda s: (s["created"] or "", s["tag"]))[0]
            rec["first_response"] = _post('{ snapshot(datasetId:"%s", tag:"%s"){ tag created description '
                                          '{ EthicsApprovals Funding } } }' % (i, first["tag"]))
            time.sleep(sleep)
        rec["first"] = True  # marks the record as complete, whatever the answer was
        recs[i] = rec
        if n % 50 == 0 or n == len(todo):
            cache["last_written"] = time.strftime("%Y-%m-%d %H:%M:%S")
            json.dump(cache, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
            print(f"  {n}/{len(todo)}", flush=True)
    return cache


def first_snapshot_table(path=CACHE):
    """One row per dataset: first snapshot tag and date, number of snapshots, and the two fields in that snapshot.
    Datasets whose snapshot list or first snapshot could not be read get missing values."""
    rows = []
    for i, rec in json.load(open(path))["records"].items():
        snaps = ((rec.get("snapshots_response", {}).get("data") or {}).get("dataset") or {}).get("snapshots") or []
        snap = ((rec.get("first_response") or {}).get("data") or {}).get("snapshot") or {}
        ok = bool(snap) and snap.get("description") is not None
        d = snap.get("description") or {}
        rows.append(dict(id=i, n_snapshots=len(snaps), first_tag=snap.get("tag"),
                         first_created=pd.to_datetime((snap.get("created") or "")[:10] or None),
                         ethics_first=FE.filled(d.get("EthicsApprovals")) if ok else np.nan,
                         funding_first=FE.filled(d.get("Funding")) if ok else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- covariates

AUX = {"beh", "events", "channels", "electrodes", "coordsystem", "photo", "physio", "stim"}
MRI = {"mri", "bold", "t1w", "t2w", "dwi", "fieldmap", "anat", "func", "flair", "asl", "perf", "mrs", "fmap"}


def modality_group(mods):
    """Coding of latestSnapshot.summary.modalities. Each entry is mapped to a family (MRI suffixes such as bold or
    t1w count as MRI; beh, events, channels and similar auxiliary entries are ignored). A dataset with exactly one
    family among MRI, EEG, MEG, iEEG takes that family; anything else (two or more families, PET, NIRS, or no
    usable entry) is 'other/multiple'. Reference category: MRI."""
    fam = set()
    for m in mods or []:
        m = str(m).lower()
        if m in AUX:
            continue
        fam.add("MRI" if m in MRI else {"eeg": "EEG", "meg": "MEG", "ieeg": "iEEG"}.get(m, "other"))
    return fam.pop() if len(fam) == 1 and fam <= {"MRI", "EEG", "MEG", "iEEG"} else "other/multiple"


def country_group(c):
    """EU/EEA as in analysis.EU (used by country_merge.py's consumers; UK and Switzerland not included), US, other
    resolved country, unresolved (no country found by either route). Reference category: US."""
    if not c:
        return "unresolved"
    return "EU/EEA" if c in A.EU else "US" if c == "US" else "other"


INITIALS = re.compile(r"^(?:[A-Z]\.-?)+[A-Z]?$|^[A-Z]$")  # "K.A.", "J", "N.B.", "J.-P."
PLACEHOLDER = re.compile(r"unspecified|^author\d*$|add authors|contribution|^x+$|^n/?a$", re.I)
TITLES = {"phd", "ph.d.", "ph.d", "dr", "dr.", "md", "m.d.", "msc", "prof", "prof.", "jr", "jr.", "et", "al", "al."}


def surname(name):
    """Surname from one author string as written in BIDS Authors lists (30 Nov 2026, after review: the earlier key,
    the last word, gave initials for "Norman, K.A." and pooled different people, and made clusters of "..." or
    "(curation)"). Handles "Given Surname", "Surname, Initials", "Surname Initials" and strings that list several
    authors ("A, B, & C" or "A and B"), from which the last author is taken. Returns None when no surname is found."""
    s = re.sub(r"\([^)]*\)|\S+@\S+", " ", str(name))  # parentheses ("(curation)") and e-mail addresses
    s = re.sub(r"[\[\]\"*0-9]", "", s).strip()  # brackets, quotes, asterisks and affiliation numbers
    if not s or PLACEHOLDER.search(s):  # "[Unspecified]", "Author2", "[ADD AUTHORS]", "xx", "n/a"
        return None
    s = re.split(r"\s*(?:&|\band\b)\s*", s)[-1]  # last of several authors
    s = s.strip(" ,;")
    parts = [x.strip() for x in s.split(",") if x.strip()]
    if len(parts) == 2:  # "Surname, Initials", "Surname, Given" or "Given Surname, PhD": the surname is before the comma
        s = parts[0] if parts[0].lower().strip(".") not in TITLES else parts[1]
    elif len(parts) > 2:  # a list of authors in one string: the last author, with its initials if they were split off
        s = parts[-2] if all(INITIALS.match(t.strip(".")) for t in parts[-1].split()) else parts[-1]
    words = [w.strip(".,;") for w in s.split() if w.strip(".,;").lower() not in TITLES]
    words = [w for w in words if len(w) > 1 and not INITIALS.match(w) and any(ch.isalpha() for ch in w)]
    return words[-1].lower() if words else None


def last_author(au, i):
    """Depositor key: surname of the last author of the BIDS Authors list; a dataset without one is its own cluster."""
    if isinstance(au, str):
        au = [au]
    au = [str(a).strip() for a in (au or []) if str(a).strip()]
    k = surname(au[-1]) if au else None
    return k if k else f"(none:{i})"


def fields():
    """field_effect.table() without its side effect: table() rewrites openneuro_fields.csv whenever
    raw/openneuro.json exists, and this script must not modify existing files. Same logic, in memory."""
    lab = A.load().query("repo == 'OpenNeuro'").set_index("id")
    rows = []
    for r in json.load(open("raw/openneuro.json"))["records"]:
        if r["id"] not in lab.index:
            continue
        s = r.get("latestSnapshot") or {}
        d = s.get("description") or {}
        rows.append(dict(id=r["id"], created=r["created"][:10], snapshot=(s.get("created") or r["created"])[:10],
                         ethics_field=FE.filled(d.get("EthicsApprovals")), funding_field=FE.filled(d.get("Funding"))))
    df = pd.DataFrame(rows)
    df = df.assign(created=pd.to_datetime(df.created), snapshot=pd.to_datetime(df.snapshot)).set_index("id")
    df["ethics_text_only"] = lab.text_ethics.astype(bool) & ~df.ethics_field
    df["consent_sharing"] = lab.text_consent_sharing.astype(bool)
    return df.reset_index()


def build():
    df = fields()
    recs = {r["id"]: r for r in json.load(open("raw/openneuro.json"))["records"]}
    snap = {i: (recs[i].get("latestSnapshot") or {}) for i in df.id}
    df["modality"] = [modality_group((snap[i].get("summary") or {}).get("modalities")) for i in df.id]
    df["cluster"] = [last_author((snap[i].get("description") or {}).get("Authors"), i) for i in df.id]
    c = pd.read_csv("coded_with_country.csv", keep_default_na=False, dtype=str)
    c = c[c.repo == "OpenNeuro"].set_index("id").country_final
    df["country"] = [country_group(c.get(i, "")) for i in df.id]
    # country_final comes from the ethics field itself for some datasets (country_source == 'ethics_field'), so
    # adjusting an ethics-field outcome for it conditions on the outcome. country_noeth drops that route: those
    # datasets take the cited paper's country (country_paper) if any, else unresolved.
    cc = pd.read_csv("coded_with_country.csv", keep_default_na=False, dtype=str)
    cc = cc[cc.repo == "OpenNeuro"].set_index("id")
    alt = cc.country_final.where(cc.country_source != "ethics_field", cc.country_paper)
    df["country_noeth"] = [country_group(alt.get(i, "")) for i in df.id]
    df = df.merge(first_snapshot_table(), on="id", how="left")
    return df


# ---------------------------------------------------------------- models

def design(d, brk):
    b = pd.Timestamp(brk)
    d = d.assign(t=(d.created - b).dt.days / 365.25)
    d["post"] = (d.t >= 0).astype(int)
    d["t_post"] = d.t * d.post
    return d


def fit(formula, d, groups=None):
    """Logit fit. Returns (result, problem) where problem is '' or a description of non-convergence, separation
    or an implausibly large standard error (> 10 on the log-odds scale)."""
    try:
        kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]}) if groups is not None else {}
        m = smf.logit(formula, data=d).fit(disp=0, maxiter=200, **kw)
    except Exception as e:  # PerfectSeparationError, singular matrix
        return None, f"not estimable: {type(e).__name__}: {e}"
    prob = []
    if not m.mle_retvals.get("converged", True):
        prob.append("did not converge")
    big = m.bse[m.bse > 10].index.tolist()
    if big:
        prob.append("quasi-separation suspected (SE > 10 for " + ", ".join(big) + ")")
    return m, "; ".join(prob)


def rows_from(m, prob, model, outcome, brk, terms, n, note="", extra=None):
    out = []
    if m is None:
        return [dict(model=model, outcome=outcome, break_date=brk, term="(model)", OR=np.nan, lo=np.nan, hi=np.nan,
                     p=np.nan, n=n, notes="; ".join(x for x in [prob, note] if x))]
    ci = m.conf_int()
    for term, name in terms:
        # no number is forced: a term from a fit that did not converge, or with SE > 10 (separation), is left empty
        bad = "did not converge" in prob or m.bse[term] > 10
        out.append(dict(model=model, outcome=outcome, break_date=brk, term=name,
                        OR=np.nan if bad else np.exp(m.params[term]), lo=np.nan if bad else np.exp(ci.loc[term, 0]),
                        hi=np.nan if bad else np.exp(ci.loc[term, 1]), p=np.nan if bad else m.pvalues[term], n=n,
                        notes="; ".join(x for x in [("not estimable: " if bad else "") + prob, note] if x)))
    for k, v in (extra or {}).items():
        out.append(dict(model=model, outcome=outcome, break_date=brk, term=k, OR=np.nan, lo=np.nan, hi=np.nan,
                        p=np.nan, n=n, notes=str(v)))
    return out


def two_break(d):
    """Three segments, each with its own intercept and slope. t is years from the page entry, s years from the BIDS
    release; post1/post2 are the level changes and s_post1/t_post2 the slope changes at the two breaks."""
    d = d.assign(t=(d.created - PAGE).dt.days / 365.25, s=(d.created - BIDS).dt.days / 365.25)
    d["post1"] = (d.s >= 0).astype(int)
    d["s_post1"] = d.s * d.post1
    d["post2"] = (d.t >= 0).astype(int)
    d["t_post2"] = d.t * d.post2
    return d


M2_FORMULA = "y ~ s + post1 + s_post1 + post2 + t_post2"
M2_TERMS = [("post1", "level change at 2020-04-14"), ("s_post1", "yearly trend change at 2020-04-14"),
            ("post2", "level change at 2020-11-17"), ("t_post2", "yearly trend change at 2020-11-17"),
            ("s", "yearly trend before 2020-04-14")]
# M2b: a more parsimonious two-break model. The middle segment (217 days, 125 datasets, 8 with the ethics field)
# is too short to estimate its own slope with any precision, and the level change at 2020-11-17 in M2 is measured
# against an extrapolation of that slope. M2b keeps both level changes but lets the slope change only at
# 2020-11-17, i.e. the middle segment shares the pre-BIDS slope.
M2B_FORMULA = "y ~ s + post1 + post2 + t_post2"
M2B_TERMS = [t for t in M2_TERMS if t[0] != "s_post1"]


def run(df):
    rows = []
    M4_EXTRA = " + C(modality, Treatment('MRI')) + C(country, Treatment('US'))"
    # M0: field_effect.its, reproduced (nonrobust SEs, same formula)
    for brk in [PAGE, BIDS]:
        d = design(df, brk)
        for y in OUTCOMES:
            m, prob = fit("y ~ t + post + t_post", d.assign(y=d[y].astype(int)))
            rows += rows_from(m, prob, "M0 main (latest snapshot)", y, brk.date(), TERMS, len(d))
    # M1 / M1b: first snapshot
    f = df[df.ethics_first.notna()].copy()
    f["ethics_first"] = f.ethics_first.astype(bool)
    f["funding_first"] = f.funding_first.astype(bool)
    nmiss = len(df) - len(f)
    fb = f.assign(created=f.first_created)
    for y, yf in [("ethics_field", "ethics_first"), ("funding_field", "funding_first")]:
        for label, base, note in [("M1 first snapshot", f, "time = dataset creation"),
                                  ("M1b first snapshot, time = first snapshot date", fb, "time = first snapshot date")]:
            d = design(base, PAGE)
            m, prob = fit("y ~ t + post + t_post", d.assign(y=d[yf].astype(int)))
            rows += rows_from(m, prob, label, y, PAGE.date(), TERMS, len(d),
                              note + f"; {nmiss} datasets without a readable first snapshot excluded")
    for y in ["ethics_text_only", "consent_sharing"]:
        rows.append(dict(model="M1 first snapshot", outcome=y, break_date=PAGE.date(), term="(not refitted)",
                         OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=len(df),
                         notes="outcome from latest README / final human labels; identical to M0"))
    # M2: two breaks
    d2 = two_break(df)
    for y in OUTCOMES:
        m, prob = fit(M2_FORMULA, d2.assign(y=d2[y].astype(int)))
        rows += rows_from(m, prob, "M2 two breaks", y, "both", M2_TERMS, len(d2))
        m, prob = fit(M2B_FORMULA, d2.assign(y=d2[y].astype(int)))
        rows += rows_from(m, prob, "M2b two level changes, slope change at 2020-11-17 only", y, "both", M2B_TERMS,
                          len(d2))
    # M3: clustered by last author
    sizes = df.cluster.value_counts()
    cl_info = {"clusters": f"{df.cluster.nunique()} clusters; largest {int(sizes.iloc[0])} datasets; "
                           f"{int((sizes > 1).sum())} clusters with more than one dataset; "
                           f"{int(df.cluster.str.startswith('(none').sum())} datasets without authors as singletons"}
    d = design(df, PAGE)
    for y in OUTCOMES:
        m, prob = fit("y ~ t + post + t_post", d.assign(y=d[y].astype(int)), groups=d.cluster)
        rows += rows_from(m, prob, "M3 clustered by last author", y, PAGE.date(), TERMS, len(d), extra=cl_info)
    # M3b: clustering corrects the standard errors, not the point estimate. A depositor who uploads many datasets
    # from one template right after a break moves the level change itself. M3b keeps one dataset per depositor
    # (the earliest created); M3c drops each depositor in turn (leave one cluster out) and reports the range of the
    # level change and the depositor whose removal moves it most.
    one = d.sort_values(["created", "id"]).drop_duplicates("cluster")
    for y in OUTCOMES:
        m, prob = fit("y ~ t + post + t_post", one.assign(y=one[y].astype(int)))
        rows += rows_from(m, prob, "M3b one dataset per depositor (earliest)", y, PAGE.date(), TERMS, len(one))
    multi = sizes[sizes > 1].index
    for y in ["ethics_field", "funding_field"]:
        loco = []
        for c in multi:
            g = d[d.cluster != c]
            m, prob = fit("y ~ t + post + t_post", g.assign(y=g[y].astype(int)))
            if m is not None and not prob:
                loco.append((np.exp(m.params["post"]), np.exp(m.conf_int().loc["post", 0]),
                             np.exp(m.conf_int().loc["post", 1]), m.pvalues["post"], c))
        loco.sort()
        # also the depositor with the most filled ethics fields in the 217 days after the page entry
        w = d[(d.created >= PAGE) & (d.created < PAGE + (PAGE - BIDS)) & d.ethics_field]
        top = w.cluster.value_counts().index[0]
        named = [x for x in loco if x[4] == top]
        for tag, (o, lo, hi, p, c) in [("smallest", loco[0]), ("largest", loco[-1])] + \
                [("without the depositor with most filled ethics fields after the page entry", x) for x in named]:
            ids = d[d.cluster == c].id.sort_values()
            dates = d[d.cluster == c].created
            rows.append(dict(model="M3c leave one depositor out", outcome=y, break_date=PAGE.date(),
                             term=(f"level change, {tag} over {len(loco)} fits" if tag in ("smallest", "largest") else "level change, " + tag), OR=o, lo=lo, hi=hi, p=p,
                             n=len(d) - len(ids),
                             notes=f"without a depositor of {len(ids)} datasets ({ids.iloc[0]}..{ids.iloc[-1]}, "
                                   f"created {dates.min().date()} to {dates.max().date()})"))
    # M4: adjusted for modality and country group. If the five-level modality coding gives a fit that does not
    # converge or is separated (an outcome with no positive in a small modality), the fit is repeated with modality
    # collapsed to MRI versus not MRI (M4b), and both are reported.
    d["mri"] = (d.modality == "MRI").astype(int)
    for y in OUTCOMES:
        for label, extra, note in [("M4 adjusted (modality, country)", M4_EXTRA, "ref: MRI, US"),
                                   ("M4b adjusted (MRI vs not, country)", " + mri + C(country, Treatment('US'))",
                                    "ref: not MRI, US; refit because M4 was not estimable")]:
            m, prob = fit("y ~ t + post + t_post" + extra, d.assign(y=d[y].astype(int)))
            rows += rows_from(m, prob, label, y, PAGE.date(), TERMS, len(d), note=note)
            if m is not None:
                ci = m.conf_int()
                for term in [k for k in m.params.index if k.startswith("C(") or k == "mri"]:
                    bad = "did not converge" in prob or m.bse[term] > 10
                    name = "MRI" if term == "mri" else term.split("[T.")[0].split(",")[0][2:] + " = " + term.split("[T.")[1][:-1]
                    rows.append(dict(model=label, outcome=y, break_date=PAGE.date(), term="covariate " + name,
                                     OR=np.nan if bad else np.exp(m.params[term]),
                                     lo=np.nan if bad else np.exp(ci.loc[term, 0]),
                                     hi=np.nan if bad else np.exp(ci.loc[term, 1]),
                                     p=np.nan if bad else m.pvalues[term], n=len(d), notes=prob))
            if not prob:
                break
    # M4c: modality only; M4d: modality and country without the ethics-field route (see build()).
    for y in OUTCOMES:
        for label, extra, note in [("M4c adjusted (modality only)", " + C(modality, Treatment('MRI'))", "ref: MRI"),
                                   ("M4d adjusted (modality, country without the ethics-field route)",
                                    " + C(modality, Treatment('MRI')) + C(country_noeth, Treatment('US'))",
                                    "ref: MRI, US")]:
            m, prob = fit("y ~ t + post + t_post" + extra, d.assign(y=d[y].astype(int)))
            if prob:  # same fallback as M4b
                m, prob = fit("y ~ t + post + t_post" + extra.replace("C(modality, Treatment('MRI'))", "mri"),
                              d.assign(y=d[y].astype(int)))
                note += "; modality collapsed to MRI vs not because the five-level fit was not estimable"
            rows += rows_from(m, prob, label, y, PAGE.date(), TERMS, len(d), note=note)
    # M5: first snapshot + two breaks + clustering
    d5 = two_break(f)
    for y, yf in [("ethics_field", "ethics_first"), ("funding_field", "funding_first")]:
        m, prob = fit(M2_FORMULA, d5.assign(y=d5[yf].astype(int)), groups=d5.cluster)
        rows += rows_from(m, prob, "M5 first snapshot + two breaks + clustered", y, "both", M2_TERMS, len(d5),
                          note=f"{nmiss} datasets without a readable first snapshot excluded")
        m, prob = fit(M2B_FORMULA, d5.assign(y=d5[yf].astype(int)), groups=d5.cluster)
        rows += rows_from(m, prob, "M5b first snapshot + M2b + clustered", y, "both", M2B_TERMS, len(d5),
                          note=f"{nmiss} datasets without a readable first snapshot excluded")
    # M5c / M5d: in the first snapshot no dataset created before 2020-04-14 has the ethics field (the field did not
    # exist), so the pre-BIDS segment has no events and its parameters go to infinity (M5 not estimable, M1's
    # pre-break slope is driven by these structural zeros). Since M2 is saturated by segment, dropping that segment
    # leaves the other two segments' estimates as they would be. M5c: datasets created from 2020-04-14 on, break at
    # 2020-11-17, own slope in the 217-day middle segment, clustered. M5d: the same with a flat middle segment
    # (level only before the break), since 125 datasets with 6 events carry little information on a slope.
    g = design(f[f.created >= BIDS], PAGE)
    for y, yf in [("ethics_field", "ethics_first"), ("funding_field", "funding_first")]:
        for label, frm, terms in [("M5c first snapshot, from 2020-04-14, clustered", "y ~ t + post + t_post", TERMS),
                                  ("M5d first snapshot, from 2020-04-14, flat before, clustered", "y ~ post + t_post",
                                   TERMS[:2])]:
            m, prob = fit(frm, g.assign(y=g[yf].astype(int)), groups=g.cluster)
            rows += rows_from(m, prob, label, y, PAGE.date(), terms, len(g))
    # M6: local comparison of the two 217-day windows on either side of 2020-11-17 (datasets created from
    # 2020-04-14 to 2021-06-21), no trend terms, clustered; for the latest and the first snapshot.
    span = PAGE - BIDS
    w = f[(f.created >= BIDS) & (f.created < PAGE + span)].assign(post=lambda x: (x.created >= PAGE).astype(int))
    for y, yf in [("ethics_field", "ethics_first"), ("funding_field", "funding_first")]:
        for label, col in [("M6 local windows, latest snapshot, clustered", y),
                           ("M6 local windows, first snapshot, clustered", yf)]:
            m, prob = fit("y ~ post", w.assign(y=w[col].astype(int)), groups=w.cluster)
            rows += rows_from(m, prob, label, y, PAGE.date(), [("post", "level change (window after vs before)")],
                              len(w), note="2020-04-14 to 2021-06-21")
    # M6b (30 Nov 2026, after review): M6 at first deposit without the depositor with most fields filled at first
    # deposit after the page entry (one depositor filled 11 within days)
    after = w[(w.post == 1) & w.ethics_first.astype(bool)]
    top = after.cluster.value_counts().index[0]
    wb = w[w.cluster != top]
    for y, yf in [("ethics_field", "ethics_first"), ("funding_field", "funding_first")]:
        m, prob = fit("y ~ post", wb.assign(y=wb[yf].astype(int)), groups=wb.cluster)
        rows += rows_from(m, prob, "M6b local windows, first snapshot, without the largest depositor, clustered", y,
                          PAGE.date(), [("post", "level change (window after vs before)")], len(wb),
                          note=f"without depositor '{top}' ({int((w.cluster == top).sum())} datasets, "
                               f"{int((after.cluster == top).sum())} filled at first deposit after the page entry)")
    return pd.DataFrame(rows)


def windows(df):
    span = PAGE - BIDS  # 217 days, as in review_analyses.py part 5
    wins = [("before BIDS release", BIDS - span, BIDS), ("BIDS release to page entry", BIDS, PAGE),
            ("after page entry", PAGE, PAGE + span)]
    out = []
    for label, a, b in wins:
        g = df[(df.created >= a) & (df.created < b)]
        h = g[g.ethics_first.notna()]
        out.append(dict(window=label, start=a.date(), end=(b - pd.Timedelta(days=1)).date(), n=len(g),
                        ethics_latest=int(g.ethics_field.sum()), n_first=len(h),
                        ethics_first=int(h.ethics_first.astype(bool).sum()),
                        ethics_latest_same_n=int(h.ethics_field.sum()),
                        funding_latest=int(g.funding_field.sum()), funding_first=int(h.funding_first.astype(bool).sum()),
                        first_after_page=int((h.first_created >= PAGE).sum()),
                        filled_later=int((h.ethics_field & ~h.ethics_first.astype(bool)).sum()),
                        emptied_later=int((~h.ethics_field & h.ethics_first.astype(bool)).sum()),
                        depositors=g.cluster.nunique(), depositors_ethics_latest=g[g.ethics_field].cluster.nunique(),
                        depositors_ethics_first=h[h.ethics_first.astype(bool)].cluster.nunique(),
                        largest_depositor_ethics=int(g[g.ethics_field].cluster.value_counts().max()
                                                     if g.ethics_field.any() else 0)))
    return pd.DataFrame(out)


def report(df, res, win):
    pct = lambda k, n: f"{k}/{n} ({100 * k / n:.1f}%)" if n else f"{k}/0"
    print("Sensitivity analyses of the field-effect interrupted time series (field_effect_sensitivity.py)")
    print(f"OpenNeuro datasets in scope: {len(df)}")
    print(f"first snapshot read: {int(df.ethics_first.notna().sum())}; missing: {int(df.ethics_first.isna().sum())}")
    lag = (df.first_created - df.created).dt.days
    print(f"days from dataset creation to first snapshot: median {lag.median():.0f}, "
          f"IQR {lag.quantile(.25):.0f}-{lag.quantile(.75):.0f}; first snapshot after 2020-11-17 for datasets created "
          f"before it: {int(((df.created < PAGE) & (df.first_created >= PAGE)).sum())}")
    print("modality coding:", df.modality.value_counts().to_dict())
    print("country group:", df.country.value_counts().to_dict())
    sizes = df.cluster.value_counts()
    print(f"clusters (last author surname): {df.cluster.nunique()}; largest {int(sizes.iloc[0])}; "
          f"top sizes {sizes.head(8).tolist()}")
    print("\n== windows of 217 days: field filled in first vs latest snapshot")
    for r in win.itertuples():
        print(f"  {r.window} ({r.start} to {r.end}): n {r.n}; ethics latest {pct(r.ethics_latest, r.n)}; "
              f"with a first snapshot {r.n_first}: ethics first {pct(r.ethics_first, r.n_first)} vs latest "
              f"{pct(r.ethics_latest_same_n, r.n_first)}; funding first {pct(r.funding_first, r.n_first)}; "
              f"filled only later {r.filled_later}, emptied later {r.emptied_later}; first snapshot after page entry "
              f"{r.first_after_page}; depositors {r.depositors}, with the ethics field filled (latest) "
              f"{r.depositors_ethics_latest}, (first) {r.depositors_ethics_first}; largest depositor among "
              f"filled {r.largest_depositor_ethics}")
    print("\n== level change (odds ratio, 95% CI, p) by model")
    key = res[res.term.str.startswith("level change") | res.term.str.startswith("(")]
    for y in OUTCOMES:
        print(f"  {y}")
        for r in key[key.outcome == y].itertuples():
            if np.isnan(r.OR):
                print(f"    {r.model:48s} [{r.break_date}] {r.term:30s} {r.notes}")
            else:
                print(f"    {r.model:48s} [{r.break_date}] {r.term:30s} {r.OR:6.2f} ({r.lo:.2f}-{r.hi:.2f}) p={r.p:.4f} n={r.n}"
                      + (f"  [{r.notes}]" if r.notes else ""))
    print("\n== all terms")
    print(res.drop(columns="notes").round(4).to_string(index=False))
    print("\nnotes by model:")
    for (mdl, y), g in res.groupby(["model", "outcome"]):
        nt = sorted(set(x for x in g.notes if x))
        if nt:
            print(f"  {mdl} / {y}: " + " | ".join(nt))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    ids = fields().id.tolist()
    if "--skip-retrieval" not in sys.argv:
        retrieve(ids)
    if "--retrieve-only" in sys.argv:
        sys.exit(0)
    df = build()
    # the first-snapshot fields, without any record text, so that figures.py runs from the deposit (1 Dec 2026)
    df[["id", "ethics_first", "funding_first"]].to_csv("openneuro_first_snapshot_fields.csv", index=False)
    res = run(df)
    m0 = res[(res.model.str.startswith("M0")) & (res.outcome == "ethics_field") & (res.term == "level change")
             & (res.break_date.astype(str) == "2020-11-17")].iloc[0]
    ref = pd.read_csv("results_field_effect.csv")
    ref = ref[(ref.break_date == "2020-11-17") & (ref.outcome == "ethics_field") & (ref.term == "level change")].iloc[0]
    assert abs(m0.OR - ref.OR) < 1e-6 and abs(m0.lo - ref.lo) < 1e-6, "M0 does not reproduce field_effect.py"
    win = windows(df)
    res.to_csv("results_field_effect_sensitivity.csv", index=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"M0 check: ethics_field level change at 2020-11-17 OR {m0.OR:.3f} ({m0.lo:.3f}-{m0.hi:.3f}) equals "
              f"results_field_effect.csv ({ref.OR:.3f}, {ref.lo:.3f}-{ref.hi:.3f})\n")
        report(df, res, win)
        print("\nwindow table:")
        print(win.to_string(index=False))
    open("results_field_effect_sensitivity.txt", "w").write(buf.getvalue())
    print(buf.getvalue())
