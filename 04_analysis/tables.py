"""Tables 1 to 3 of the manuscript, written as Markdown and CSV to ../01_manuscript/tables/.

Table 1  items, operational definitions and example sentences (verbatim from public dataset records or agreements)
Table 2  counts by repository with 95% Wilson intervals (from analysis.load and the agreement coding)
Table 3  site-wide terms of each platform (from platform_terms.PLATFORM)
"""
import os
import re

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

import analysis as A
from platform_terms import PLATFORM

OUT = "../01_manuscript/tables/"
REPOS = ["OpenNeuro", "DANDI", "EBRAINS", "Donders"]

TABLE1 = [
    # layer, item, definition, example that counts, example that does not count (source in brackets)
    ("Record", "Ethics approval documented",
     "The record mentions an ethics committee, review board or approval, or the Declaration of Helsinki, or fills the ethics approval field (text rule; of 15 rule-positive records checked, 14 stated an approval).",
     "(text rule)", "(text rule)"),
    ("Record", "Consent mentioned", "The record uses the word consent (text rule). Statements that use other words, such as permission, are not counted.", "(text rule)", "(text rule)"),
    ("Record", "Consent to sharing stated",
     "The record says what participants, or those who consented for them, agreed to about sharing their data, or that some did not agree and their data were withheld.",
     '"All participants provided written informed consent for public data sharing." [ds007182]',
     '"Subjects provided written informed consent in accordance with the Declaration of Helsinki." [ds004280]'),
    ("Record", "Scope of future use stated",
     "The record says for which later uses or purposes participants gave consent.",
     '"... provided informed consent to reuse their clinical data for research purposes." [ds004944]',
     '"Data can be reused to answer questions about the functional involvement of medial temporal lobe subregions ..." [EBRAINS 7269d1a2]'),
    ("Record", "Withdrawal of shared data addressed",
     "The record says whether data that have already been shared can be withdrawn or deleted at a participant's request, through withdrawal of consent, a request for erasure or a duty on users to delete them.",
     "(no record in the audit; the agreement clause under Withdrawal binds the user is the kind of statement that would count)",
     '"... some were assigned to participants who did not consent or withdrew before data collection." [ds008162]'),
    ("Record", "Re-identification ban in the record",
     "The record asks users not to identify or contact participants.",
     '"... users must not perform analyses aimed at re-identifying individual subjects." [ds005531]',
     '"Participant identity was protected through automated defacing ..." [ds001415]'),
    ("Record", "De-identification described",
     "The record describes defacing, anonymisation, pseudonymisation or skull stripping (text rule; other wordings, such as removal of facial features, are missed).", "(text rule)", "(text rule)"),
    ("Attached agreement", "Re-identification ban",
     "The licence or agreement attached to the dataset forbids identifying or contacting participants.",
     '"I will not attempt to establish the identity of or attempt to contact any of the included human subjects." [RU-HD-2.0]', ""),
    ("Attached agreement", "No redistribution", "The agreement forbids passing the data to others (EBRAINS agreement: to anyone beyond the user's institution).", "(coded from the agreement text)", ""),
    ("Attached agreement", "Deletion after use", "The agreement requires the user to delete the data after use.", "(coded from the agreement text)", ""),
    ("Attached agreement", "Purpose limited", "The agreement limits use to a stated project or to scientific research.", "(coded from the agreement text)", ""),
    ("Attached agreement", "Withdrawal binds the user",
     "If a participant withdraws, the user must stop using and delete the data.",
     '"In the event that SUBJECT withdraws his/her permission ... RECIPIENT shall ... delete all copies" [RUMC-RA-DUA-1.0]', ""),
    ("Site-wide terms", "Re-identification ban",
     "The platform's site-wide terms forbid users of its human datasets to re-identify participants.",
     '"... neither I nor my collaborators will attempt to reidentify individuals ..." [OpenNeuro download agreement]', ""),
]

ROWS2 = [  # (group, label, column in analysis.load)
    ("Record", "Ethics approval documented", "ethics_doc"),
    ("Record", "Consent mentioned", "text_consent_any"),
    ("Record", "Consent to sharing stated", "text_consent_sharing"),
    ("Record", "Consent to sharing, saying what participants consented to", "consent_sharing_affirmed"),
    ("Record", "Scope of future use stated", "text_future_scope"),
    ("Record", "Withdrawal of shared data addressed", "text_withdrawal"),
    ("Record", "Re-identification ban", "text_reid_ban"),
    ("Record", "De-identification described", "text_deid"),
    ("Attached agreement", "Re-identification ban", "terms_reid_ban"),
    ("Attached agreement", "No redistribution", "terms_no_redistribution"),
    ("Attached agreement", "Deletion after use", "terms_deletion"),
    ("Attached agreement", "Purpose limited", "terms_purpose_limited"),
    ("Attached agreement", "Withdrawal binds the user", "terms_withdrawal"),
    ("Site-wide terms", "Re-identification ban", "reid_platform"),
    ("Any layer", "Re-identification ban", "reid_any_layer"),
]
ACCESS = [("open, public domain", "Public domain"), ("open, attribution", "Open, attribution"),
          ("open, non-commercial", "Open, non-commercial"), ("registered or controlled", "Registered or controlled"),
          ("closed or embargoed", "Closed or embargoed"), ("unstated", "No licence stated")]


def cell(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k:,} ({100 * k / n:.1f}; {max(0, 100 * lo):.1f}–{100 * hi:.1f})"


TEX = "../01_manuscript/latex/tables/"


def tex_escape(v):
    v = str(v)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        v = v.replace(a, b)
    v = re.sub(r'"([^"]*)"', r"``\1''", v)  # straight double quotes to TeX quotes
    return re.sub(r"(?<![A-Za-z])'([^']+)'", r"`\1'", v)  # single quotes, leaving apostrophes alone


def tex(df, colspec, group_col=None, long=False):
    """Body of a tabularx table (booktabs rules, black only) to be input by the manuscript.
    long=True writes an xltabular that breaks across pages and repeats its header."""
    env = "xltabular" if long else "tabularx"
    head = " & ".join(r"\textbf{" + tex_escape(c) + "}" for c in df.columns) + r" \\"
    out = [r"\begin{" + env + r"}{\linewidth}{" + colspec + "}", r"\toprule", head, r"\midrule"]
    if long:
        out += [r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endlastfoot"]
    prev = None
    for r in df.itertuples(index=False):
        vals = [tex_escape(v) for v in r]
        if group_col is not None:
            if r[group_col] == prev:
                vals[group_col] = ""
            elif prev is not None:
                out.append(r"\addlinespace")
            prev = r[group_col]
        out.append(" & ".join(vals) + r" \\")
    out += ([] if long else [r"\bottomrule"]) + [r"\end{" + env + "}"]
    return "\n".join(out) + "\n"



def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def table2(df):
    n = df.repo.value_counts()
    head = [f"{r} (n = {n[r]:,})" for r in REPOS]
    rows = []
    for col, lab in ACCESS:
        rows.append(["Access model", lab] + [cell(int((df[df.repo == r].access_model == col).sum()), n[r]) for r in REPOS])
    for g, lab, col in ROWS2:
        if g == "Site-wide terms":  # one value per platform, so no sampling interval
            rows.append([g, lab] + [("website downloads only" if r == "OpenNeuro" else "all datasets")
                                    if df[df.repo == r][col].all() else "none" for r in REPOS])
            continue
        if col == "reid_any_layer":  # OpenNeuro's site-wide ban covers website downloads only (after review)
            rows.append([g, lab] + [cell(int(df[df.repo == r].reid_any.sum()), n[r]) + "; all, for website downloads"
                                    if r == "OpenNeuro" else cell(int((df[df.repo == r][col] == 1).sum()), n[r])
                                    for r in REPOS])
            continue
        rows.append([g, lab] + [cell(int((df[df.repo == r][col] == 1).sum()), n[r]) for r in REPOS])
    return pd.DataFrame(rows, columns=["Layer", "Item"] + head)


def table3():
    t = pd.DataFrame(PLATFORM)
    t = t[["repo", "instrument", "accepted_by", "since", "clause", "uploader", "withdrawal"]]
    t.columns = ["Repository", "Instrument", "How a user accepts it", "In force since", "Re-identification",
                 "What the depositor must ensure", "Withdrawal route"]
    return t.fillna("").replace("", "not stated in the terms")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t1 = pd.DataFrame(TABLE1, columns=["Layer", "Item", "Definition", "Counts (example)", "Does not count (example)"])
    t2 = table2(A.load())
    t3 = table3()
    for name, t in [("table1_items", t1), ("table2_by_repository", t2), ("table3_platform_terms", t3)]:
        t.to_csv(OUT + name + ".csv", index=False)
    with open(OUT + "tables_2026-12-08.md", "w") as f:
        f.write("# Tables (draft, 8 December 2026)\n\n")
        f.write("**Table 1. Items, operational definitions and examples.** "
                "Examples are verbatim from public dataset records or agreement texts, with the source in brackets. "
                "Frequent items (ethics approval, consent mentioned, de-identification) were coded with text rules; the other record "
                "items were judged by the first author for every candidate sentence.\n\n" + md(t1) + "\n\n")
        f.write("**Table 2. What each record and access term carries, by repository.** Number of datasets, with percentage "
                "and 95% Wilson interval in parentheses. Site-wide terms apply to every dataset a platform serves; OpenNeuro's apply to downloads "
                "from its website, not to the command-line tool. Public domain includes 54 OpenNeuro datasets with an empty licence "
                "field, counted as CC0 because OpenNeuro releases all newly published datasets under CC0. Under No licence stated, "
                "the two OpenNeuro records fill the licence field with text that names no licence, and the DANDI record has none.\n\n" + md(t2) + "\n\n")
        f.write("**Table 3. Site-wide terms of each platform, as read on 5 and 6 November 2026.** Texts and versions are archived "
                "with the code (policy/platform_terms_2026-11-05/).\n\n" + md(t3) + "\n")
    os.makedirs(TEX, exist_ok=True)
    rl = r">{\raggedright\arraybackslash}"
    body = tex(t1, rl + "p{1.45cm}" + rl + "p{2.3cm}" + (rl + "X") * 3, 0, long=True)
    # data citations for the example datasets (Scientific Data asks that datasets named in a paper be cited)
    for acc, key in [("ds007182", "ds007182"), ("ds004280", "ds004280"), ("ds004944", "ds004944"), ("ds008162", "ds008162"),
                     ("ds005531", "ds005531"), ("ds001415", "ds001415"), ("EBRAINS 7269d1a2", "ebrains7269"),
                     ("RU-HD-2.0", "radboudagreements"), ("RUMC-RA-DUA-1.0", "radboudagreements"),
                     ("OpenNeuro download agreement", "ondua")]:
        body = body.replace(f"[{acc}]", f"[{acc}\\cite{{{key}}}]")
    open(TEX + "table1.tex", "w").write(body)
    open(TEX + "table2.tex", "w").write(tex(t2, rl + "p{2.1cm}" + rl + "X" + "rrrr", 0))
    open(TEX + "table3.tex", "w").write(tex(t3, rl + "p{1.9cm}" + (rl + "X") * 6))
    print(t2.to_string(index=False))
