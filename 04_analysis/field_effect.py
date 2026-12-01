"""Does a place to record a condition change whether it is recorded? An interrupted time series in OpenNeuro.

Two dated events give a place to record ethics approval:
  2020-04-14  BIDS v1.3.0 adds the OPTIONAL field EthicsApprovals to dataset_description.json (BIDS CHANGES.md)
  2020-11-17  OpenNeuro adds an editable "Ethics Approvals" entry to its dataset page (OpenNeuroOrg/openneuro
              PR #1888, merged 2020-11-17; issue #1769)
The main break is the OpenNeuro date, when depositors could see the slot; the BIDS date is a sensitivity analysis.

Outcomes, one row per dataset of living human participants (unit: dataset, time: creation date):
  ethics_field     EthicsApprovals filled in the latest snapshot (the slot that appeared)
  funding_field    Funding filled (a slot that already existed: control for general changes in metadata practice)
  ethics_text_only ethics approval stated in the README but not in the field (free text, no new slot)
  consent_sharing  consent to sharing stated (final human labels; no slot exists)
Model per outcome: logit(p) = b0 + b1 t + b2 post + b3 t_post, with t in years from the break.
b2 is the change in level at the break and b3 the change in yearly trend, reported as odds ratios.
The difference in level change between the ethics field and the funding field is tested in a stacked model
(outcome x post interaction, standard errors clustered by dataset).

Caveat built into the design: a dataset is classified by its latest snapshot, so a dataset created before the
break can have the field filled by a later edit. That moves pre-break values up; the script reports how many
pre-break datasets were edited after the break. Note added 27 Nov 2026: later edits also fill the field for
datasets created after the break (8 of 106 in the first window after it), so the net direction is not simply
conservative. field_effect_sensitivity.py repeats the analysis with the first snapshot and other assumptions.

Outputs: results_field_trend.csv (half-year proportions), results_field_effect.csv (model estimates)
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import analysis as A

BREAKS = {"openneuro_ui": "2020-11-17", "bids_1_3_0": "2020-04-14"}
NA = {"", "n/a", "na", "none", "-"}


def filled(v):
    if v is None:
        return False
    if isinstance(v, list):
        return any(str(x).strip().lower() not in NA for x in v)
    return str(v).strip().lower() not in NA


def table():
    lab = A.load().query("repo == 'OpenNeuro'").set_index("id")
    rows = []
    # The four fields this analysis needs are kept in openneuro_fields.csv, so it runs without the raw records.
    if os.path.exists("raw/openneuro.json"):
        for r in json.load(open("raw/openneuro.json"))["records"]:
            if r["id"] not in lab.index:
                continue
            s = r.get("latestSnapshot") or {}
            d = s.get("description") or {}
            rows.append(dict(id=r["id"], created=r["created"][:10], snapshot=(s.get("created") or r["created"])[:10],
                             ethics_field=filled(d.get("EthicsApprovals")), funding_field=filled(d.get("Funding"))))
        pd.DataFrame(rows).to_csv("openneuro_fields.csv", index=False)
    df = pd.read_csv("openneuro_fields.csv", dtype={"id": str})
    df = df.assign(created=pd.to_datetime(df.created), snapshot=pd.to_datetime(df.snapshot),
                   ethics_field=df.ethics_field.astype(bool), funding_field=df.funding_field.astype(bool)).set_index("id")
    df["ethics_text_only"] = lab.text_ethics.astype(bool) & ~df.ethics_field
    df["consent_sharing"] = lab.text_consent_sharing.astype(bool)
    return df.reset_index()


OUTCOMES = ["ethics_field", "funding_field", "ethics_text_only", "consent_sharing"]


def its(df, brk):
    b = pd.Timestamp(brk)
    d = df.assign(t=(df.created - b).dt.days / 365.25)
    d["post"] = (d.t >= 0).astype(int)
    d["t_post"] = d.t * d.post
    rows = []
    for y in OUTCOMES:
        m = smf.logit(f"{y} ~ t + post + t_post", data=d.assign(**{y: d[y].astype(int)})).fit(disp=0)
        ci = m.conf_int()
        for term, name in [("post", "level change"), ("t_post", "yearly trend change"), ("t", "yearly trend before")]:
            rows.append(dict(break_date=brk, outcome=y, term=name, OR=np.exp(m.params[term]),
                             lo=np.exp(ci.loc[term, 0]), hi=np.exp(ci.loc[term, 1]), p=m.pvalues[term]))
    # does the ethics field change more at the break than the funding field (a slot that already existed)?
    long = pd.concat([d.assign(y=d[o].astype(int), ethics=int(o == "ethics_field")) for o in ["ethics_field", "funding_field"]])
    m = smf.logit("y ~ ethics * (t + post + t_post)", data=long).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(long.id)[0]})
    ci = m.conf_int()
    for term, name in [("ethics:post", "level change, ethics minus funding"), ("ethics:t_post", "trend change, ethics minus funding")]:
        rows.append(dict(break_date=brk, outcome="ethics vs funding", term=name, OR=np.exp(m.params[term]),
                         lo=np.exp(ci.loc[term, 0]), hi=np.exp(ci.loc[term, 1]), p=m.pvalues[term]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = table()
    df["half"] = df.created.dt.year.astype(str) + np.where(df.created.dt.month <= 6, "-H1", "-H2")
    trend = df.groupby("half").agg(n=("id", "size"), **{o: (o, "mean") for o in OUTCOMES})
    trend[OUTCOMES] = (100 * trend[OUTCOMES]).round(1)
    trend.to_csv("results_field_trend.csv")
    print(trend.to_string())
    b = pd.Timestamp(BREAKS["openneuro_ui"])
    pre = df[df.created < b]
    print(f"\npre-break datasets {len(pre)}; ethics field filled {int(pre.ethics_field.sum())}, "
          f"of which latest snapshot after the break {int((pre.ethics_field & (pre.snapshot >= b)).sum())}")
    res = pd.concat([its(df, v) for v in BREAKS.values()])
    res.to_csv("results_field_effect.csv", index=False)
    print(res.round(3).to_string(index=False))
