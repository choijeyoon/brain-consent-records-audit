"""Figures 1 to 3. Width 180 mm (two-column journal page), smallest font 7 pt.
Black text on white. Data marks come from one of two palettes: grey (black and greys) or colour (the Okabe-Ito
colours, distinguishable with the common colour-vision deficiencies). Markers keep a second cue (filled or open,
circle or square) so that the figures also read in grey print. Every number comes from coded.csv,
platform_terms.py, field_effect.py and the reuse/jurisdiction tables (README.md).
    python3 figures.py               # colour palette (used in the manuscript, 26 Nov 2026), ../01_manuscript/figures/
    FIG_GREY=1 python3 figures.py    # grey palette, ../01_manuscript/figures/grey/
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

import analysis as A

W_MM, MIN_PT, DPI = 180, 7, 600
BLACK, GREY, LIGHT = "#000000", "#7A7A7A", "#E3E3E3"
# Liberation Sans and Arial share metrics, so the layout is the same on machines that have either
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial"], "font.size": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
MM = 1 / 25.4
COLOUR = os.environ.get("FIG_GREY") != "1"
OUT = "../01_manuscript/figures/" + ("" if COLOUR else "grey/")  # figures live with the manuscript
os.makedirs(OUT, exist_ok=True)
# Okabe-Ito: blue 0072B2, orange E69F00, sky blue 56B4E9, bluish green 009E73, vermillion D55E00, reddish purple CC79A7
C = dict(pd=BLACK, attr="#6E6E6E", nc="#B5B5B5", reg="white", closed="white", none="#E6E6E6",
         record=BLACK, agreement=BLACK, sitewide=BLACK, eu=BLACK, us="#9A9A9A", allpapers="#B5B5B5", ml=BLACK,
         ethics=BLACK, funding=GREY, textonly=BLACK, consent=GREY)
HATCH = dict(reg="xxxx", closed="////")
if COLOUR:
    C.update(pd="#0072B2", attr="#56B4E9", nc="#009E73", reg="#E69F00", closed="#D55E00", none="#E6E6E6",
             record="#0072B2", agreement="#E69F00", sitewide="#CC79A7", eu="#0072B2", us="#D55E00",
             allpapers="#C8C8C8", ml="#009E73", ethics="#0072B2", funding="#E69F00", textonly="#0072B2",
             consent="#D55E00")
    HATCH = {}


def audit(fig, tol=0.3):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches() * 25.4
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        boxes.append((f"text '{t.get_text()[:30]}'", bb))
    for ax in fig.axes:
        boxes.append((f"axes '{ax.get_label() or ax.get_title()[:20]}'", ax.get_tightbbox(r)))
    probs = 0
    tomm = lambda v: v / fig.dpi * 25.4
    for name, bb in boxes:
        if tomm(bb.x0) < -tol or tomm(bb.y0) < -tol or tomm(bb.x1) > W + tol or tomm(bb.y1) > H + tol:
            print("edge:", name)
            probs += 1
    texts = [(n, b) for n, b in boxes if n.startswith("text")]
    for (n1, b1), (n2, b2) in itertools.combinations(texts, 2):
        ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if tomm(ox) > tol and tomm(oy) > tol:
            print("overlap:", n1, "|", n2)
            probs += 1
    print("problems", probs)


def fig1(df, tab):
    order = ["OpenNeuro", "DANDI", "EBRAINS", "Donders"]
    n = df.repo.value_counts()
    fig = plt.figure(figsize=(W_MM * MM, 104 * MM), dpi=DPI)
    # a: access model
    ax = fig.add_axes([0.20, 0.70, 0.62, 0.21], label="a")
    cats = [("open, public domain", C["pd"], None, "Open, public domain (CC0/PDDL)"),
            ("open, attribution", C["attr"], None, "Open, attribution"),
            ("open, non-commercial", C["nc"], None, "Open, non-commercial"),
            ("registered or controlled", C["reg"], HATCH.get("reg"), "Registered or controlled access (agreement)"),
            ("closed or embargoed", C["closed"], HATCH.get("closed"), "Closed or embargoed"),
            ("unstated", C["none"], None, "No licence stated")]
    for i, repo in enumerate(order):
        d = df[df.repo == repo]
        left = 0
        for key, col, hatch, _ in cats:
            v = 100 * (d.access_model == key).mean()
            ax.barh(i, v, left=left, color=col, hatch=hatch, edgecolor=BLACK if hatch else "none", lw=0.4, height=0.62)
            left += v
    ax.set_yticks(range(4), [f"{r} (n = {n[r]:,})" for r in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Datasets (%)")
    ax.spines["left"].set_visible(False)
    handles = [matplotlib.patches.Patch(facecolor=c, hatch=h, edgecolor=BLACK if h else "none", lw=0.4, label=l)
               for _, c, h, l in cats]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.20, 0.535), ncol=3, frameon=False,
               fontsize=7, handlelength=1.2, columnspacing=1.2)
    fig.text(0.01, 0.955, "a", fontsize=7.5, fontweight="bold")
    fig.text(0.04, 0.955, "Licence and access model of each dataset", fontsize=7.5)
    # b: what the record states and what binds the user, as in dataset audits that show each item as stated or not
    # stated (Khan et al. 2021, Wen et al. 2022). This is a census, so counts are shown; intervals are in Table 2.
    items = [("ethics_doc", "Ethics approval"), ("text_consent_any", "Consent mentioned"),
             # consent to sharing split into what participants agreed to and data withheld for lack of consent
             # (27 Nov 2026, after review: the Abstract reports the first)
             ("consent_sharing_affirmed", "Consent to sharing: content"),
             ("partial", "Consent to sharing: withheld"), ("text_future_scope", "Scope of future use"),
             ("text_withdrawal", "Withdrawal of shared data"), ("text_reid_ban", "Re-identification ban"),
             ("terms_reid_ban", "Re-identification ban"), ("terms_withdrawal", "Withdrawal binds the user"),
             ("reid_platform", "Re-identification ban")]
    ys = [0, 1, 2, 3, 4, 5, 6, 7.6, 8.6, 10.2]  # gaps between the three layers
    groups = [(3, "Record"), (8.1, "Attached\nagreement"), (10.2, "Site-wide\nterms")]
    fig.text(0.01, 0.455, "b", fontsize=7.5, fontweight="bold")
    fig.text(0.04, 0.455, "What each dataset carries", fontsize=7.5)
    if COLOUR:
        key = [matplotlib.patches.Patch(color=C["record"], label="Record"),
               matplotlib.patches.Patch(color=C["agreement"], label="Attached agreement"),
               matplotlib.patches.Patch(color=C["sitewide"], label="Site-wide terms"),
               matplotlib.patches.Patch(color=LIGHT, label="Not stated or does not apply")]
    else:
        key = [matplotlib.patches.Patch(color=BLACK, label="Stated or applies"),
               matplotlib.patches.Patch(color=LIGHT, label="Not stated or does not apply")]
    fig.legend(handles=key, loc="lower left", bbox_to_anchor=(0.30, 0.437), ncol=len(key), frameon=False, fontsize=7,
               handlelength=1.2, columnspacing=1.2)
    layer_col = [C["record"]] * 7 + [C["agreement"]] * 2 + [C["sitewide"]]
    x0, w, gap = 0.30, 0.145, 0.03
    for j, repo in enumerate(order):
        a = fig.add_axes([x0 + j * (w + gap), 0.09, w, 0.30], label=f"b{repo}")
        d = df[df.repo == repo]
        for i, (it, lab), col in zip(ys, items, layer_col):
            k = int((d[it] == 1).sum())
            p = 100 * k / len(d)
            a.barh(i, 100, color=LIGHT, height=0.72)
            web_only = repo == "OpenNeuro" and it == "reid_platform"
            if web_only:  # applies only to downloads through the website: hatched, not a solid bar (30 Nov 2026)
                a.barh(i, p, color="white", hatch="////", edgecolor=col, lw=0.6, height=0.72)
            else:
                a.barh(i, p, color=col, height=0.72)
            inside = p > 70
            lab_k = f"{k:,}" + ("*" if web_only else "")  # * website downloads only (caption)
            # text stays black; bars long enough to hold it are only the agreement and site-wide colours (orange,
            # reddish purple) and the hatched bar, on which black reads; no box, so the bar keeps its full length
            a.text(p - 2 if inside else p + 2, i, lab_k, va="center", ha="right" if inside else "left",
                   fontsize=7, color=BLACK)
        a.set_ylim(ys[-1] + 0.5, -0.5)
        a.set_xlim(0, 100)
        a.set_xticks([0, 50, 100])
        a.set_title(repo, fontsize=7.5, pad=3)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.set_yticks(ys, [l for _, l in items] if j == 0 else [""] * len(items))
        if j == 0:
            for y, t in groups:
                tr = matplotlib.transforms.blended_transform_factory(fig.transFigure, a.transData)
                a.text(0.04, y, t, transform=tr, fontsize=7, fontweight="bold", va="center")
    fig.text(x0 + 2 * (w + gap) - gap / 2, 0.008, "Datasets (%); the numbers are counts", ha="center", fontsize=7.5)
    audit(fig)
    fig.savefig(OUT + "fig1_where_conditions_live.png", dpi=DPI)
    fig.savefig(OUT + "fig1_where_conditions_live.pdf")


def fig2(on, years):
    fig = plt.figure(figsize=(W_MM * MM, 62 * MM), dpi=DPI)
    fig.text(0.01, 0.93, "a", fontsize=7.5, fontweight="bold")
    fig.text(0.035, 0.93, "OpenNeuro datasets by country of origin", fontsize=7.5)
    # a: EU/EEA and US side by side, as in the grouped bars of Tedersoo et al. 2021; intervals in Supplementary Table S2.
    # The rare items get their own axis (0-12%), so that they are visible (30 Nov 2026, after review).
    common = [("pd", "Public\ndomain"), ("ethics_doc", "Ethics\napproval"), ("text_consent_any", "Consent\nmentioned")]
    rare = [("text_consent_sharing", "Consent\nto sharing"), ("text_future_scope", "Scope of\nfuture use"),
            ("text_withdrawal", "With-\ndrawal")]
    ax = fig.add_axes([0.07, 0.24, 0.235, 0.58], label="a1")
    ax2 = fig.add_axes([0.345, 0.24, 0.215, 0.58], label="a2")
    for axis, items, top, step in [(ax, common, 112, 2), (ax2, rare, 12, 0.25)]:
        for grp, col, dx in [("EU/EEA", C["eu"], -0.2), ("US", C["us"], 0.2)]:
            d = on[on.grp == grp]
            for i, (it, lab) in enumerate(items):
                k, m = int(d[it].sum()), len(d)
                p = 100 * k / m
                lo, hi = proportion_confint(k, m, method="wilson")  # 95% Wilson interval
                axis.bar(i + dx, p, width=0.38, color=col, label=f"{grp} (n = {m})" if i == 0 else None)
                axis.errorbar(i + dx, p, yerr=[[p - 100 * lo], [100 * hi - p]], fmt="none", ecolor=BLACK,
                              elinewidth=0.6, capsize=1.5, capthick=0.6)
                axis.text(i + dx, 100 * hi + step, f"{p:.1f}" if p < 10 else f"{p:.0f}", ha="center", fontsize=7)
        axis.set_xticks(range(len(items)), [l for _, l in items])
        axis.tick_params(axis="x", length=0)
        axis.set_ylim(0, top)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax2.set_yticks([0, 5, 10])
    ax.set_ylabel("Datasets (%)")
    ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.2)
    fig.text(0.585, 0.93, "b", fontsize=7.5, fontweight="bold")
    fig.text(0.61, 0.93, "Open-access papers that name an OpenNeuro dataset", fontsize=7.5)
    bx = fig.add_axes([0.64, 0.17, 0.33, 0.64], label="b")
    yrs = years.index.astype(int)
    bx.bar(yrs, years["size"], color=C["allpapers"], width=0.7, label="All papers")
    bx.bar(yrs, years["sum"], color=C["ml"], width=0.7, label="Machine-learning terms")
    for y, s, t in zip(yrs, years["sum"], years["size"]):
        bx.text(y, t + 4, f"{100 * s / t:.0f}%", ha="center", fontsize=7)
    bx.set_xticks(yrs, [str(y) if y < 2026 else "2026*" for y in yrs])
    bx.set_ylabel("Papers")
    bx.set_ylim(0, years["size"].max() * 1.18)
    bx.legend(frameon=False, fontsize=7, loc="upper left")
    audit(fig)
    fig.savefig(OUT + "fig2_origin_and_reuse.png", dpi=DPI)
    fig.savefig(OUT + "fig2_origin_and_reuse.pdf")


def fig3():
    """Recording by half-year of creation with the fitted segmented regression, in the form of the interrupted time
    series tutorial of Bernal et al. 2017: observed shares as points, model predictions as lines, the period after
    the break shaded. Odds ratios are in the text and Supplementary Table S3 (field_effect.py)."""
    import statsmodels.formula.api as smf
    import field_effect as FE
    df = FE.table()
    brk = pd.Timestamp("2020-11-17")
    # observed shares in six-month windows anchored at the break, so that no window straddles it (after review);
    # windows with fewer than 30 datasets are not drawn
    half = pd.Timedelta(days=182.625)
    k0 = int(np.floor((df.created.min() - brk) / half))
    k1 = int(np.ceil((df.created.max() - brk) / half))
    rows = []
    for k in range(k0, k1):
        a, b = brk + k * half, brk + (k + 1) * half
        g = df[(df.created >= a) & (df.created < b)]
        if len(g) >= 30:
            mid = a + (b - a) / 2
            row = dict(x=mid.year + (mid.dayofyear - 0.5) / (366 if mid.is_leap_year else 365), n=len(g))
            for c in ["ethics_field", "funding_field", "ethics_text_only", "consent_sharing"]:
                lo, hi = proportion_confint(int(g[c].sum()), len(g), method="wilson")
                row.update({c: 100 * g[c].mean(), c + "_lo": 100 * lo, c + "_hi": 100 * hi})
            rows.append(row)
    tr = pd.DataFrame(rows)
    yr = tr.x
    d = df.assign(t=(df.created - brk).dt.days / 365.25)
    d["post"] = (d.t >= 0).astype(int)
    d["t_post"] = d.t * d.post
    bx, bids = 2020 + 321 / 366, 2020 + 104 / 366
    fig = plt.figure(figsize=(W_MM * MM, 80 * MM), dpi=DPI)
    # second series of each panel drawn with open squares, so the two read apart without colour
    panels = [("a", "Structured fields", 85, [("ethics_field", "Ethics approval, field", C["ethics"], "o", True),
                                              ("funding_field", "Funding, field", C["funding"], "s", False)], 0.07),
              ("b", "Free text, and consent to sharing", 16,
               [("ethics_text_only", "Ethics approval, free text only", C["textonly"], "o", True),
                ("consent_sharing", "Consent to sharing (no field)", C["consent"], "s", False)], 0.405)]
    print(f"  fig3 windows: {len(tr)}, datasets per window {int(tr.n.min())}-{int(tr.n.max())}")
    for letter, title, ymax, series, x in panels:
        # the axis reaches the highest interval bound, so that no interval is clipped (27 Nov 2026, after review)
        ymax = max(ymax, float(np.ceil(max(tr[y + "_hi"].max() for y, *_ in series) / 2) * 2 + 1))
        ax = fig.add_axes([x, 0.12, 0.27, 0.56], label=letter)
        fig.text(x - 0.06, 0.93, letter, fontsize=7.5, fontweight="bold")
        fig.text(x - 0.035, 0.93, title, fontsize=7.5)
        ax.axvspan(bx, 2027, color="#EFEFEF", lw=0)
        ax.axvline(bids, color="#999999", lw=0.6, ls=":")
        ax.text(bx + 0.12, ymax * 0.97, "After the\nOpenNeuro entry", fontsize=7, va="top")
        ax.text(bids - 0.08, ymax * 0.97, "BIDS", fontsize=7, va="top", ha="right")
        handles = []
        for y, lab, c, mk, filled in series:
            m = smf.logit(f"{y} ~ t + post + t_post", data=d.assign(**{y: d[y].astype(int)})).fit(disp=0)
            for a0, a1 in [(2017.5, bx - 1e-6), (bx, 2026.95)]:
                xs = np.linspace(a0, a1, 60)
                tt = xs - bx
                pr = m.predict(pd.DataFrame(dict(t=tt, post=(tt >= 0).astype(int), t_post=tt * (tt >= 0))))
                ax.plot(xs, 100 * pr, color=c, lw=1)
            dx = -0.04 if filled else 0.04  # small offset so that the two intervals of a window do not overlap
            # caps as in Fig. 2a and 3c (1 Dec 2026); clip guards against rounding when the share is 0
            ax.errorbar(yr + dx, tr[y], yerr=[(tr[y] - tr[y + "_lo"]).clip(lower=0), (tr[y + "_hi"] - tr[y]).clip(lower=0)],
                        fmt="none", ecolor=c, elinewidth=0.6, capsize=1.5, capthick=0.6)
            ax.plot(yr + dx, tr[y], mk, color=c, mfc=c if filled else "white", ms=3, mew=0.8, ls="none")
            handles.append(matplotlib.lines.Line2D([], [], color=c, marker=mk, mfc=c if filled else "white", ms=3,
                                                   mew=0.8, lw=1, label=lab))
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(x - 0.01, 0.70), ncol=1, frameon=False, fontsize=7,
                   handlelength=1.8)
        ax.set_xlim(2017.5, 2026.95)
        ax.set_ylim(0, ymax)
        ax.set_xticks(range(2018, 2027, 2))
        ax.set_ylabel("Datasets (%)")
    # c: the three 217-day windows around the two dates, ethics field at first deposit and in the latest snapshot
    # (30 Nov 2026, second review: the abstract and the text rest on this comparison)
    # first-snapshot fields written by field_effect_sensitivity.py, so that no raw record is needed (1 Dec 2026)
    first = pd.read_csv("openneuro_first_snapshot_fields.csv", dtype={"id": str})
    f = df.merge(first, on="id", how="left")
    f = f[f.ethics_first.notna()].copy()
    f["ethics_first"] = f.ethics_first.astype(str).isin(["True", "1", "1.0"])
    span = brk - pd.Timestamp("2020-04-14")
    edges = [pd.Timestamp("2020-04-14") - span, pd.Timestamp("2020-04-14"), brk, brk + span]
    labels = ["Before\nBIDS", "BIDS to\nentry", "After\nentry"]
    cx = fig.add_axes([0.765, 0.12, 0.215, 0.56], label="c")
    fig.text(0.705, 0.93, "c", fontsize=7.5, fontweight="bold")
    fig.text(0.73, 0.93, "Ethics field, three windows of 217 days", fontsize=7.5)
    for j, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
        g = f[(f.created >= a0) & (f.created < a1)]
        for col, dx, filled in [("ethics_first", -0.19, True), ("ethics_field", 0.19, False)]:
            k, n = int(g[col].astype(bool).sum()), len(g)
            lo, hi = proportion_confint(k, n, method="wilson")
            cx.bar(j + dx, 100 * k / n, width=0.36, color=C["ethics"] if filled else "white", edgecolor=C["ethics"], lw=0.8)
            cx.errorbar(j + dx, 100 * k / n, yerr=[[100 * k / n - 100 * lo], [100 * hi - 100 * k / n]], fmt="none",
                        ecolor=BLACK, elinewidth=0.6, capsize=1.5, capthick=0.6)
            cx.text(j + dx, 100 * hi + 1.2, f"{k}/{n}", ha="center", va="bottom", rotation=90, fontsize=7)
    cx.set_xticks(range(3), labels)
    cx.tick_params(axis="x", length=0)
    cx.set_ylim(0, 56)
    cx.set_ylabel("Datasets (%)")
    fig.legend(handles=[matplotlib.patches.Patch(facecolor=C["ethics"], edgecolor=C["ethics"], label="At first deposit"),
                        matplotlib.patches.Patch(facecolor="white", edgecolor=C["ethics"], label="Latest snapshot")],
               loc="lower left", bbox_to_anchor=(0.725, 0.70), ncol=1, frameon=False, fontsize=7, handlelength=1.2)
    audit(fig)
    fig.savefig(OUT + "fig3_slot_and_recording.png", dpi=DPI)
    fig.savefig(OUT + "fig3_slot_and_recording.pdf")


if __name__ == "__main__":
    df = A.load()
    tab = pd.read_csv("results_by_repo.csv")
    fig1(df, tab)
    c = pd.read_csv("coded_with_country.csv", keep_default_na=False)[["repo", "id", "country_final"]]
    on = df[df.repo == "OpenNeuro"].merge(c, on=["repo", "id"], how="left")
    on["grp"] = np.where(on.country_final.isin(A.EU), "EU/EEA", np.where(on.country_final == "US", "US", "other"))
    on["pd"] = on.access_model == "open, public domain"
    r = pd.read_csv("reuse_mentions_coded.csv", keep_default_na=False)
    r = r[r.accession.isin(set(df.id))].drop_duplicates("paper")  # datasets in the audited corpus
    r = r[r.year.astype(str).str.isdigit()]
    r["year"] = r.year.astype(int)
    years = r[r.year >= 2019].groupby("year").ai.agg(["sum", "size"])
    fig2(on, years)
    fig3()  # needs field_effect.py outputs
