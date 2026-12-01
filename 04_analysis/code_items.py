"""Code every dataset from the four repositories with one codebook.

Two levels are kept apart:
  text_*   what the dataset's own record says (README, description, metadata)
  terms_*  what the licence or data use agreement attached to it imposes
Output: coded.csv (one row per dataset, all repositories).
"""
import csv
import json
import os
import re

# Revised 25 Nov 2026 after the second inclusion check: the singular "cat" is not a species word here (it matched
# "stim cat" for stimulus category and a ".cat" e-mail domain); "cats" stays.
# ds001818 ("CAT Faces MRI experiment", no README), which this change brings in, was checked by the first author
# against its files (log entry 32) and kept.
AN = r"\b(mice|mouse|rats?|rodents?|macaques?|monkeys?|marmosets?|primates?|zebrafish|ferrets?|pigs?|piglets?|sheep|dogs?|cats|songbirds?|zebra finch(es)?|drosophila|c\. elegans|non-?human)\b"
HUMAN = r"\b(participants?|volunteers?|patients?|healthy (adults?|controls?|subjects?)|human subjects?|children|adolescents?|infants?|men|women)\b"
# Scope (decided 25 Nov 2026): the audit covers datasets that record the brain of living human participants.
# A dataset counts when its structured modality field names a brain recording, or, where that field names only
# behaviour (or is empty, outside OpenNeuro), when its text does. Eye tracking, muscle or skin signals, behaviour and brain stimulation without a
# recording do not count.
BRAIN_FIELD = {"mri", "eeg", "ieeg", "meg", "nirs", "pet", "bold", "t1w", "t2w", "dwi", "fieldmap", "mrs", "sbref", "t1map",
               "electrophysiological approach"}
BRAIN_TEXT = (r"\b(eeg|meg|fmri|mri|bold|dwi|dti|diffusion.weighted|pet|ieeg|ecog|seeg|intracranial|nirs|fnirs"
              r"|electroencephalogra\w*|magnetoencephalogra\w*|electrocorticogra\w*|magnetic resonance|neuroimaging"
              r"|electrophysiolog\w*|patch.?seq|patch.?clamp|single.?units?|local field potentials?|event.related potentials?"
              r"|erps?|spectroscopy|intracortical|microelectrodes?|spiking)\b"
              r"|fmriprep|mriqc|freesurfer"
              r"|\bneural (activity|recordings?|data|responses|correlates|systems|mechanisms|signals?)\b"
              r"|\bbrain (activity|responses|imaging|scans?)\b")


# Brain only (30 Nov 2026, log entry 66). The scope decided on 25 Nov was the brain; the rule above reads MRI or EEG
# of the spinal cord as a brain record. Every dataset of the corpus whose title or record named the spinal cord, a
# peripheral nerve, the retina or a cochlear implant was listed by inclusion_sensitivity.py and read by the first
# author; those judged not to record the brain are left out here. The judgments as entered and the revisions
# (undecided datasets kept) are read from the completed sheet and the revision record.
SCOPE_SHEET = "../05_validation/completed/brain_scope_sheet_2026-11-30_completed.xlsx"
SCOPE_REV = "../05_validation/completed/judgment_revisions_2026-11-30.csv"


def not_brain_by_reading():
    from openpyxl import load_workbook
    rows = list(load_workbook(SCOPE_SHEET, read_only=True)["Judgment"].iter_rows(values_only=True))
    head = rows[0]
    i_no, i_id, i_v = head.index("No"), head.index("Dataset"), head.index("Brain recorded")
    val = {str(r[i_no]): [r[i_id], "" if r[i_v] is None else str(r[i_v]).strip()] for r in rows[1:]}
    with open(SCOPE_REV, newline="") as fh:
        for rev in csv.DictReader(fh):
            if rev["sheet"] == SCOPE_SHEET.split("/")[-1]:
                assert val[rev["No"]] == [rev["dataset"], rev["before"]], rev
                val[rev["No"]][1] = rev["after"]
    assert all(v in ("0", "1") for _, v in val.values()), "undecided brain-scope judgment left"
    return {ds for ds, v in val.values() if v == "0"}

# Group-level maps (decided 25 Nov 2026): the audit covers individual-level recordings. In EBRAINS, atlases and
# probability or parcellation maps built from many participants share no single participant's data and are left out,
# unless the title says the data are per subject ("... data of ... in the X atlas", "subject-specific", "individual").
# OpenNeuro (BIDS, one folder per participant), DANDI and the Donders collections hold individual-level data by
# design, so the rule is applied to EBRAINS only.
# "functional map" and "subregions" added 25 Nov 2026 after the second inclusion check (group-level maps whose
# titles carried none of the first words).
GROUP_MAP = r"\batlas(es)?\b|probability maps?|functional maps?|\bsubregions\b|probabilistic (maps?|atlas(es)?)|maximum probability maps?|\bparcellations?\b(?!.based)"
INDIVIDUAL = r"\bin the [\w\-]+ atlas\b|subject.specific|\bindividual\b"


def individual_level(repo, title):
    t = str(title).lower()
    return not (repo == "EBRAINS" and re.search(GROUP_MAP, t) and not re.search(INDIVIDUAL, t))


def brain_record(repo, modality, title, text):
    """True when the dataset records the nervous system (see BRAIN_FIELD and BRAIN_TEXT)."""
    m = str(modality or "").lower()
    if repo in ("OpenNeuro", "DANDI"):
        parts = {x.strip() for x in re.split(r"[+;]", m) if x.strip()}
        if parts & BRAIN_FIELD:
            return True
        if repo == "OpenNeuro" and not parts:
            return True  # a neuroimaging archive: an empty modality field is not taken as evidence of behaviour only
        return bool(re.search(BRAIN_TEXT, (str(title) + " " + str(text)[:3000]).lower()))
    return bool(re.search(BRAIN_TEXT, (m + " " + str(title) + " " + str(text)[:3000]).lower()))


DONDERS_PEOPLE = (r"\b(participants?|volunteers?|patients?|subjects?|listeners?|speakers?|observers?|readers?|adults?"
                  r"|children|adolescents?|infants?|individuals?|people|persons?|humans?|healthy (adults?|controls?))\b"
                  r"|\beeg\b|\bmeg\b|\bfmri\b|\bmri\b|eye.?track|questionnaires?|behaviou?ral (data|experiment|task)")
SHARE = r"shar|public|releas|distribut|deposit|upload|made available|openneuro|repositor|database|open access|secondary|future"
RULES = {
    "ethics": r"\bethic\w*|\bethique|ethik|etik|\bIRB\b|institutional review board|review board|declaration of helsinki|helsinki declaration|\bMETC\b|(?-i:\bCMO\b)|(?-i:\bCPP\b)|human (subjects|investigation|research) committee|protection of persons|(study|protocol) was approved|approved the (study|protocol)|under the approval of",
    "consent_any": r"consent",
    "commercial": r"commercial",
    "deid": r"defac|de-?identif|anonymi[sz]|pseudonymi[sz]|skull[- ]?strip",
    "reid_ban": r"re-?identif\w*|attempt to (identify|contact)|establish the identity",
    "dua_text": r"data use agreement|\bDUA\b|terms of use|data usage agreement|data user agreement",
}
EU = {"AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV",
      "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE", "IS", "LI", "NO"}


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?;])\s+|\n+", text.lower()) if s.strip()]


def text_items(text):
    t = text.lower()
    ss = sentences(text)
    row = {f"text_{k}": bool(re.search(p, text, re.I)) for k, p in RULES.items()}
    row["text_consent_sharing"] = any(
        (re.search(r"consent", s) or re.search(r"agreed to|gave (their )?permission", s)) and re.search(SHARE, s)
        for s in ss)
    row["text_future_scope"] = any(
        re.search(r"consent", s) and re.search(r"future|secondary|re-?use|broad|any (research|purpose)|other (research|studies)", s)
        for s in ss)
    row["text_withdrawal"] = any(
        re.search(r"withdr[ae]w", s) and re.search(r"data|consent|remov|delet|request", s) and not re.search(r"drug|alcohol|nicotine|opioid|caffeine|antidepress|medication", s)
        for s in ss)
    return row


def licence_class(lics, access):
    """Map licence strings and access status to an access model."""
    L = " ".join(lics).lower()
    A = " ".join(access).lower()
    dua = bool(re.search(r"human data|\bdua\b|data.use.agreement", L))  # word boundary added 30 Nov 2026 ("individual")
    if "embargo" in A or "closed" in A or ("restricted" in A and not dua):
        return "closed or embargoed"
    if "controlled" in A or dua:
        return "registered or controlled"
    # "creative commons zero" added 30 Nov 2026 (after review): Donders and EBRAINS spell CC0 out in full, and 28
    # datasets had fallen through to the attribution branch below
    if re.search(r"cc0|cco|pddl|ppdl|public domain|creative commons zero", L) or L.strip() == "pd":
        return "open, public domain"
    if re.search(r"-nc|non.?commercial", L):
        return "open, non-commercial"
    # "open ?data ?commons", "open database" and "general public license" added 6 Nov 2026: Donders spells
    # ODbL, ODC-By and GNU GPL out in full, and these 14 collections had been coded "unstated".
    if re.search(r"cc.?by|creative commons|odbl|\bodc\b|open ?data ?commons|open database|\bgpl\b|general public license|\bmit\b|apache", L):  # word boundaries 30 Nov 2026 ("permit")
        return "open, attribution"
    return "unstated"


# Terms imposed by the licence or data use agreement attached to the dataset, read from the
# agreement texts (policy/). Site-wide terms of each platform are coded separately (platform_terms.py).
# Corrected 6 Nov 2026 after rereading the texts: RU-HD-SU-1.0 has no deletion clause, and RU-RA-DUA-1.0
# only requires that use stop on termination (one copy may be retained), so neither counts as deletion.
# withdrawal_propagates: the user must stop use and delete data when a participant withdraws
# (RUMC-RA-DUA-1.0, clause on SUBJECT withdrawal); no other agreement has such a clause.
# RUMC-RA-DUA-1.0 ethics_required set to 0 (6 Nov 2026): its ethics clause is a warranty by the PROVIDER,
# not a requirement on the user. RU-RA-DUA-1.0 and 2.1 keep 1 (clause 18, user's assurance of ethics review).
DUA_TERMS = {  # reid_ban, no_redistribution, ethics_required, deletion_required, purpose_limited, withdrawal_propagates
    "ru-di-hd-1.0": (1, 1, 1, 0, 0, 0), "ru-di-hd-1.1": (1, 1, 1, 0, 0, 0),
    "ru-hd-1.1": (1, 1, 1, 0, 0, 0), "ru-hd-2.0": (1, 1, 1, 1, 0, 0),
    "ru-hd-su-1.0": (1, 1, 1, 0, 1, 0), "ru-hd-su-2.0": (1, 1, 1, 1, 1, 0),
    "ru-ra-dua-1.0": (1, 1, 1, 0, 1, 0), "ru-ra-dua-2.1": (1, 1, 1, 1, 1, 0), "rumc-ra-dua-1.0": (1, 1, 0, 1, 1, 1),
    "ebrains_data_use_agreement": (1, 1, 0, 1, 0, 0),  # EBRAINS DUA v1.0, clauses 2.3, 2.5, 2.7
    "ru-di-nh-1.0": (0, 1, 1, 0, 0, 0),  # non-human or non-identifiable human data: clauses 1 and 2 (added 25 Nov 2026)
}


RU_NAMES = {  # licence names as DataCite gives them -> agreement version
    "donders institute - human data 1.0": "ru-di-hd-1.0", "donders institute - human data 1.1": "ru-di-hd-1.1",
    "radboud university - human data 1.1": "ru-hd-1.1", "radboud university - human data 2.0": "ru-hd-2.0",
    "human data - scientific use 1.0": "ru-hd-su-1.0", "human data - scientific use 2.0": "ru-hd-su-2.0",
    "donders institute - non-human data 1.0": "ru-di-nh-1.0",
}


def terms(lics, access):
    L = " ".join(lics).lower()
    for name, key in RU_NAMES.items():
        if name in L:
            L += " " + key
    t = [0, 0, 0, 0, 0, 0]
    for key, v in DUA_TERMS.items():
        if key in L.replace(" ", "-") or key in L:
            t = [max(a, b) for a, b in zip(t, v)]
    nc = int(bool(re.search(r"-nc|non.?commercial", L)))
    return dict(terms_reid_ban=t[0], terms_no_redistribution=t[1], terms_ethics_required=t[2],
                terms_deletion=t[3], terms_purpose_limited=t[4], terms_withdrawal=t[5], terms_noncommercial=nc)


def openneuro(rec):
    s = rec.get("latestSnapshot") or {}
    d = s.get("description") or {}
    mods = [m.lower() for m in (s.get("summary") or {}).get("modalities") or []]
    ethics = [str(x) for x in d.get("EthicsApprovals") or [] if str(x).strip().lower() not in {"", "n/a", "na", "none", "-"}]
    text = "\n".join([s.get("readme") or "", *ethics, str(d.get("Acknowledgements") or ""), str(d.get("Funding") or "")])
    # Revised 25 Nov 2026 after the inclusion check. Underscores and hyphens no longer hide a species word
    # ("Mouse_rest_anesthesia"). The words that keep a dataset whose text also names an animal are those of the first
    # rule plus "volunteer", read after "non-human" and the BIDS file names participants.tsv/.json are removed. Phantom scans (named so in the title, not phantom limb)
    # and placeholder datasets are not data from participants.
    name = re.sub(r"[_\-]", " ", (d.get("Name") or "").lower())
    head = name + " " + re.sub(r"[_\-]", " ", (s.get("readme") or "")[:1500].lower())
    people = bool(re.search(r"\bhuman\b|participants|\bvolunteers?\b",
                            re.sub(r"non\s?human|participants\.(tsv|json)", " ", head)))  # BIDS file names are not people
    animal = (bool(re.search(AN, head)) and not people) \
        or bool(re.search(r"iacuc|animal care|animal welfare|animal experiment",
                          re.sub(r"human and animal experimentation", " ", " ".join(ethics).lower())))
    # a committee for "Human and Animal Experimentation" (e.g. Universitat Autonoma de Barcelona) reviews human
    # studies too, so its name is not read as an animal study (25 Nov 2026, after the second inclusion check)
    not_data = (bool(re.search(r"\bphantoms?\b(?!\s+limb)", name)) and not people) \
        or "this is a placeholder dataset" in head
    animal = animal or not_data
    lic = d.get("License") or ""
    # version: the snapshot whose README and dataset_description.json were read (added 27 Nov 2026)
    return dict(repo="OpenNeuro", id=rec["id"], version=s.get("tag") or "", year=int(rec["created"][:4]), name=d.get("Name") or "",
                human=not animal, live=not animal, modality="+".join(mods), licence=lic,
                access="open", ethics_field=bool(ethics), text=text,
                access_model=licence_class([lic] if lic else [], ["open"]) if lic else "open, public domain",
                **terms([lic], []))


def dandi(rec):
    sp = " ".join((x.get("name", "") + " " + x.get("identifier", "")) for x in ((rec.get("assetsSummary") or {}).get("species") or []))
    human = "homo sapiens" in sp.lower() or "9606" in sp
    # Revised 25 Nov 2026 after the inclusion check: a Homo sapiens tag also marks organoids, cell lines and
    # cultured cells, and sits beside mouse or rat tags in animal studies. Such dandisets count as human only when
    # their name or description speaks of people.
    about = ((rec.get("name") or "") + " " + (rec.get("description") or "")).lower()
    if re.search(r"organoids?|\bhek\b|hek ?293|cell lines?|stem cells?|ipsc|pluripotent|cultured|in vitro", about):
        human = False
    elif human and re.search(r"mus musculus|rattus|macaca|danio|drosophila", sp.lower()) \
            and not re.search(HUMAN + r"|\bhumans?\b|neurosurg|epilep", about):
        human = False
    lics = [x.replace("spdx:", "") for x in rec.get("license") or []]
    acc = [a.get("status", "") for a in rec.get("access") or []]
    eth = json.dumps(rec.get("ethicsApproval") or [])
    text = "\n".join([rec.get("description") or "", eth, " ".join(str(k) for k in rec.get("keywords") or [])])
    return dict(repo="DANDI", id=rec["identifier"], version="draft", year=int((rec.get("dateCreated") or "0000")[:4]), name=rec.get("name") or "",
                human=human, live=human, modality="+".join(a.get("name", "") for a in ((rec.get("assetsSummary") or {}).get("approach") or [])),
                licence=";".join(lics), access=";".join(acc), ethics_field=bool(rec.get("ethicsApproval")), text=text,
                access_model=licence_class(lics, acc), **terms(lics, acc))


RESECTED = (r"surgically resected|resected (brain )?tissue|temporal (lobe )?resections? of|neurosurgical (resection|tissue)"
            r"|tissue (obtained|resected) (from|during) (neuro)?surgery")
POSTMORTEM = r"post-?mortem|cytoarchitect|histolog|autoradiograph|cryosection|silver stain|receptor architecture|myeloarchitect|immunohisto|chemoarchitect|tissue section|blockface|polarized light imaging|\bbigbrain\b|probabilistic (map|atlas)|maximum probability map|cortical areas?\b.*\bmaps?\b"


def ebrains(rec):
    f = rec.get("fields") or {}
    val = lambda k: " ".join(str(x.get("value", "")) if isinstance(x, dict) else str(x)
                             for x in (f.get(k) if isinstance(f.get(k), list) else [f.get(k)]) if x)
    desc = val("description")
    tech = val("technique") + " " + val("experimentalApproach") + " " + val("keywords") + " " + val("preparation")
    acc = val("accessibility")
    li = f.get("license_info") or {}
    lic = val("license_info") + " " + (li.get("url", "") if isinstance(li, dict) else "")
    title = rec.get("title") or ""
    prep = val("preparation").lower()
    dd = f"raw/ebrains_dd/{rec['id']}.txt"
    descriptor = open(dd, errors="ignore").read() if os.path.exists(dd) else ""
    # Tissue resected during surgery from living patients is in scope (Methods, Inclusion), although EBRAINS lists
    # its preparation as in vitro or ex vivo (corrected 26 Nov 2026 after review; two datasets).
    resected = bool(re.search(RESECTED, (title + " " + desc + " " + descriptor).lower()))
    if "in vivo" in prep:
        live = True
    elif re.search(r"post mortem|post-mortem|ex vivo|in vitro|in silico", prep):
        live = resected
    else:
        pm = bool(re.search(POSTMORTEM, (title + " " + desc + " " + tech).lower()))
        live = (not pm and bool(re.search(HUMAN + r"|in vivo|healthy|subjects", (title + " " + desc).lower()))) or resected
    text = "\n".join([desc, val("embargo"), descriptor])
    year = int((val("releasedAt") or "0000")[:4] or 0)
    return dict(repo="EBRAINS", id=rec["id"], version="Knowledge Graph dataset version (id)", year=year, name=title, human=True, live=live, modality=tech[:200],
                licence=lic, access=acc, ethics_field=False, text=text,
                access_model=licence_class([lic], [acc]), **terms([lic], [acc]))


def donders(rec):
    a = rec["attributes"]
    rights = [x.get("rights", "") for x in a.get("rightsList") or []]
    lics = [r for r in rights if "access" not in r.lower()]
    acc = [r for r in rights if "access" in r.lower()]
    desc = "\n".join(x.get("description", "") for x in a.get("descriptions") or [])
    subj = " ".join(s.get("subject", "") for s in a.get("subjects") or [])
    title = " ".join(t.get("title", "") for t in a.get("titles") or [])
    L = " ".join(lics).lower()
    # Revised 25 Nov 2026 after the inclusion check. RU-DI-NH-1.0 is the agreement "for non-human or non-identifiable
    # human data", so it no longer excludes a collection. A collection counts as human when it carries a human-data
    # agreement, or when its text speaks of people or of recordings from people and names no animal, or when its
    # title names humans next to an animal species.
    hum_lic = ("human data" in L and "non-human" not in L) or "ra-dua" in L
    blob = (title + " " + desc + " " + subj).lower()
    people = re.search(DONDERS_PEOPLE, blob)
    animal = re.search(AN.replace(r"|non-?human", ""), blob)
    human = bool(hum_lic or (people and not animal) or (animal and re.search(r"\bhumans?\b|participants", title.lower())))
    return dict(repo="Donders", id=a["doi"], version="DataCite record (DOI)", year=int(a.get("publicationYear") or 0), name=title,
                human=human, live=human, modality=subj[:200], licence=";".join(lics), access=";".join(acc),
                ethics_field=False, text=desc,
                access_model=licence_class(lics, acc), **terms(lics, acc))


def load(name):
    return json.load(open(f"raw/{name}.json"))["records"]


if __name__ == "__main__":
    rows = []
    for rec in load("openneuro"):
        rows.append(openneuro(rec))
    for rec in load("dandi"):
        rows.append(dandi(rec))
    for rec in load("ebrains_slim"):
        rows.append(ebrains(rec))
    for rec in load("donders"):
        if "/DSC_" in (rec["attributes"].get("url") or ""):
            rows.append(donders(rec))
    not_brain = not_brain_by_reading()
    for r in rows:
        r.update(text_items(r["text"]))
        r["text_chars"] = len(r["text"])
        r["ethics_doc"] = r["ethics_field"] or r["text_ethics"]
        r["brain"] = brain_record(r["repo"], r["modality"], r["name"], r["text"]) and r["id"] not in not_brain
        r["individual"] = individual_level(r["repo"], r["name"])
    keys = [k for k in rows[0] if k != "text"] + ["text"]
    with open("coded.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(len(rows))
