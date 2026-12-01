"""Manual decisions for the rare items, made by reading every candidate sentence
in the full corpus (candidate_unique.csv, plus a second pass for sharing
statements phrased without "consent"). These replace the automatic codes.

consent_sharing  the record states what participants agreed to about sharing their data
                 (including that some did not agree)
future_scope     the record states the purposes for which later use was consented
withdrawal       the record states whether participants can withdraw data once shared
partial          some participants' data were withheld because they did not consent to sharing
reid_text        the record itself asks users not to re-identify participants
consent_record   a consent form, template or per-participant consent record is deposited
"""
CONSENT_SHARING = {
    # ds003521 and ds004283 added 6 Nov 2026 from the census reading, both as "?" (see UNCERTAIN_SHARING); ds004283
    # removed 27 Nov 2026 after the second look at the second coder's disagreements (consent to publish findings, not
    # to share data; judgment_revisions_2026-11-27.csv)
    # ds002550 added 25 Nov 2026 from the outside-net check, judged 1 by the first author: "One participant didn't sign
    # a sharing data agreement so data of 22 participants are available here" (also in PARTIAL)
    "OpenNeuro": """ds002550 ds003521 ds000117 ds002411 ds002547 ds002603 ds003495 ds003965 ds003568 ds004467 ds004560
        ds004910 ds004934 ds005038 ds005166 ds005346 ds005360 ds005371 ds005754 ds005783 ds006045
        ds006071 ds006248 ds006303 ds006883 ds006948 ds007036 ds007046 ds007179 ds007182 ds007286
        ds007328 ds007369 ds007376 ds007441 ds007738 ds008162 ds008894 ds008968""".split(),
    "Donders": ["10.34973/5752-rf24", "10.34973/dfcs-4194", "10.34973/k7ce-6n58"],
    # 0f03d410: found 2026-11-05 after joining hard-wrapped lines (sentence split across a PDF line break)
    "EBRAINS": ["edf6f787-c36a-484e-8468-d452a5a64758", "0f03d410-70d3-47a4-8057-11331532b2f7"],
    "DANDI": [],
}
FUTURE_SCOPE = {
    # ds007328 removed after the first author's reading (5 Nov 2026): "unrestricted public data sharing"
    # states consent to sharing, not a scope of later use
    "OpenNeuro": ["ds004944", "ds007036"],
    # edf6f787: the reading sheet showed a truncated sentence; with the full sentence ("agreed to the use of
    # their pseudonymized data in research publications, provided that ethical standards were met") the first
    # author kept it as a stated scope of use (6 Nov 2026)
    "EBRAINS": ["edf6f787-c36a-484e-8468-d452a5a64758"],
}
# Judged "?" by the first author (5 Nov 2026): "publication" may mean release of the data or publication
# of results. Excluded from consent_sharing in the main analysis, included in the sensitivity analysis.
# ds006248 settled as consent to sharing on 27 Nov 2026 after the second look at the second coder's disagreements
# ("written informed consent with data acquisition and publication"; review_D sheet No 5)
UNCERTAIN_SHARING = ["edf6f787-c36a-484e-8468-d452a5a64758",
                     # census reading, 6 Nov 2026: "We do not have permission to share raw video data" (whose permission is
                     # not stated); "consent to publish any research findings based on their provided data" (codebook Q1 example)
                     "ds003521"]
WITHDRAWAL = {}
PARTIAL = {
    "OpenNeuro": """ds002550 ds002411 ds003568 ds004467 ds004934 ds005038 ds005166 ds005360 ds005371 ds005754
        ds006045 ds006303 ds006883 ds006948 ds007179 ds007376 ds008894""".split(),
    "Donders": ["10.34973/dfcs-4194", "10.34973/k7ce-6n58"],
}
REID_TEXT = {
    # ds004560 and ds004703 added 6 Nov 2026 from the census reading (users must make no use of an identity discovered
    # inadvertently; data may not be used in any way that disambiguates participant identity)
    "OpenNeuro": "ds002306 ds003720 ds004280 ds004866 ds005531 ds005576 ds005896 ds005901 ds007182 ds004560 ds004703".split(),
    "DANDI": ["DANDI:000954"],
    "Donders": ["10.34973/xrmf-5726"],
}
CONSENT_RECORD = {
    "Donders": ["10.34973/hnmx-v790", "10.34973/zp61-3y60", "10.34973/d7bc-7259", "10.34973/2gy7-qv56",
                "10.34973/8sw5-rv50"],
    "EBRAINS": ["54719155-54c7-4456-8987-36b7d5dce071"],
}
# consent_any false positives: cookie-consent script in a descriptor saved as HTML
CONSENT_ANY_FALSE = ["83181fdf-63ad-4e92-a541-a0af27efda16"]


def flat(d):
    return {i for v in d.values() for i in v}
