"""Site-wide terms of each repository: the third layer of conditions.

Layer 1, the dataset record (text_* in coded.csv), and layer 2, the licence or agreement attached to a
dataset (terms_* in coded.csv), vary by dataset. Layer 3 applies to every dataset a platform serves, so
it is coded once per repository from the texts kept in policy/platform_terms_2026-11-05/ (sources and
versions in the README there). Coded 6 Nov 2026 by reading those texts; nothing here is inferred.

reid_ban_sitewide      the site-wide terms forbid users to re-identify participants
uploader_attests       the depositor must affirm consent or ethics permission for sharing (content not shown to users)
withdrawal_to_users    a participant's withdrawal obliges users who already hold the data to stop or delete
"""
import pandas as pd

PLATFORM = [
    dict(repo="OpenNeuro", reid_ban_sitewide=True, uploader_attests=True, withdrawal_to_users=False,
         instrument="Click-through download agreement on the website",
         accepted_by="Clicking 'I Agree' once on the website; stored in the browser (localStorage), no account needed; the user guide also lists Amazon S3, DataLad and the command-line tool as download routes, which do not pass through the website agreement",
         since="2023-11-25 (first commit of the agreement)",
         gaps="Not found in the command-line download code or its README; S3 and DataLad/git downloads do not use the website (user guide read 26 Nov 2026)",
         clause="Users will not attempt to reidentify individuals, will not recontact them, and will notify OpenNeuro staff",
         uploader="Owner has the ethics permissions to share publicly; no HIPAA identifiers; dataset not subject to GDPR; CC0 after a grace period",
         withdrawal="No route found in the terms or FAQ",
         source="OpenNeuro_download-agreement.ts, OpenNeuro_agreement.tsx, OpenNeuro_terms.tsx, OpenNeuro_faq.md"),
    dict(repo="DANDI", reid_ban_sitewide=False, uploader_attests=True, withdrawal_to_users=False,
         instrument="Terms of Use v1.0.1 ('use of DANDI denotes agreement')",
         accepted_by="Use of the site", since="", gaps="",
         clause="No re-identification clause; users must respect the licence",
         uploader="Sensitive personal data must be anonymised or fully consent cleared",
         withdrawal="Withdrawal of a dataset is exceptional, requested by the uploader, and leaves a tombstone page",
         source="DANDI_terms_v1.0.1.md, DANDI_policies_v1.3.0.md"),
    dict(repo="EBRAINS", reid_ban_sitewide=True, uploader_attests=True, withdrawal_to_users=False,
         instrument="Access Policy v1.3 (all users of human datasets); Data Use Agreement v1.0 for registered access",
         accepted_by="EBRAINS account and acceptance of the terms at registration (Access Policy section 4: without an account, only non-human, aggregated or post-mortem human data are public)",
         since="2022-04-20 (Access Policy v1.3)",
         gaps="Public access is limited to aggregated or post-mortem human data",
         clause="Users may not re-identify, or attempt to re-identify, data subjects",
         uploader="Provider documents consent (including to sharing on international infrastructures) and ethics approval",
         withdrawal="Data subjects' requests, including withdrawal of consent, are the data provider's responsibility",
         source="EBRAINS_AISBL_Access_Policy_04_2022_85c8e61216, ../EBRAINS_Data_Provision_Protocol_dfe0dcb104"),
    dict(repo="Donders", reid_ban_sitewide=False, uploader_attests=True, withdrawal_to_users=False,
         instrument="Radboud Data Repository policy v1.0 (2025); user terms set per collection",
         accepted_by="Licence or agreement chosen for each collection", since="2025-03-06 (policy in effect)", gaps="",
         clause="No site-wide re-identification clause; the ban sits in the human-data agreements",
         uploader="Collection manager ensures all necessary rights and consents to deposit and publish",
         withdrawal="Retraction on request when published under a wrong access level, licence or agreement",
         source="RDR_Repository_policy_2025_v6"),
]


def table():
    return pd.DataFrame(PLATFORM)


def add_layer(df):
    """Add the site-wide re-identification ban to a dataset table (one value per repository)."""
    m = {p["repo"]: p["reid_ban_sitewide"] for p in PLATFORM}
    return df.assign(reid_platform=df.repo.map(m).astype(bool))


if __name__ == "__main__":
    t = table()
    t.to_csv("results_platform_terms.csv", index=False)
    print(t[["repo", "reid_ban_sitewide", "uploader_attests", "withdrawal_to_users", "since"]].to_string(index=False))
