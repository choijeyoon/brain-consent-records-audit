# Data and code for: Records of human brain datasets in four public repositories rarely state what participants consented to

Data, judgments and code for the article "Records of human brain datasets in four public repositories rarely state what participants consented to" by Jeyoon Choi (Tohoku University) and Maria Claudia Solarte Vasquez (Tallinn University of Technology). The article citation will be added on publication.

Archived at Zenodo: https://doi.org/10.5281/zenodo.24707498 (all versions; version 1.0.1: https://doi.org/10.5281/zenodo.24959783, version 1.0.0: https://doi.org/10.5281/zenodo.24707499).

Version 1.0.1 (8 December 2026) changes two scripts and no data or result: `tables.py` labels the Table 2 row "Consent to sharing, saying what participants consented to" (was "agreed to") and writes `tables_2026-12-08.md`, and `figures.py` draws the error bars in Fig. 3 with caps. Version 1.0.0 (1 December 2026) is the state of the deposit at the time of the audit.

The audit reads the records and access terms of all 2,173 datasets that contain individual-level recordings of the brain from living human participants in OpenNeuro, DANDI, EBRAINS and the Donders Repository, retrieved on 4 November 2026 (3,710 records were retrieved; the inclusion rules are in `code_items.py`). Every number in the paper is produced by the scripts here from the files here.

## Layout

| Folder | Contents |
|---|---|
| `04_analysis/` | The analysis scripts, the coded dataset tables and every `results_*.csv` cited in the paper. Run all scripts from this folder. |
| `05_validation/completed/` | The completed judgment sheets and the revision records (`judgment_revisions_*.csv`), one row per later change with its reason. |
| `05_validation/generated/` | Script outputs that other scripts read: final labels, codebook-check flags, sentences outside the candidate net, second-coder sample, full-text evidence log (with SHA-256 of each paper text). |
| `05_validation/key_do_not_open/` | Answer keys of the finished inclusion and validation checks (the folder keeps the name the scripts read). |
| `05_validation/scripts/` | Scripts that build the judgment sheets, the codebook check and the agreement statistics. |
| `MANIFEST_third_party.csv` | Third-party texts used by the audit (raw repository records, EBRAINS data descriptors, platform terms and data use agreements), with path, size and SHA-256. These texts are not redistributed. |

## Main files

`04_analysis/coded.csv` has one row per retrieved record (3,710). A dataset is in the audit when `live`, `brain` and `individual` are all true (2,173).

| Column | Meaning |
|---|---|
| `repo`, `id`, `version`, `year`, `name` | Repository, dataset identifier, version read (OpenNeuro snapshot tag; DANDI draft metadata; EBRAINS versioned dataset id; Donders DataCite record), creation year, title |
| `human`, `live`, `brain`, `individual`, `modality` | Human data; living human participants; a recording of the brain; individual-level data (not a group-level map); recording modality |
| `licence`, `access`, `access_model` | Licence or agreement named in the record, access level, and the access model derived from both |
| `terms_*` | Conditions in the licence or agreement attached to the dataset (layer 2), read from the agreement texts |
| `text_*` | Text rules applied to the record (layer 1). For the rare items (consent to sharing, scope of future use, withdrawal, re-identification ban) these are first-pass rule codes only; the final labels are the first author's judgments, applied by `analysis.load()` from `manual_adjudication.py` |
| `text_chars`, `ethics_field`, `ethics_doc` | Length of the record text, the ethics approval field, and ethics approval documented in field or text |

Site-wide terms of each platform (layer 3) are coded in `platform_terms.py`. Country of the depositing institution is in `coded_with_country.csv` (`country_final`, `country_source`). Reuse in the literature is in `reuse_mentions_coded.csv`.

## Reproducing the results

Python 3.11 with the packages in `requirements.txt`.

```bash
cd 04_analysis
python3 final_labels.py      # judgment sheets + revisions -> final labels and validation figures
python3 analysis.py          # estimates and tests (results_*.csv)
python3 platform_terms.py    # site-wide terms
python3 field_effect.py      # field analysis
python3 tables.py            # tables
python3 figures.py           # figures (written to ../01_manuscript/figures/)
```

Steps that read record text (`code_items.py`, `extract_candidates.py` and the sheet builders in `05_validation/scripts/`) need the raw records listed in `MANIFEST_third_party.csv`. The same holds for the parts of `review2_analyses.py`, `manuscript_numbers.py` and `inclusion_sensitivity.py` that search record text (DUO terms, withdrawal and erasure sentences, the Helsinki check, EBRAINS length without the data descriptor, the brain-scope listing), and for `consent_files.py`, which lists dataset files. `results_consent_files.txt` was computed on 27 November 2026, before the corpus was limited to recordings of the brain; the manuscript gives the counts for the final corpus. `results_inclusion_check.csv` holds the first inclusion check (6 November 2026, earlier rules), superseded by `results_inclusion_check2.csv`. `harvest.py` retrieves them again from the repositories, but records change over time; the hashes in the manifest identify the exact versions used.

## Licence

Code: MIT License. Data written by the authors (tables, judgment sheets, results): Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE`.

## Contact

Jeyoon Choi, Institute of Development, Aging and Cancer, Tohoku University (choi.jeyoon.d1@tohoku.ac.jp)
