"""Joins the two routes to country of origin (jurisdiction.py, jurisdiction_papers.py) to the coded table.

country_final, in order: the first route's country when it came from the ethics field, the README or DANDI
contributor affiliations; else the country of the cited paper's last or first author (OpenNeuro only); else the
first route's country from the funding statement, which names a funder rather than where the data were collected.
Run from 04_analysis after code_items.py:  python3 country_merge.py
Output: coded_with_country.csv
"""
import csv

import pandas as pd

csv.field_size_limit(10 ** 9)

if __name__ == "__main__":
    df = pd.read_csv("coded.csv", keep_default_na=False)
    c = pd.read_csv("country.csv", keep_default_na=False)[["repo", "id", "country", "source"]]
    p = pd.read_csv("country_papers.csv", keep_default_na=False)[["id", "country", "author"]].rename(
        columns={"country": "country_paper"})
    p["repo"] = "OpenNeuro"
    df = df.merge(c, on=["repo", "id"], how="left").merge(p, on=["repo", "id"], how="left").fillna("")
    strong = (df.country != "") & (df.source != "funding")
    paper = ~strong & (df.country_paper != "")
    funding = ~strong & ~paper & (df.country != "")
    df["country_final"] = ""
    df["country_source"] = ""
    df.loc[strong | funding, "country_final"] = df.country
    df.loc[strong | funding, "country_source"] = df.source
    df.loc[paper, "country_final"] = df.country_paper
    df.loc[paper, "country_source"] = "paper_" + df.author
    df.to_csv("coded_with_country.csv", index=False)
    print(len(df), "rows;", int((df.country_final != "").sum()), "with a country")
