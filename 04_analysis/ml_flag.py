"""Flag papers whose title, abstract or keywords name a machine-learning method.

The flag is a screen, not a judgment: a human reader checks a sample of flagged and
unflagged papers (ml_check_sheet), and precision and recall are reported.
Terms name methods, not topics: "learning" alone, "prediction" alone and
reinforcement learning (a model of behaviour in this literature) are not included.
"""
import re

import pandas as pd

ML = re.compile(  # non-capturing use only
    r"machine[- ]learning|deep[- ]learning|neural network|artificial intelligence|convolutional|transformer"
    r"|support vector|random forest|gradient boost|self-supervised|foundation model|language model"
    r"|\bcnn\b|\bgnn\b|autoencoder|generative adversarial|diffusion model|manifold learning|representation learning"
    r"|classifier|classification (model|accuracy|algorithm)|\bdecod(ing|er)\b|predictive model|prediction model",
    re.I)


# Sensitivity only: the first author's wider definition also counts unsupervised clustering and ICA.
WIDE = ML.pattern + r"|independent component analysis|\bica\b|cluster(ing)? analysis|hierarchical clustering|k-means|unsupervised"


def flag(df, pattern=None):
    blob = df.title.fillna("") + " " + df.abstract.fillna("") + " " + df.keywords.fillna("")
    return blob.str.contains(pattern or ML.pattern, flags=re.I, regex=True)


if __name__ == "__main__":
    r = pd.read_csv("reuse_mentions_coded.csv")
    r["year"] = r.year.astype("Int64")
    if "ai_v1" not in r:
        r["ai_v1"] = r["ai"]
    r["ai"] = flag(r)
    r.to_csv("reuse_mentions_coded.csv", index=False)
    u = r.drop_duplicates("paper")
    print("papers", len(u), "flagged", int(u.ai.sum()), "agree with v1", round((u.ai == u.ai_v1).mean(), 3))
    u = u.assign(ai_wide=flag(u, WIDE))
    print(u[u.year >= 2019].groupby("year").agg(n=("ai", "size"), narrow=("ai", "sum"), wide=("ai_wide", "sum"))
          .assign(narrow_pct=lambda d: (100 * d.narrow / d.n).round(0), wide_pct=lambda d: (100 * d.wide / d.n).round(0)))
