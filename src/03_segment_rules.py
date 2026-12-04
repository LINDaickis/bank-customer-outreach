"""Layer 3: a two-part rule -- WHEN to call, and WHO first.

Layer 2 gave two turning points from SHAP:
  previous >= 4  -> past calls start adding positive contribution
  campaign >= 4  -> calls in the current round start subtracting

Thresholds come from tables/02_thresholds.json, learned on the dev portion
by Layer 2. The held-out test set is used ONLY here, once, for evaluation.

Those two fields alone do not use the client profile. The full model
(15 fields including profile) still separates strongly inside each segment,
so the final rule has two parts:

  1. Touchpoint stage decides WHETHER to call:
       stop -- this round >= 4 calls -> stop regardless of profile score
       warm -- past calls >= 1 and this round < 4 -> worth following up
       new  -- no past calls -> first contact
  2. Model score (which includes the profile fields) decides WHO FIRST
     inside the warm and new segments.

Both parts are checked on the held-out test set: segment-level rates, and
within-segment rates by model-score quartile. stop is reported but the rule
does not act on it -- the whole segment is skipped.
"""

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

import common as c


def main():
    df = c.load()
    X, y, cat = c.get_xy(df)
    dev, test = c.split_indices(y)

    model = CatBoostClassifier(cat_features=cat, **c.model_params())
    model.fit(X.iloc[dev], y[dev])
    prob = model.predict_proba(X.iloc[test])[:, 1]

    t = df.iloc[test][["previous", "campaign"]].copy()
    t["y"] = y[test]
    t["prob"] = prob

    with open(c.TABLES / "02_thresholds.json", encoding="utf-8") as f:
        th = json.load(f)
    prev_cut = th["previous_positive_from"]
    camp_cut = th["campaign_negative_from"]
    print(f"Thresholds from dev: previous>={prev_cut}, campaign>={camp_cut}")

    def segment(r):
        if r["campaign"] >= camp_cut:
            return "stop"
        if r["previous"] >= prev_cut:
            return "warm"
        return "new"

    t["segment"] = t.apply(segment, axis=1)

    # Part 1: segment-level rates (WHETHER to call)
    rows = []
    for seg, g in t.groupby("segment"):
        rows.append({
            "segment": seg,
            "n": len(g),
            "share": len(g) / len(t),
            "actual_rate": g["y"].mean(),
            "mean_model_score": g["prob"].mean(),
            "positives": int(g["y"].sum()),
        })
    seg_out = pd.DataFrame(rows).sort_values("segment")
    seg_out.to_csv(c.TABLES / "03_segment_rules.csv", index=False)

    # Part 2: within-segment quartiles of model score (WHO FIRST)
    band_rows = []
    for seg, g in t.groupby("segment"):
        g = g.copy()
        g["band"] = pd.qcut(g["prob"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
        for band, sub in g.groupby("band", observed=True):
            band_rows.append({
                "segment": seg,
                "score_band": str(band),
                "n": len(sub),
                "actual_rate": sub["y"].mean(),
                "mean_model_score": sub["prob"].mean(),
                "positives": int(sub["y"].sum()),
            })
    band_out = pd.DataFrame(band_rows)
    band_out.to_csv(c.TABLES / "03_within_segment_score.csv", index=False)

    print("=== Part 1: stage decides WHETHER to call ===")
    print(seg_out.to_string(index=False))
    print("\n=== Part 2: profile score decides WHO FIRST ===")
    print(band_out.to_string(index=False))
    print("\n=== Overall holdout ===")
    print(f"n={len(t)} actual_rate={t.y.mean():.4f} mean_score={t.prob.mean():.4f}")


if __name__ == "__main__":
    main()
