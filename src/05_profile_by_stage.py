"""Layer 3b: which profiles convert best, within each stage?

The two-part rule says WHEN to call (stage) and WHO FIRST (model score).
This script makes the "who" concrete: it reports subscription rate by a
few readable profile fields inside each stage, on the held-out test set.

Thresholds are read from tables/02_thresholds.json (learned on dev only).
Fields chosen from SHAP importance: contact (top), housing (3rd), plus age
and job for interpretability. Minimum cell size 30 to avoid tiny-sample noise.
"""

import json

import numpy as np
import pandas as pd

import common as c

MIN_N = 30


def add_stage(df, prev_cut, camp_cut):
    df = df.copy()
    df["stage"] = np.where(
        df["campaign"] >= camp_cut, "stop",
        np.where(df["previous"] >= prev_cut, "warm", "new"),
    )
    return df


def profile_table(df, field, label=None):
    rows = []
    for (val, stage), g in df.groupby([field, "stage"], observed=True):
        if len(g) < MIN_N:
            continue
        rows.append({
            "field": label or field,
            "value": str(val),
            "stage": stage,
            "n": len(g),
            "subscription_rate": g["ybin"].mean(),
        })
    return pd.DataFrame(rows)


def main():
    with open(c.TABLES / "02_thresholds.json", encoding="utf-8") as f:
        th = json.load(f)
    df = c.load()
    _, test = c.split_indices(df["ybin"].values)
    t = add_stage(df.iloc[test], th["previous_positive_from"],
                  th["campaign_negative_from"])

    t["age_band"] = pd.cut(t["age"], [17, 30, 60, 100],
                           labels=["18-30", "31-60", "61+"])

    specs = [
        ("contact", None),
        ("housing", None),
        ("age_band", "age"),
        ("job", None),
    ]
    frames = [profile_table(t, field, label) for field, label in specs]
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(c.TABLES / "04_profile_by_stage.csv", index=False)

    for field in ["contact", "housing", "age", "job"]:
        sub = out[out.field == field]
        print(f"\n=== {field} × stage (holdout) ===")
        print(sub.to_string(index=False))


if __name__ == "__main__":
    main()
