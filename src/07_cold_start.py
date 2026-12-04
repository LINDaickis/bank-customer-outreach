"""Step 8: add the profile score as a third feature to solve cold start.

Problem: the two-field joint rules (R1 joint table, R2 shallow tree) both
say "previous=0 -> do not call". But a client with no past calls can never
become one with past calls if we never call them -- a cold-start deadlock.
The holdout 'new' group (previous<3, 72.6% of clients) contains 503 willing
clients in its high score quartile (30.7% subscription rate).

Solution: add a profile score as a third feature to the shallow tree.
  - Profile score = full CatBoost (15 fields) probability.
      dev: 5-fold OOF (no test leakage)
      test: predicted by a model fit on all of dev
  - Tree inputs: previous, campaign, profile_score
  - Tree target: y (subscription), call if predicted prob > dev baseline

This lets the tree split the previous=0 group by profile score: high-score
new clients get called (cold-start exit), low-score ones do not.

Four rules are compared, all thresholds/structures learned on dev and
evaluated ONCE on the untouched test set:
  R0  separate SHAP thresholds (reference)
  R1  joint rate table        (from 06)
  R2  two-field tree          (from 06)
  R3  three-field tree + score (new)
"""

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

import common as c


def profile_scores(X, y, dev, test, cat):
    """OOF scores on dev, model-fit scores on test. No test leakage."""
    score = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=c.SEED)
    for tr, va in skf.split(dev, y[dev]):
        m = CatBoostClassifier(cat_features=cat, **c.model_params())
        m.fit(X.iloc[dev[tr]], y[dev[tr]])
        score[dev[va]] = m.predict_proba(X.iloc[dev[va]])[:, 1]
    full = CatBoostClassifier(cat_features=cat, **c.model_params())
    full.fit(X.iloc[dev], y[dev])
    score[test] = full.predict_proba(X.iloc[test])[:, 1]
    return score


def main():
    with open(c.TABLES / "02_thresholds.json", encoding="utf-8") as f:
        th = json.load(f)
    p_cut, c_cut = th["previous_positive_from"], th["campaign_negative_from"]

    df = c.load()
    X, y, cat = c.get_xy(df)
    dev, test = c.split_indices(y)
    base = y[dev].mean()
    print(f"Dev baseline: {base:.4f}")

    score = profile_scores(X, y, dev, test, cat)
    d = df[["previous", "campaign"]].copy()
    d["score"] = score
    ddev, dtest = d.iloc[dev], d.iloc[test]

    # R2: two-field tree (recomputed the same way as R3 for fair comparison)
    t2 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                random_state=c.SEED)
    t2.fit(ddev[["previous", "campaign"]], y[dev])
    p2 = t2.predict_proba(dtest[["previous", "campaign"]])[:, 1]

    # R3: three-field tree
    t3 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                random_state=c.SEED)
    t3.fit(ddev[["previous", "campaign", "score"]], y[dev])
    p3 = t3.predict_proba(dtest[["previous", "campaign", "score"]])[:, 1]

    print("\n=== R3 tree rules (learned on dev) ===")
    print(export_text(t3, feature_names=["previous", "campaign", "score"]))

    # R1 joint table: rebuild from dev rates
    rate = ddev.groupby(["previous", "campaign"], observed=True)["score"].size()
    joint_dev = df.iloc[dev][["previous", "campaign"]].copy()
    joint_dev["y"] = y[dev]
    jr = joint_dev.groupby(["previous", "campaign"], observed=True)["y"].agg(["size", "mean"])
    valid = jr[jr["size"] >= 50]
    call_cells = set(valid[valid["mean"] > base].index)
    def joint_call(row):
        return (row["previous"], row["campaign"]) in call_cells
    r1 = dtest.apply(joint_call, axis=1).values

    rows = []
    def evaluate(name, mask):
        g = dtest[mask]
        yv = y[test][mask]
        # how many of the hard cold-start clients (previous=0) are reached
        cold = mask & (dtest["previous"].values == 0)
        rows.append({
            "rule": name,
            "contacted": int(mask.sum()),
            "share": mask.mean(),
            "subscription_rate": yv.mean() if len(yv) else 0,
            "positives_captured": int(yv.sum()),
            "recall": yv.sum() / y[test].sum(),
            "previous0_contacted": int(cold.sum()),
        })

    r0 = dtest["campaign"].values < c_cut
    r2 = p2 > base
    r3 = p3 > base
    evaluate("R0_separate_thresholds", r0)
    evaluate("R1_joint_table", r1)
    evaluate("R2_two_field_tree", r2)
    evaluate("R3_three_field_tree", r3)

    out = pd.DataFrame(rows)
    out.to_csv(c.TABLES / "07_cold_start_comparison.csv", index=False)
    print("\n=== Four-rule comparison on held-out test set ===")
    print(out.to_string(index=False))

    # Cold-start detail: previous=0 group only
    cold0 = dtest["previous"].values == 0
    print(f"\nprevious=0 group: {cold0.sum()} clients, "
          f"positives={int(y[test][cold0].sum())}")
    for name, mask in [("R1", r1), ("R2", r2), ("R3", r3)]:
        m = mask & cold0
        print(f"  {name}: reached {m.sum()} ({m.sum()/cold0.sum()*100:.1f}%), "
              f"positives reached {int(y[test][m].sum())} "
              f"({y[test][m].sum()/y[test][cold0].sum()*100:.1f}%)")


if __name__ == "__main__":
    main()
