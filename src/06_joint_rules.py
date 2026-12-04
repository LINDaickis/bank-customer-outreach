"""Compare two ways of combining previous and campaign.

Background: Layer 2 read two thresholds from SHAP marginal dependence, one
field at a time. But a real client has BOTH values at once. In the joint table,
e.g. previous=3 & campaign=4 converts at 14% -- above the 11.7% baseline --
so a blanket "campaign>=4 -> stop" would wrongly drop such clients.

This script builds and compares two joint rules, both learned on DEV only
and evaluated ONCE on the held-out test set:

  Rule 1 (joint table): for each (previous, campaign) cell on dev, compute the
          subscription rate. Call the cell if its rate exceeds a threshold
          set from the dev baseline (overall dev positive rate).

  Rule 2 (decision tree): train a shallow tree on dev using ONLY previous and
          campaign to predict y. The tree learns the joint condition itself.
          Call a client if the tree's predicted probability > dev baseline.

Compare on test: contacted count, subscription rate among contacted, and
positives captured. Also report the Layer-2 separate-threshold rule as a
reference row, so the gain from joint reasoning is visible.
"""

import json

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

import common as c


def main():
    with open(c.TABLES / "02_thresholds.json", encoding="utf-8") as f:
        th = json.load(f)
    p_cut, c_cut = th["previous_positive_from"], th["campaign_negative_from"]

    df = c.load()
    dev_idx, test_idx = c.split_indices(df["ybin"].values)
    dev, test = df.iloc[dev_idx].copy(), df.iloc[test_idx].copy()
    base = dev["ybin"].mean()
    print(f"Dev baseline positive rate: {base:.4f}")

    # ---- Rule 1: joint rate table learned on dev ----
    dev["p"] = dev["previous"].clip(0, 6)
    dev["c"] = dev["campaign"].clip(0, 6)
    rate = dev.groupby(["p", "c"], observed=True)["ybin"].agg(["size", "mean"])
    valid = rate[rate["size"] >= 50]           # ignore sparse cells
    call_cells = set(valid[valid["mean"] > base].index)
    print(f"Joint cells worth calling (of {len(valid)} stable cells): {len(call_cells)}")

    def joint_call(row):
        key = (min(row["previous"], 6), min(row["campaign"], 6))
        return key in call_cells

    # ---- Rule 2: shallow tree on the two fields, learned on dev ----
    # Train on the labelled "worth calling" target, not raw y: a cell is
    # worth calling if its observed dev subscription rate beats the baseline.
    dev["worth"] = dev.apply(
        lambda r: (min(r["previous"], 6), min(r["campaign"], 6)) in call_cells,
        axis=1).astype(int)
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                  random_state=c.SEED)
    tree.fit(dev[["previous", "campaign"]], dev["worth"])
    print("\n=== Tree rules learned on dev ===")
    print(export_text(tree, feature_names=["previous", "campaign"]))

    # ---- Evaluate all three on the held-out test set ----
    rows = []

    def evaluate(name, mask):
        g = test[mask]
        rows.append({
            "rule": name,
            "contacted": len(g),
            "share": len(g) / len(test),
            "subscription_rate": g["ybin"].mean() if len(g) else 0,
            "positives_captured": int(g["ybin"].sum()),
            "recall_of_all_positives": g["ybin"].sum() / test["ybin"].sum(),
        })

    # reference: the Layer-2 separate-threshold rule (call if not stop)
    evaluate("L2_separate_thresholds", test["campaign"] < c_cut)
    evaluate("R1_joint_table", test.apply(joint_call, axis=1))
    tree_prob = tree.predict_proba(test[["previous", "campaign"]])[:, 1]
    evaluate("R2_decision_tree", tree_prob > base)

    out = pd.DataFrame(rows)
    out.to_csv(c.TABLES / "06_joint_rule_comparison.csv", index=False)
    print("\n=== Held-out comparison ===")
    print(out.to_string(index=False))

    # export the joint rate table for the figure
    valid.reset_index().to_csv(c.TABLES / "06_joint_rate_table.csv", index=False)


if __name__ == "__main__":
    main()
