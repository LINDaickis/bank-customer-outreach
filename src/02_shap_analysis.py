"""Layer 2: read the turning points with SHAP -- on the DEV portion only.

Train the full CatBoost model on the dev portion, then compute SHAP values on
that same dev portion (5-fold OOF style is not needed here: the model is fit
on dev and explained on dev). Two dependency plots answer the question:

  previous -- where does the marginal contribution turn positive?
  campaign -- where does it turn negative?

CRITICAL DESIGN POINT: the test set is NOT touched here. The turning points
are learned from dev only, so Layer 3 can evaluate the resulting rule on the
held-out test set independently. Reading the turning points off the test set
and then scoring the rule on that same test set would be selection leakage.

The chosen thresholds are written to tables/02_thresholds.json for Layer 3.
"""

import json

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier

import common as c


def derive_thresholds(dep):
    """Read turning points from the SHAP curves, dev data only."""
    out = {}
    prev = dep[dep.feature == "previous"].sort_values("value")
    pos = prev[prev.mean_shap > 0]
    out["previous_positive_from"] = int(pos.value.iloc[0]) if len(pos) else None

    camp = dep[dep.feature == "campaign"].sort_values("value")
    neg = camp[camp.mean_shap < 0]
    out["campaign_negative_from"] = int(neg.value.iloc[0]) if len(neg) else None
    return out


def main():
    df = c.load()
    X, y, cat = c.get_xy(df)
    dev, test = c.split_indices(y)

    model = CatBoostClassifier(cat_features=cat, **c.model_params())
    model.fit(X.iloc[dev], y[dev])

    # Explain the DEV portion, never the test set.
    Xdev = X.iloc[dev].copy()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(Xdev)
    sv = np.asarray(shap_values)
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    imp = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(c.TABLES / "02_shap_importance.csv", index=False)
    print("=== SHAP importance (top 10, dev only) ===")
    print(imp.head(10).to_string(index=False))

    rows = []
    for feat in ["previous", "campaign", "poutcome", "pdays"]:
        i = X.columns.get_loc(feat)
        grouped = pd.DataFrame({
            "value": Xdev[feat].values,
            "shap": sv[:, i],
        })
        for val, g in grouped.groupby("value", sort=True):
            if len(g) < 20:
                continue
            rows.append({
                "feature": feat,
                "value": val,
                "n": len(g),
                "mean_shap": g["shap"].mean(),
            })
    dep = pd.DataFrame(rows)
    dep.to_csv(c.TABLES / "02_shap_dependence.csv", index=False)

    print("\n=== previous: mean SHAP by call count (dev) ===")
    print(dep[dep.feature == "previous"].head(8).to_string(index=False))
    print("\n=== campaign: mean SHAP by call count (dev) ===")
    print(dep[dep.feature == "campaign"].head(8).to_string(index=False))

    th = derive_thresholds(dep)
    with open(c.TABLES / "02_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(th, f, indent=2)
    print("\n=== Thresholds learned from dev ===")
    print(th)


if __name__ == "__main__":
    main()
