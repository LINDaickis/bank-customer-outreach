"""Step 9: cost-benefit -- turn the decision threshold into an economic one.

What this adds (does not replace anything):
  Earlier steps answer "who is likely to subscribe" (a probability).
  This step answers "is calling them worth one call cost" (net value).

Net value is measured in units of one call cost c:
    net = TP * r - contacted
where r = value of one conversion / cost of one call. r = 5/10/20 tested.

Two decision scores are compared, because they answer the same question at
different granularity:
  1. profile score -- full CatBoost probability, continuous, fine threshold scan
  2. tree probability -- the three-field tree from 07, discrete (leaf rates)

For each score, on DEV only:
  scan thresholds, compute net value at each r, pick the argmax threshold.
On TEST (used once):
  apply the dev-chosen threshold, report contacted / rate / net value,
  and compare against the fixed baseline threshold (0.117) used in steps 3-8.

No existing script, table or figure is modified. This script reads common.py
and writes only new files 08_*.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import common as c

RATIOS = [5, 10, 20]
THRESHOLDS = np.round(np.arange(0.05, 0.61, 0.01), 2)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def get_scores(X, y, cat, dev, test):
    """Profile score (OOF on dev, model-fit on test) and tree probability."""
    prof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=c.SEED)
    for tr, va in skf.split(dev, y[dev]):
        m = CatBoostClassifier(cat_features=cat, **c.model_params())
        m.fit(X.iloc[dev[tr]], y[dev[tr]])
        prof[dev[va]] = m.predict_proba(X.iloc[dev[va]])[:, 1]
    full = CatBoostClassifier(cat_features=cat, **c.model_params())
    full.fit(X.iloc[dev], y[dev])
    prof[test] = full.predict_proba(X.iloc[test])[:, 1]

    d = pd.DataFrame({"previous": X["previous"].values,
                      "campaign": X["campaign"].values, "score": prof})
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                  random_state=c.SEED)
    tree.fit(d.iloc[dev][["previous", "campaign", "score"]], y[dev])
    treep = tree.predict_proba(d[["previous", "campaign", "score"]])[:, 1]
    return prof, treep


def net_value(y, score, threshold, r):
    pred = score >= threshold
    contacted = int(pred.sum())
    tp = int((pred & (y == 1)).sum())
    return tp * r - contacted, tp, contacted


def scan(y_dev, s_dev):
    """Return a table of net value at every (ratio, threshold) on dev."""
    rows = []
    for r in RATIOS:
        for t in THRESHOLDS:
            val, tp, contacted = net_value(y_dev, s_dev, t, r)
            rows.append({"ratio": r, "threshold": round(float(t), 2),
                         "net_value": val, "tp": tp, "contacted": contacted})
    return pd.DataFrame(rows)


def main():
    df = c.load()
    X, y, cat = c.get_xy(df)
    dev, test = c.split_indices(y)
    base = y[dev].mean()
    prof, treep = get_scores(X, y, cat, dev, test)

    results = []
    curves = {}
    for score_name, s in [("profile_score", prof), ("tree_probability", treep)]:
        dev_scan = scan(y[dev], s[dev])
        curves[score_name] = dev_scan
        for r in RATIOS:
            sub = dev_scan[dev_scan.ratio == r]
            best = sub.loc[sub.net_value.idxmax()]
            t = best["threshold"]
            # evaluate once on test with the dev-chosen threshold
            val, tp, contacted = net_value(y[test], s[test], t, r)
            # fixed-baseline comparison at the same r
            bval, btp, bcontacted = net_value(y[test], s[test], base, r)
            results.append({
                "score": score_name, "ratio": r,
                "best_threshold_dev": t,
                "test_net_value": val, "test_contacted": contacted,
                "test_rate": tp / contacted if contacted else 0,
                "test_tp": tp,
                "baseline_threshold": round(float(base), 3),
                "baseline_net_value": bval,
                "baseline_contacted": bcontacted,
                "baseline_rate": btp / bcontacted if bcontacted else 0,
                "gain_over_baseline": val - bval,
            })

    out = pd.DataFrame(results)
    out.to_csv(c.TABLES / "08_cost_benefit.csv", index=False)
    print("=== Cost-benefit: dev-chosen threshold vs fixed baseline (test) ===")
    print(out.to_string(index=False))

    # figure: net value curves on dev, one panel per score
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    colours = {5: "#888888", 10: "#2563eb", 20: "#dc2626"}
    for ax, (name, d), title in zip(
            axes, curves.items(),
            ["Profile score", "Three-field tree probability"]):
        for r in RATIOS:
            sub = d[d.ratio == r]
            ax.plot(sub.threshold, sub.net_value, label=f"r={r}",
                    color=colours[r], linewidth=1.6)
            best = sub.loc[sub.net_value.idxmax()]
            ax.plot(best.threshold, best.net_value, "o", color=colours[r])
        ax.set_title(f"Net value on dev — {title}")
        ax.set_xlabel("Decision threshold")
        ax.set_ylabel("Net value (call-cost units)")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(c.FIGS / "fig9_cost_curve.png", bbox_inches="tight")
    plt.close(fig)
    print("\nSaved:", c.TABLES / "08_cost_benefit.csv",
          "and", c.FIGS / "fig9_cost_curve.png")


if __name__ == "__main__":
    main()
