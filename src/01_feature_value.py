"""Layer 1: do touchpoint features add predictive value?

Three feature sets, same model and same data split:
  profile only               -- age, job, balance, ...
  profile + touchpoint       -- + previous, poutcome, pdays, campaign
  profile + touchpoint + context -- + contact, month, day

If touchpoint features do not lift PR-AUC, the rest of the project has no
basis. Logistic regression is included as a linear baseline to show why a
non-linear model is needed for the turning-point question in Layer 2.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import common as c

SETS = [
    ("profile_only", c.PROFILE),
    ("profile_touchpoint", c.PROFILE + c.TOUCHPOINT),
    ("full", c.FEATURES),
]


def cv_predict(X, y, cat, idx):
    """5-fold OOF probabilities on the dev portion only."""
    oof = np.zeros(len(idx))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=c.SEED)
    for tr, va in skf.split(idx, y[idx]):
        m = CatBoostClassifier(cat_features=cat, **c.model_params())
        m.fit(X.iloc[idx[tr]], y[idx[tr]])
        oof[va] = m.predict_proba(X.iloc[idx[va]])[:, 1]
    return oof


def logit_predict(X, y, cat, idx):
    """Linear baseline: one-hot cats, scaled numerics, same folds."""
    Xd = pd.get_dummies(X, columns=cat, drop_first=False).astype(float)
    oof = np.zeros(len(idx))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=c.SEED)
    for tr, va in skf.split(idx, y[idx]):
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xd.iloc[idx[tr]])
        Xva = sc.transform(Xd.iloc[idx[va]])
        lr = LogisticRegression(max_iter=2000, random_state=c.SEED)
        lr.fit(Xtr, y[idx[tr]])
        oof[va] = lr.predict_proba(Xva)[:, 1]
    return oof


def main():
    df = c.load()
    X, y, cat = c.get_xy(df)
    dev, test = c.split_indices(y)

    rows = []
    for name, cols in SETS:
        Xs = df[cols].copy()
        cats = [col for col in cols if not pd.api.types.is_numeric_dtype(Xs[col])]
        oof = cv_predict(Xs, y, cats, dev)
        row = {"model": "catboost", "feature_set": name}
        row.update(c.metrics(y[dev], oof))
        rows.append(row)
        print(f"catboost {name:22s} AUC={row['auc']:.4f} PR-AUC={row['pr_auc']:.4f}")

    # Linear baseline on the full feature set
    Xs = df[c.FEATURES].copy()
    cats = [col for col in c.FEATURES if not pd.api.types.is_numeric_dtype(Xs[col])]
    oof = logit_predict(Xs, y, cats, dev)
    row = {"model": "logistic", "feature_set": "full"}
    row.update(c.metrics(y[dev], oof))
    rows.append(row)
    print(f"logistic {'full':22s} AUC={row['auc']:.4f} PR-AUC={row['pr_auc']:.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(c.TABLES / "01_feature_value.csv", index=False)
    print("\nSaved:", c.TABLES / "01_feature_value.csv")


if __name__ == "__main__":
    main()
