"""Shared setup for the bank touchpoint project.

Business question: a client is at which stage of being contacted, and should
we keep calling in the current round or stop? Two fields carry the signal:

  previous -- number of contacts performed BEFORE this campaign (UCI wording)
              i.e. how many calls were made to this client in the past
  campaign -- number of contacts performed DURING this campaign, incl. last

They point in opposite directions: more past calls -> higher subscription
rate; more calls in the current round -> lower rate. The project models both
together and uses SHAP to read out the turning points.

Source data: UCI Bank Marketing, bank_prepared.csv (45,211 rows, 11.7% yes).
The predefined fold column is NOT used; we make our own stratified split.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "bank_prepared.csv"
TABLES = ROOT / "tables"
FIGS = ROOT / "figures"
TABLES.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

SEED = 6151

# Fields kept out of modelling.
# duration: known only after the call ends -> target leakage.
# year: not leakage, but kept out of features; used only in descriptive checks.
# engineered group columns: redundant buckets of raw fields, not needed for
# CatBoost which handles raw categoricals natively.
DROP = [
    "y", "fold", "duration", "year",
    "any_loan", "prev_success", "age_group", "pdays_group",
    "previous_group", "balance_group",
]

PROFILE = ["age", "job", "marital", "education", "balance", "housing", "loan"]
TOUCHPOINT = ["previous", "poutcome", "pdays", "campaign"]
CONTEXT = ["contact", "month", "day"]
FEATURES = PROFILE + TOUCHPOINT + CONTEXT


def load():
    df = pd.read_csv(DATA_FILE)
    df["ybin"] = df["y"].eq("yes").astype(int)
    return df


def get_xy(df, features=None):
    cols = features if features is not None else FEATURES
    X = df[cols].copy()
    y = df["ybin"].values
    cat = [c for c in cols if not pd.api.types.is_numeric_dtype(X[c])]
    return X, y, cat


def split_indices(y):
    """20% stratified holdout; the remaining 80% is used for 5-fold CV."""
    dev_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
    )
    return dev_idx, test_idx


def model_params():
    return dict(
        iterations=600, depth=5, learning_rate=0.05,
        l2_leaf_reg=5, loss_function="Logloss",
        random_seed=SEED, verbose=False, thread_count=4,
        allow_writing_files=False,  # no catboost_info/ training logs
    )


def metrics(y, prob):
    return {
        "auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "brier": brier_score_loss(y, prob),
        "mean_pred": prob.mean(),
        "actual_rate": y.mean(),
    }
