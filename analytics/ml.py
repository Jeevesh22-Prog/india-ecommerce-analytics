"""Machine learning: predict which orders will be cancelled, at the moment they are placed.

Why it matters: 1 in 7 orders is cancelled. If the seller can spot risky orders early, they can
confirm stock, call the buyer or prioritise dispatch for just those orders.

Design choices (each one is a common interview question):

* **No data leakage.** Only information known when the order is placed is used. Amount and
  quantity are left out (cancelled lines often have Qty 0 and a missing amount), and so is the
  promotion flag (cancelled orders never carry promotion IDs in this data).
* **Time-based split.** The model trains on earlier orders and is tested on the most recent 25%,
  the way it would be used in practice. A random split would leak future patterns.
* **Baseline first.** Logistic regression is compared with gradient boosting; the boosted model
  must beat the simple one to be worth it.
* **Business metric.** Besides ROC-AUC, the report shows how many cancellations are caught if the
  team checks only the riskiest 10% of orders (lift over random checking).
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .db import Analytics

CATEGORICAL = ["fulfilment", "service_level", "region", "state", "category", "size", "weekday"]
NUMERIC = ["lines", "is_b2b"]
FEATURES = CATEGORICAL + NUMERIC
LABELS = {
    "fulfilment": "Fulfilment (Amazon / merchant)", "service_level": "Shipping speed", "region": "Region",
    "state": "State", "category": "Main category", "size": "Main size", "weekday": "Day of week",
    "lines": "Items in order", "is_b2b": "Business (B2B) order",
}

# One row per order, built only from fields known when the order is placed.
TRAINING_SQL = """
SELECT
    order_id,
    ANY_VALUE(order_date)                         AS order_date,
    ANY_VALUE(fulfilment)                         AS fulfilment,
    ANY_VALUE(service_level)                      AS service_level,
    ANY_VALUE(region)                             AS region,
    ANY_VALUE(state)                              AS state,
    MODE(category)                                AS category,
    MODE(size)                                    AS size,
    DAYNAME(ANY_VALUE(order_date))                AS weekday,
    COUNT(*)                                      AS lines,
    BOOL_OR(is_b2b)::INT                          AS is_b2b,
    BOOL_AND(status_group = 'Cancelled')::INT     AS cancelled
FROM fact_sales
GROUP BY order_id
"""


@dataclass
class ModelReport:
    train_rows: int
    test_rows: int
    cutoff: object
    base_rate: float
    metrics: pd.DataFrame                     # one row per model
    importance: pd.DataFrame                  # feature, importance (drop in ROC-AUC)
    lift_table: pd.DataFrame                  # by risk decile on the test set
    top10_capture: float                      # share of all cancellations found in the riskiest 10%
    top10_precision: float
    top10_lift: float
    options: Dict[str, List[str]] = field(default_factory=dict)


def load_orders(a: Analytics) -> pd.DataFrame:
    df = a.con.execute(TRAINING_SQL).df()
    df["order_date"] = pd.to_datetime(df["order_date"])
    for col in CATEGORICAL:
        df[col] = df[col].fillna("Unknown").astype(str)
    # Rare states would be noise: keep the 20 biggest, group the rest.
    top_states = df["state"].value_counts().head(20).index
    df.loc[~df["state"].isin(top_states), "state"] = "Other"
    return df.sort_values("order_date").reset_index(drop=True)


def time_split(df: pd.DataFrame, test_share: float = 0.25):
    cutoff = df["order_date"].quantile(1 - test_share)
    train, test = df[df["order_date"] < cutoff], df[df["order_date"] >= cutoff]
    return train, test, cutoff


def make_baseline() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    return Pipeline([("prep", pre), ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))])


def make_boosting() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    model = HistGradientBoostingClassifier(
        categorical_features=list(range(len(CATEGORICAL))), learning_rate=0.06, max_iter=300,
        max_leaf_nodes=24, min_samples_leaf=40, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.15, class_weight="balanced", random_state=7,
    )
    return Pipeline([("prep", pre), ("model", model)])


def decile_table(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Orders ranked by risk and cut into 10 equal groups (decile 1 = riskiest 10%)."""
    order = np.argsort(-score, kind="stable")
    groups = np.array_split(order, 10)
    total = max(int(y.sum()), 1)
    rows, caught = [], 0
    for i, idx in enumerate(groups, start=1):
        hits = int(y[idx].sum())
        caught += hits
        rows.append({"decile": i, "orders": len(idx), "cancel_rate": hits / len(idx),
                     "share_of_cancellations": hits / total, "cumulative_capture": caught / total})
    table = pd.DataFrame(rows)
    table["lift"] = table["cancel_rate"] / max(y.mean(), 1e-9)
    return table


class CancellationModel:
    """Train once per dataset, then score new orders."""

    def __init__(self, a: Analytics, importance_rows: int = 6000):
        df = load_orders(a)
        train, test, cutoff = time_split(df)
        X_train, y_train = train[FEATURES], train["cancelled"].to_numpy()
        X_test, y_test = test[FEATURES], test["cancelled"].to_numpy()

        rows = []
        fitted = {}
        for name, factory in [("Logistic regression (baseline)", make_baseline),
                              ("Gradient boosting", make_boosting)]:
            pipe = factory().fit(X_train, y_train)
            score = pipe.predict_proba(X_test)[:, 1]
            fitted[name] = (pipe, score)
            deciles = decile_table(y_test, score)
            rows.append({"model": name, "roc_auc": roc_auc_score(y_test, score),
                         "pr_auc": average_precision_score(y_test, score),
                         "top10_capture": deciles.loc[0, "share_of_cancellations"],
                         "top10_lift": deciles.loc[0, "lift"]})
        metrics = pd.DataFrame(rows)

        # Keep whichever model is better on unseen (later) orders.
        best = metrics.sort_values("roc_auc", ascending=False).iloc[0]["model"]
        self.name = best
        self.pipeline, best_score = fitted[best]
        metrics["chosen"] = metrics["model"] == best
        deciles = decile_table(y_test, best_score)

        sample = X_test.sample(min(importance_rows, len(X_test)), random_state=1)
        imp = permutation_importance(self.pipeline, sample, test.loc[sample.index, "cancelled"],
                                     scoring="roc_auc", n_repeats=3, random_state=1)
        importance = (pd.DataFrame({"feature": [LABELS[f] for f in FEATURES], "importance": imp.importances_mean})
                      .sort_values("importance", ascending=False).reset_index(drop=True))

        self.base_rate = float(y_test.mean())
        self.report = ModelReport(
            train_rows=len(train), test_rows=len(test), cutoff=cutoff.date(), base_rate=self.base_rate,
            metrics=metrics, importance=importance, lift_table=deciles,
            top10_capture=float(deciles.loc[0, "share_of_cancellations"]),
            top10_precision=float(deciles.loc[0, "cancel_rate"]), top10_lift=float(deciles.loc[0, "lift"]),
            options={c: sorted(df[c].unique().tolist()) for c in CATEGORICAL},
        )
        # Recent (test) scores, used to place a new order among recent orders. The model is trained
        # with balanced class weights, so its raw output ranks orders well but over-states the
        # probability; the decile's real cancellation rate is the honest number to show.
        self._test_scores = np.sort(best_score)

    def predict(self, orders: pd.DataFrame) -> np.ndarray:
        """Model risk score for each order (columns = FEATURES). Higher = more likely to be cancelled."""
        X = orders.copy()
        for col in CATEGORICAL:
            X[col] = X[col].fillna("Unknown").astype(str)
        return self.pipeline.predict_proba(X[FEATURES])[:, 1]

    def explain_score(self, score: float) -> Dict[str, object]:
        """Where a score sits among recent orders, and how often orders like that were really cancelled."""
        percentile = float(np.searchsorted(self._test_scores, score, side="right") / len(self._test_scores))
        decile = min(10, max(1, 10 - int(percentile * 10)))          # 1 = riskiest 10%
        row = self.report.lift_table.loc[decile - 1]
        level = "High" if decile == 1 else "Medium" if decile <= 3 else "Low"
        return {"riskier_than": percentile, "decile": decile, "level": level,
                "expected_cancel_rate": float(row["cancel_rate"]), "lift": float(row["lift"])}
