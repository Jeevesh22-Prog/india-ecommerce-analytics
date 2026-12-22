"""Cancellation model: no leakage, time-ordered split, and sane outputs."""

import pandas as pd
import pytest

from analytics import ml


@pytest.fixture(scope="module")
def model(a):
    return ml.CancellationModel(a, importance_rows=2000)


def test_no_leaky_features():
    # amount / qty / promotion are filled in differently after a cancellation
    for leaky in ("amount", "qty", "units", "revenue", "has_promotion", "status", "status_group"):
        assert leaky not in ml.FEATURES


def test_split_is_by_time(a):
    df = ml.load_orders(a)
    train, test, cutoff = ml.time_split(df)
    assert train["order_date"].max() < test["order_date"].min()
    assert 0.15 < len(test) / len(df) < 0.35


def test_model_beats_random_on_later_orders(model):
    best = model.report.metrics.query("chosen").iloc[0]
    assert best["roc_auc"] > 0.52
    assert model.report.top10_lift > 1.0


def test_decile_table_adds_up(model):
    lt = model.report.lift_table
    assert len(lt) == 10 and lt["share_of_cancellations"].sum() == pytest.approx(1.0)
    assert lt["cumulative_capture"].iloc[-1] == pytest.approx(1.0)


def test_scoring_a_new_order(model):
    order = pd.DataFrame([{"fulfilment": "Merchant", "service_level": "Standard", "region": "South",
                           "state": "Karnataka", "category": "Set", "size": "XS", "weekday": "Monday",
                           "lines": 1, "is_b2b": 0}])
    score = model.predict(order)[0]
    info = model.explain_score(score)
    assert 0 <= score <= 1 and info["level"] in ("High", "Medium", "Low") and 1 <= info["decile"] <= 10


def test_unseen_values_do_not_crash(model):
    order = pd.DataFrame([{"fulfilment": "Drone", "service_level": None, "region": "Moon", "state": "Atlantis",
                           "category": "Spacesuit", "size": "XXXXL", "weekday": "Funday", "lines": 2, "is_b2b": 1}])
    assert 0 <= model.predict(order)[0] <= 1
