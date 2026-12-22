"""What-if calculator and anomaly detection."""

import numpy as np
import pandas as pd
import pytest

from analytics.anomaly import flag_anomalies
from analytics.whatif import simulate

FUL = pd.DataFrame({"fulfilment": ["Amazon", "Merchant"], "orders": [8000, 2000], "cancel_rate": [0.10, 0.20]})


def test_whatif_arithmetic():
    r = simulate(FUL, merchant_aov=700, days=91, share_moved=0.5, gap_closed=1.0)
    assert r.orders_moved == 1000
    assert r.cancellations_avoided == pytest.approx(100)          # 1000 orders × 10 pp gap
    assert r.revenue_saved == pytest.approx(70_000)
    assert r.revenue_saved_per_year == pytest.approx(70_000 * 365 / 91)
    assert r.old_cancel_rate == pytest.approx(0.12) and r.new_cancel_rate == pytest.approx(0.11)


def test_whatif_nothing_moved_changes_nothing():
    r = simulate(FUL, 700, 91, share_moved=0, gap_closed=1)
    assert r.cancellations_avoided == 0 and r.new_cancel_rate == r.old_cancel_rate


def test_whatif_rejects_bad_shares():
    with pytest.raises(ValueError):
        simulate(FUL, 700, 91, share_moved=1.5, gap_closed=0.5)


def test_whatif_on_real_query(a):
    r = simulate(a.query("fulfilment_comparison"), 700, 91, 0.5, 0.5)
    assert r.revenue_saved > 0 and r.new_cancel_rate < r.old_cancel_rate


def test_anomaly_finds_injected_spike_and_drop():
    rng = np.random.default_rng(0)
    days = pd.date_range("2022-04-01", periods=60)
    rev = 100_000 + rng.normal(0, 4_000, 60)
    rev[30], rev[45] = 180_000, 30_000
    out = flag_anomalies(pd.DataFrame({"order_date": days, "revenue": rev}))
    flagged = set(out.index[out["is_anomaly"]])
    assert {30, 45} <= flagged and len(flagged) <= 4
    assert out.loc[30, "direction"] == "spike" and out.loc[45, "direction"] == "drop"


def test_anomaly_on_real_data_runs(a):
    out = flag_anomalies(a.query("daily_trend"))
    assert {"expected", "robust_z", "is_anomaly"} <= set(out.columns)
    assert out["is_anomaly"].mean() < 0.15
