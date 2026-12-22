"""Data-quality and SQL-logic tests: the numbers on the dashboard must reconcile."""

from datetime import date

import pytest

from analytics import insights
from analytics.db import QUERIES, Filters
from analytics.insights import inr


def scalar(a, sql):
    return a.con.execute(sql).fetchone()[0]


def test_raw_row_count(a):
    if a.is_sample:
        pytest.skip("exact count is for the real Kaggle file")
    assert scalar(a, "SELECT COUNT(*) FROM raw_sales") == 128975


def test_only_amazon_in_channel_is_kept(a):
    assert scalar(a, "SELECT COUNT(*) FROM fact_sales") == scalar(
        a, "SELECT COUNT(*) FROM raw_sales WHERE \"Sales Channel\" = 'Amazon.in'")


def test_state_names_are_standardised(a):
    states = [r[0] for r in a.con.execute("SELECT DISTINCT state FROM fact_sales").fetchall()]
    assert len(states) <= 37                         # 36 states/UTs + 'Unknown'
    assert "Rajasthan" in states and "Odisha" in states
    unknown = scalar(a, "SELECT COUNT(*) FROM fact_sales WHERE state = 'Unknown'")
    assert unknown < 50                              # only blank / non-Indian codes stay unknown


def test_every_state_has_a_region(a):
    assert scalar(a, "SELECT COUNT(*) FROM fact_sales WHERE state <> 'Unknown' AND region = 'Unknown'") == 0


def test_one_row_per_order(a):
    assert scalar(a, "SELECT COUNT(*) FROM fact_orders") == scalar(a, "SELECT COUNT(DISTINCT order_id) FROM fact_sales")


def test_order_revenue_equals_line_revenue(a):
    lines = scalar(a, "SELECT SUM(amount) FROM fact_sales WHERE is_net_sale")
    orders = scalar(a, "SELECT SUM(revenue) FROM fact_orders")
    assert orders == pytest.approx(lines)


def test_cancelled_lines_never_count_as_revenue(a):
    assert scalar(a, "SELECT COUNT(*) FROM fact_sales WHERE status_group = 'Cancelled' AND is_net_sale") == 0


def test_every_query_runs(a):
    for name in QUERIES:
        assert len(a.query(name)) > 0, name


def test_kpis_are_sensible(a):
    k = a.query("kpis").iloc[0]
    assert 0.05 < k["cancel_rate"] < 0.3
    assert 300 < k["avg_order_value"] < 1500
    assert k["states"] >= (15 if a.is_sample else 30)


def test_shares_add_up(a):
    for q, col in [("category_performance", "revenue_share"), ("state_performance", "revenue_share"),
                   ("region_summary", "revenue_share"), ("status_breakdown", "share")]:
        assert a.query(q)[col].sum() == pytest.approx(1.0), q
    assert a.query("category_performance")["cumulative_share"].iloc[-1] == pytest.approx(1.0)


def test_moving_average_is_correct(a):
    d = a.query("daily_trend")
    assert d["revenue_7d_avg"].iloc[10] == pytest.approx(d["revenue"].iloc[4:11].mean())


def test_filters_narrow_the_data(a):
    total = a.query("kpis").iloc[0]["orders"]
    a.apply(Filters(start=date(2022, 5, 1), end=date(2022, 5, 31), states=("Karnataka",), categories=("Kurta",)))
    k = a.query("kpis").iloc[0]
    states = a.query("state_performance")["state"].tolist()
    cats = a.query("category_performance")["category"].tolist()
    a.apply(Filters())
    assert 0 < k["orders"] < total and states == ["Karnataka"] and cats == ["Kurta"]


def test_fulfilment_filter(a):
    a.apply(Filters(fulfilment=("Merchant",)))
    ful = a.query("fulfilment_comparison")["fulfilment"].tolist()
    a.apply(Filters())
    assert ful == ["Merchant"]


def test_unknown_filter_values_are_rejected(a):
    with pytest.raises(ValueError):
        a.apply(Filters(states=("Delhi'; DROP VIEW raw_sales; --",)))


def test_sql_explorer_is_read_only(a):
    assert len(a.run_sql("SELECT COUNT(*) FROM f_orders")) == 1
    for bad in ("DROP VIEW raw_sales", "SELECT 1; DROP VIEW raw_sales", "DELETE FROM raw_sales"):
        with pytest.raises(ValueError):
            a.run_sql(bad)


def test_indian_number_formatting():
    assert inr(70285702) == "₹7.03 Cr"
    assert inr(6645287) == "₹66.5 L"
    assert inr(712.4) == "₹712"


def test_insights_are_generated(a):
    found = insights.build(a)
    assert len(found) == 6 and all(i.finding and i.recommendation for i in found)
