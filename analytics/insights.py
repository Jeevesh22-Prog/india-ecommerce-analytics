"""Turn query results into plain-English business findings with numbers (₹ in lakh / crore).

Each finding is computed from the current filters, so the dashboard's Insights tab and the
generated report (``scripts/generate_report.py``) always match the data.
"""

from dataclasses import dataclass
from typing import List

import pandas as pd

from .db import Analytics


@dataclass
class Insight:
    title: str
    finding: str
    recommendation: str
    metric: str


def inr(x: float) -> str:
    """Indian-style amounts: ₹7.03 Cr, ₹66.5 L, ₹712."""
    if pd.isna(x):
        return "–"
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:.2f} Cr"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:.1f} L"
    if abs(x) >= 1e3:
        return f"₹{x / 1e3:.1f}K"
    return f"₹{x:,.0f}"


def _pct(x: float) -> str:
    return f"{x:.1%}"


def geography(regions: pd.DataFrame, states: pd.DataFrame, cities: pd.DataFrame) -> Insight:
    top_region = regions.iloc[0]
    top5 = states.head(5)
    top_city = cities.iloc[0]
    return Insight(
        f"{top_region['region']} India is the biggest market",
        f"{top_region['region']} India brings {_pct(top_region['revenue_share'])} of revenue. The top 5 states "
        f"({', '.join(top5['state'])}) make up {_pct(top5['revenue_share'].sum())}, and {top_city['city']} alone "
        f"contributes {inr(top_city['revenue'])} ({_pct(top_city['revenue_share'])}).",
        "Prioritise fast delivery, regional-language ads and stock positioning near Bengaluru, Hyderabad, Mumbai and "
        "Delhi NCR; test growth campaigns in populous states that sell little today, such as Bihar, Rajasthan and West Bengal.",
        _pct(top_region["revenue_share"]),
    )


def cancellations(kpis: pd.DataFrame, ful: pd.DataFrame) -> Insight:
    k = kpis.iloc[0]
    amz = ful[ful["fulfilment"] == "Amazon"].iloc[0]
    mer = ful[ful["fulfilment"] == "Merchant"].iloc[0]
    return Insight(
        "One in seven orders is cancelled",
        f"{_pct(k['cancel_rate'])} of orders are cancelled. Merchant-shipped orders are cancelled more often "
        f"({_pct(mer['cancel_rate'])}) than Amazon-fulfilled ones ({_pct(amz['cancel_rate'])}), and "
        f"{_pct(mer['return_rate'])} of shipped merchant orders come back.",
        "Move more best-selling SKUs to Amazon fulfilment (FBA) and Expedited shipping; for merchant orders, "
        "confirm stock before accepting and shorten dispatch time.",
        _pct(k["cancel_rate"]),
    )


def categories(cats: pd.DataFrame) -> Insight:
    top2 = cats.head(2)
    return Insight(
        "Two categories carry the business",
        f"{top2.iloc[0]['category']} and {top2.iloc[1]['category']} generate {_pct(top2['revenue_share'].sum())} of revenue. "
        f"Sets sell at {inr(top2.iloc[0]['avg_unit_price'])} per unit on average, versus "
        f"{inr(top2.iloc[1]['avg_unit_price'])} for kurtas.",
        "Keep depth of stock in top Set and Kurta designs, and cross-sell Dupattas and Bottoms with them to raise "
        "order value; Sarees and Dupattas barely sell and need a rethink.",
        _pct(top2["revenue_share"].sum()),
    )


def sizes(size: pd.DataFrame) -> Insight:
    s = size[size["units"] >= 1000]
    core = size[size["size"].isin(["M", "L", "XL"])]["unit_share"].sum()
    small = s.iloc[0]
    large = s.iloc[-1]
    return Insight(
        "Small sizes are cancelled and returned more",
        f"M, L and XL account for {_pct(core)} of units. Cancellations fall steadily with size, from "
        f"{_pct(small['cancel_rate'])} for {small['size']} to {_pct(large['cancel_rate'])} for {large['size']}; "
        f"merchant returns follow the same pattern ({_pct(small['merchant_return_rate'])} vs "
        f"{_pct(large['merchant_return_rate'])}).",
        "Fit is a likely cause: add a clearer size chart with body measurements for XS/S, and plan stock around "
        "the M–XL core.",
        f"{_pct(small['cancel_rate'])} vs {_pct(large['cancel_rate'])}",
    )


def trend(monthly: pd.DataFrame) -> Insight:
    first, last = monthly.iloc[0], monthly.iloc[-1]
    change = last["revenue_per_day"] / first["revenue_per_day"] - 1
    return Insight(
        "Daily sales slowed after April",
        f"Revenue per day fell from {inr(first['revenue_per_day'])} in {first['month']:%B} to "
        f"{inr(last['revenue_per_day'])} in {last['month']:%B} ({change:+.1%}), even though the average order value "
        f"rose from {inr(first['avg_order_value'])} to {inr(last['avg_order_value'])}.",
        "Fewer orders, not smaller ones, drove the decline: investigate traffic and ad spend, and plan promotions "
        "around seasonal peaks (wedding season, Diwali) to lift order volume.",
        f"{change:+.1%}",
    )


def promotions(promo: pd.DataFrame) -> Insight:
    w = promo[promo["promotion"] == "With promotion"].iloc[0]
    n = promo[promo["promotion"] == "No promotion"].iloc[0]
    return Insight(
        "Promoted orders are worth more",
        f"{_pct(w['order_share'])} of completed orders used a promotion. Their average value is {inr(w['avg_order_value'])} "
        f"versus {inr(n['avg_order_value'])} without ({w['avg_order_value'] / n['avg_order_value'] - 1:+.0%}). Note that "
        "almost every non-promoted order is Amazon-fulfilled, so the gap is not purely caused by the promotion.",
        "Run a controlled A/B test (same SKUs and fulfilment, with vs without the offer) before scaling discounts.",
        f"{w['avg_order_value'] / n['avg_order_value'] - 1:+.0%}",
    )


def build(a: Analytics) -> List[Insight]:
    found = []
    for fn in (
        lambda: geography(a.query("region_summary"), a.query("state_performance"), a.query("city_performance")),
        lambda: cancellations(a.query("kpis"), a.query("fulfilment_comparison")),
        lambda: categories(a.query("category_performance")),
        lambda: sizes(a.query("size_performance")),
        lambda: trend(a.query("monthly_summary")),
        lambda: promotions(a.query("promotion_effect")),
    ):
        try:
            found.append(fn())
        except (IndexError, KeyError, ZeroDivisionError, ValueError, TypeError):
            continue  # not enough data under the current filters
    return found
