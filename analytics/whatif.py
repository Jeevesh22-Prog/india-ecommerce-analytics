"""What-if: how many orders and how much revenue could be saved by moving merchant orders to Amazon fulfilment?

Merchant-shipped orders are cancelled more often than Amazon-fulfilled ones. This estimates the effect of
moving part of the merchant volume to Amazon fulfilment (FBA). The gap is a correlation, not proof of cause,
so the user chooses how much of it they believe would close. FBA fees are not included.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class WhatIf:
    orders_moved: float
    cancellations_avoided: float
    revenue_saved: float            # for the selected period
    revenue_saved_per_year: float   # same rate scaled to 365 days
    new_cancel_rate: float          # overall, after the change
    old_cancel_rate: float


def simulate(ful: pd.DataFrame, merchant_aov: float, days: int, share_moved: float, gap_closed: float) -> WhatIf:
    """``ful`` = the fulfilment_comparison query; shares are 0-1."""
    if not 0 <= share_moved <= 1 or not 0 <= gap_closed <= 1:
        raise ValueError("share_moved and gap_closed must be between 0 and 1")
    rows = ful.set_index("fulfilment")
    total_orders = float(ful["orders"].sum())
    old_cancelled = float((ful["orders"] * ful["cancel_rate"]).sum())
    if "Merchant" not in rows.index or "Amazon" not in rows.index:
        return WhatIf(0, 0, 0, 0, old_cancelled / total_orders if total_orders else 0, old_cancelled / total_orders if total_orders else 0)
    m, amz = rows.loc["Merchant"], rows.loc["Amazon"]
    gap = max(float(m["cancel_rate"] - amz["cancel_rate"]), 0.0)
    moved = float(m["orders"]) * share_moved
    avoided = moved * gap * gap_closed
    saved = avoided * merchant_aov
    return WhatIf(
        orders_moved=moved, cancellations_avoided=avoided, revenue_saved=saved,
        revenue_saved_per_year=saved * 365 / max(days, 1),
        new_cancel_rate=(old_cancelled - avoided) / total_orders, old_cancel_rate=old_cancelled / total_orders,
    )
