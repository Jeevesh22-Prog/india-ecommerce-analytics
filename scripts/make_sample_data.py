"""Write a small SYNTHETIC dataset with the same columns as the Amazon report.

The real Kaggle file is not stored in this repository, so this sample lets anyone run the dashboard,
the AI analyst, the ML model and the tests straight after cloning. Every value is randomly generated
from simple hand-set proportions; no row comes from the real data.

    python scripts/make_sample_data.py
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_sale_report.parquet"
N_ORDERS = 7000
rng = np.random.default_rng(42)

CATEGORIES = {"Set": 0.39, "kurta": 0.39, "Western Dress": 0.12, "Top": 0.08, "Blouse": 0.01, "Saree": 0.01}
PRICE = {"Set": 830, "kurta": 450, "Western Dress": 760, "Top": 525, "Blouse": 500, "Saree": 800}
SIZES = {"XS": 0.09, "S": 0.13, "M": 0.18, "L": 0.17, "XL": 0.16, "XXL": 0.14, "3XL": 0.11, "Free": 0.02}
SIZE_CANCEL_BOOST = {"XS": 0.05, "S": 0.03, "M": 0.01, "L": 0.0, "XL": 0.0, "XXL": -0.01, "3XL": -0.02, "Free": 0.0}
# (city, raw state spelling, weight) - a few messy spellings on purpose, like the real report
CITIES = [
    ("BENGALURU", "KARNATAKA", 0.11), ("HYDERABAD", "TELANGANA", 0.08), ("MUMBAI", "MAHARASHTRA", 0.07),
    ("NEW DELHI", "DELHI", 0.06), ("CHENNAI", "TAMIL NADU", 0.06), ("PUNE", "Maharashtra", 0.05),
    ("KOLKATA", "WEST BENGAL", 0.04), ("GURUGRAM", "HARYANA", 0.04), ("LUCKNOW", "UTTAR PRADESH", 0.04),
    ("NOIDA", "Uttar Pradesh", 0.03), ("JAIPUR", "RAJSTHAN", 0.03), ("AHMEDABAD", "GUJARAT", 0.03),
    ("KOCHI", "KERALA", 0.03), ("BHUBANESWAR", "orissa", 0.02), ("PATNA", "BIHAR", 0.02),
    ("GUWAHATI", "ASSAM", 0.02), ("BHOPAL", "MADHYA PRADESH", 0.02), ("LUDHIANA", "PB", 0.02),
    ("DEHRADUN", "UTTARAKHAND", 0.02), ("VISAKHAPATNAM", "ANDHRA PRADESH", 0.03), ("RANCHI", "JHARKHAND", 0.02),
    ("RAIPUR", "CHHATTISGARH", 0.02), ("MYSURU", "Karnataka", 0.03), ("COIMBATORE", "Tamil Nadu", 0.03),
    ("THANE", "MAHARASHTRA", 0.04),
]
SHIPPED = ["Shipped", "Shipped - Delivered to Buyer"]


def pick(options: dict, n: int):
    keys = list(options)
    p = np.array(list(options.values()), dtype=float)
    return rng.choice(keys, size=n, p=p / p.sum())


def main() -> None:
    start = date(2022, 3, 31)
    days = (date(2022, 6, 29) - start).days + 1
    city_idx = rng.choice(len(CITIES), size=N_ORDERS, p=np.array([c[2] for c in CITIES]) / sum(c[2] for c in CITIES))
    fulfilment = rng.choice(["Amazon", "Merchant"], size=N_ORDERS, p=[0.7, 0.3])
    rows = []
    for i in range(N_ORDERS):
        order_id = f"{rng.integers(100, 999)}-{rng.integers(1_000_000, 9_999_999)}-{rng.integers(1_000_000, 9_999_999)}"
        day = start + timedelta(days=int(rng.integers(0, days)))
        city, raw_state, _ = CITIES[city_idx[i]]
        ful = fulfilment[i]
        service = "Expedited" if ful == "Amazon" or rng.random() < 0.05 else "Standard"
        n_lines = 1 if rng.random() < 0.93 else int(rng.integers(2, 4))
        p_cancel = 0.12 + (0.05 if ful == "Merchant" else 0.0)
        promo = None if ful == "Amazon" and rng.random() < 0.3 else "Amazon PLCC Free-Financing Universal Merchant"
        for _ in range(n_lines):
            cat, size = pick(CATEGORIES, 1)[0], pick(SIZES, 1)[0]
            cancelled = rng.random() < p_cancel + SIZE_CANCEL_BOOST[size]
            if cancelled:
                status, qty = "Cancelled", 0
            elif ful == "Merchant" and rng.random() < 0.07:
                status, qty = "Shipped - Returned to Seller", 1
            elif rng.random() < 0.01:
                status, qty = "Pending", 1
            else:
                status = "Shipped" if ful == "Amazon" else str(rng.choice(SHIPPED))
                qty = 1
            amount = round(float(PRICE[cat] * rng.uniform(0.7, 1.35)), 2)
            style = f"{cat[:3].upper()}{rng.integers(100, 999)}"
            rows.append({
                "Order ID": order_id, "Date": day, "Status": status, "Fulfilment": ful,
                "Sales Channel": "Amazon.in", "ship-service-level": service, "Style": style,
                "SKU": f"{style}-{size}", "Category": cat, "Size": size, "ASIN": f"B0SAMPLE{rng.integers(1000, 9999)}",
                "Courier Status": None if cancelled else "Shipped", "Qty": qty, "currency": "INR",
                "Amount": None if cancelled and rng.random() < 0.5 else amount,
                "ship-city": city, "ship-state": raw_state, "ship-postal-code": float(rng.integers(110001, 855117)),
                "ship-country": "IN", "promotion-ids": None if cancelled else promo,
                "B2B": bool(rng.random() < 0.007), "fulfilled-by": "Easy Ship" if ful == "Merchant" else None,
            })
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    df["Qty"] = df["Qty"].astype("int64")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{len(df):,} synthetic order lines ({N_ORDERS:,} orders) -> {OUT}")


if __name__ == "__main__":
    main()
