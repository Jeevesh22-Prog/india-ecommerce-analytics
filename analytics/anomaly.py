"""Flag unusual days in daily revenue with a robust z-score.

Each day is compared with the median of the previous 7 days. The typical size of those differences is
measured with the MAD (median absolute deviation), which, unlike the standard deviation, isn't thrown off
by the very outliers we are looking for. Days with |robust z| above the threshold are flagged.
"""

import numpy as np
import pandas as pd


def flag_anomalies(daily: pd.DataFrame, value: str = "revenue", window: int = 7, threshold: float = 2.5) -> pd.DataFrame:
    d = daily.sort_values("order_date").reset_index(drop=True).copy()
    baseline = d[value].shift(1).rolling(window, min_periods=3).median()
    resid = d[value] - baseline
    mad = float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
    scale = 1.4826 * mad if mad > 0 else float(np.nanstd(resid)) or 1.0
    d["expected"] = baseline
    d["robust_z"] = resid / scale
    d["is_anomaly"] = d["robust_z"].abs() > threshold
    d["direction"] = np.where(d["robust_z"] > 0, "spike", "drop")
    return d
