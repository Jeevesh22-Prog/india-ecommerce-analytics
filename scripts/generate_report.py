"""Write reports/insights.md from the data.

    python scripts/generate_report.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analytics import insights  # noqa: E402
from analytics.db import Analytics  # noqa: E402
from analytics.insights import inr  # noqa: E402


def main():
    a = Analytics()
    k = a.query("kpis").iloc[0]
    lines = [
        "# Amazon India sales analysis: key findings",
        "",
        f"Data: Amazon India sales report of an ethnic-wear seller, {a.min_date:%d %b} – {a.max_date:%d %b %Y} "
        f"({a.con.execute('SELECT COUNT(*) FROM raw_sales').fetchone()[0]:,} order lines"
        + (", SYNTHETIC SAMPLE" if a.is_sample else "") + "). Revenue = net sales (excluding cancelled, returned and lost items), in Indian rupees.",
        "",
        "## Headline numbers",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Orders | {int(k['orders']):,} |",
        f"| Units sold | {int(k['units']):,} |",
        f"| Net revenue | {inr(k['revenue'])} |",
        f"| Average order value | {inr(k['avg_order_value'])} |",
        f"| Revenue per day | {inr(k['revenue_per_day'])} |",
        f"| Cancellation rate | {k['cancel_rate']:.1%} |",
        f"| Return rate (merchant-shipped orders) | {k['merchant_return_rate']:.1%} |",
        f"| Amazon-fulfilled share of orders | {k['amazon_fulfilled_share']:.1%} |",
        f"| States and union territories reached | {int(k['states'])} |",
        "",
        "## Findings and recommendations",
        "",
    ]
    for i, ins in enumerate(insights.build(a), 1):
        lines += [f"### {i}. {ins.title}", "", ins.finding, "", f"**Recommendation:** {ins.recommendation}", ""]
    # The committed report is always from the real data; a sample run writes a separate, ignored file.
    out = ROOT / "reports" / ("insights_sample.md" if a.is_sample else "insights.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
