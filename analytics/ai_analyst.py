"""AI analyst: ask a question in plain English (or Hindi / Hinglish), get SQL, a chart and an answer.

How one question is answered:

1. **Write SQL.** The model gets the table schema, business definitions and a few worked examples,
   and returns JSON: the DuckDB query, a chart suggestion and a title.
2. **Run it safely.** The query goes through ``Analytics.run_sql``: one read-only statement, row limit,
   and an engine with file and network access switched off.
3. **Self-repair.** If DuckDB rejects the query, the error is sent back to the model for one fix.
4. **Answer from the result only.** A second call turns the result table into a short answer.
5. **Check the numbers.** Every number in the answer is matched against the result table; numbers
   that can't be found are flagged, so a made-up figure is visible to the user.

Without an API key the app still works: questions are matched to the closest built-in analysis.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .db import Analytics
from .llm import LLM, LLMError

MAX_ATTEMPTS = 2           # first try + one self-repair
MAX_ROWS = 500             # rows kept from a query
ROWS_FOR_ANSWER = 40       # rows the model sees when writing the answer
HISTORY_TURNS = 3          # earlier questions kept for follow-ups ("now only for Kerala")

SCHEMA_NOTES = """
Tables (DuckDB). They already respect the dashboard filters. Amounts are in Indian rupees (INR).

f_orders - one row per order. Use it for order counts, revenue, average order value and rates.
  order_id, order_date DATE, order_week DATE, order_month DATE (first day of month),
  fulfilment ('Amazon' = fulfilled by Amazon/FBA, 'Merchant' = shipped by the seller via Easy Ship),
  service_level ('Expedited' | 'Standard'), city, state, region ('North','South','East','West','Central','Northeast','Unknown'),
  is_b2b BOOLEAN, has_promotion BOOLEAN, lines (order lines in the order), units (net units sold),
  revenue DOUBLE (net revenue; NULL for orders with no net sale), is_cancelled BOOLEAN,
  is_returned BOOLEAN, was_shipped BOOLEAN

f_sales - one row per order line. Use it for anything about products: category, size, SKU, style.
  order_id, order_date, order_week, order_month, status (raw), status_group ('Delivered','Shipped',
  'Cancelled','Returned','Pending','Lost / damaged'), fulfilment, service_level, channel, style, sku,
  category ({categories}), size ('XS','S','M','L','XL','XXL','3XL','4XL','5XL','6XL','Free'),
  qty BIGINT, amount DOUBLE (line value, INR), city, state, region, is_b2b, has_promotion,
  is_net_sale BOOLEAN (true = counts as a sale: not cancelled/returned/lost, qty > 0, amount > 0)

Business definitions (always use these):
- Revenue / sales = SUM(revenue) on f_orders, or SUM(amount) FILTER (WHERE is_net_sale) on f_sales.
- Units sold = SUM(qty) FILTER (WHERE is_net_sale) on f_sales.
- Orders = COUNT(*) on f_orders.  Average order value = AVG(revenue) on f_orders.
- Cancellation rate = AVG(is_cancelled::INT) on f_orders (orders), or
  AVG((status_group = 'Cancelled')::INT) on f_sales (lines, needed for category/size).
- Return rate only exists for Merchant orders: SUM(is_returned::INT) / SUM(was_shipped::INT) on Merchant rows.
- Data covers {start} to {end} (one seller of Indian ethnic wear on Amazon.in). There is no customer ID.
"""

EXAMPLES = [
    ("Which 5 states had the highest revenue?",
     {"sql": "SELECT state, ROUND(SUM(revenue)) AS revenue_inr, COUNT(*) AS orders\nFROM f_orders\n"
             "WHERE state <> 'Unknown'\nGROUP BY state\nORDER BY revenue_inr DESC NULLS LAST\nLIMIT 5",
      "chart": {"type": "bar", "x": "state", "y": "revenue_inr"}, "title": "Top 5 states by revenue"}),
    ("cancellation rate by size",
     {"sql": "SELECT size, COUNT(*) AS lines, ROUND(AVG((status_group = 'Cancelled')::INT), 4) AS cancel_rate\n"
             "FROM f_sales\nGROUP BY size\nORDER BY cancel_rate DESC",
      "chart": {"type": "bar", "x": "size", "y": "cancel_rate"}, "title": "Cancellation rate by size"}),
    ("weekly revenue trend for Kurta",
     {"sql": "SELECT order_week, ROUND(SUM(amount) FILTER (WHERE is_net_sale)) AS revenue_inr\nFROM f_sales\n"
             "WHERE category = 'Kurta'\nGROUP BY order_week\nORDER BY order_week",
      "chart": {"type": "line", "x": "order_week", "y": "revenue_inr"}, "title": "Weekly Kurta revenue"}),
]

SQL_RULES = """You are a senior data analyst who writes DuckDB SQL for an Amazon India sales dashboard.
{schema}
Rules:
- Write ONE read-only SELECT (CTEs allowed). Use only the tables and columns above.
- Prefer f_orders for order-level questions and f_sales for product questions.
- Give columns short snake_case names; round money to whole rupees and rates to 4 decimals.
- Return at most 50 rows unless the user asks for more; sort results in a sensible order.
- Questions may be in English, Hindi or Hinglish.
- If the data cannot answer the question (e.g. customer age, profit, competitors), do not guess:
  return {{"sql": null, "reason": "<one sentence why>"}}.
Reply with JSON only, no markdown:
{{"sql": "...", "chart": {{"type": "bar" | "line" | "pie" | "none", "x": "<column>", "y": "<column>"}}, "title": "..."}}"""

ANSWER_RULES = """You explain query results to a business manager.
Use ONLY the numbers in the result table below; never invent or estimate numbers that are not there.
Write 2-4 short sentences: the direct answer first, then the most useful comparison or takeaway.
Write money in rupees with Indian units (e.g. ₹7.03 crore, ₹66.5 lakh, ₹712). Write rates as percentages.
If the table is empty, say that no data matches. Answer in the same language as the question."""


@dataclass
class AnalystResult:
    question: str
    sql: Optional[str] = None
    data: Optional[pd.DataFrame] = None
    chart: Dict[str, str] = field(default_factory=dict)
    title: str = ""
    answer: str = ""
    unverified_numbers: List[str] = field(default_factory=list)
    attempts: int = 0
    error: Optional[str] = None
    mode: str = "ai"                 # "ai" or "offline"

    @property
    def ok(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------------------- #
def build_schema(a: Analytics) -> str:
    return SCHEMA_NOTES.format(categories=", ".join(f"'{c}'" for c in a.all_categories),
                               start=a.min_date, end=a.max_date)


def parse_json(text: str) -> dict:
    """Pull the JSON object out of a model reply (tolerates ``` fences and extra prose)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("The model did not return JSON.")
    return json.loads(text[start : end + 1])


def _sql_messages(a: Analytics, question: str, history: Sequence[AnalystResult]) -> List[Dict[str, str]]:
    messages = [{"role": "system", "content": SQL_RULES.format(schema=build_schema(a))}]
    for q, out in EXAMPLES:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(out)}]
    for turn in list(history)[-HISTORY_TURNS:]:
        if turn.sql:
            messages += [{"role": "user", "content": turn.question},
                         {"role": "assistant", "content": json.dumps({"sql": turn.sql, "chart": turn.chart, "title": turn.title})}]
    messages.append({"role": "user", "content": question})
    return messages


def write_answer(llm: LLM, question: str, sql: str, df: pd.DataFrame) -> str:
    table = df.head(ROWS_FOR_ANSWER).to_csv(index=False)
    note = f"(showing {ROWS_FOR_ANSWER} of {len(df)} rows)" if len(df) > ROWS_FOR_ANSWER else f"({len(df)} rows)"
    return llm.chat([
        {"role": "system", "content": ANSWER_RULES},
        {"role": "user", "content": f"Question: {question}\n\nSQL used:\n{sql}\n\nResult table {note}:\n{table}"},
    ], max_tokens=4096)


def ask(a: Analytics, llm: Optional[LLM], question: str, history: Sequence[AnalystResult] = ()) -> AnalystResult:
    """Answer one question. Never raises: problems are returned in ``result.error``."""
    question = (question or "").strip()
    if not question:
        return AnalystResult(question, error="Please type a question.")
    if llm is None:
        return ask_offline(a, question)

    result = AnalystResult(question)
    messages = _sql_messages(a, question, history)
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result.attempts = attempt
            reply = llm.chat(messages)
            try:
                plan = parse_json(reply)
            except (ValueError, json.JSONDecodeError):
                plan, problem = {}, "Your reply was not valid JSON. Reply with the JSON object only."
            else:
                if not plan.get("sql"):
                    result.error = plan.get("reason") or "This question can't be answered from the sales data."
                    return result
                try:
                    result.data = a.run_sql(plan["sql"], limit=MAX_ROWS)
                    result.sql = plan["sql"].strip()
                    result.chart = plan.get("chart") or {}
                    result.title = plan.get("title") or question
                    break
                except Exception as exc:  # DuckDB error or blocked statement
                    problem = f"That query failed: {exc}. Fix it and reply with the corrected JSON only."
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": problem}]
        else:
            result.error = "I couldn't write a working query for that. Try rephrasing, or be more specific."
            return result

        result.answer = write_answer(llm, question, result.sql, result.data)
        result.unverified_numbers = check_numbers(result.answer, result.data)
    except LLMError as exc:
        result.error = str(exc)
    return result


# --------------------------- number check ------------------------------------ #
_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(%|percent|crore|cr\b|lakh|l\b|k\b)?", re.IGNORECASE)
_SCALE = {"crore": 1e7, "cr": 1e7, "lakh": 1e5, "l": 1e5, "k": 1e3}


def _candidates(df: pd.DataFrame) -> List[float]:
    values = []
    for col in df.select_dtypes("number").columns:
        values += [float(v) for v in df[col].dropna().tolist()]
    values.append(float(len(df)))
    return values


def _matches(x: float, unit: str, values: List[float]) -> bool:
    unit = (unit or "").lower()
    targets = [x * _SCALE[unit]] if unit in _SCALE else [x, x / 100] if unit in ("%", "percent") else [x]
    for t in targets:
        for v in values:
            tol = max(abs(v) * 0.02, 0.6 if unit in ("%", "percent") else 0.51)
            if unit in ("%", "percent"):
                if abs(v * 100 - x) <= tol * 100 or abs(v - x) <= tol:
                    return True
            elif abs(t - v) <= tol:
                return True
    return False


def check_numbers(answer: str, df: Optional[pd.DataFrame]) -> List[str]:
    """Numbers in the answer that can't be traced to the result table (years and list counters ignored)."""
    if df is None or not answer:
        return []
    values = _candidates(df)
    sums = [float(df[c].sum()) for c in df.select_dtypes("number").columns]
    flagged = []
    for match in _NUMBER.finditer(answer):
        raw, unit = match.group(1), match.group(2)
        x = float(raw.replace(",", ""))
        if not unit and (x <= 10 or 1990 <= x <= 2035):   # small counts ("top 5") and years
            continue
        if not (_matches(x, unit, values) or _matches(x, unit, sums)):
            flagged.append(match.group(0).strip())
    return flagged


# ---------------------------- offline mode ----------------------------------- #
OFFLINE_ROUTES = [
    (("city", "cities", "shahar"), "city_performance", {"type": "bar", "x": "city", "y": "revenue"}),
    (("state", "states", "rajya"), "state_performance", {"type": "bar", "x": "state", "y": "revenue"}),
    (("region", "south", "north", "east", "west"), "region_summary", {"type": "bar", "x": "region", "y": "revenue"}),
    (("size",), "size_performance", {"type": "bar", "x": "size", "y": "cancel_rate"}),
    (("category", "categories", "product", "kurta", "saree", "set"), "category_performance", {"type": "bar", "x": "category", "y": "revenue"}),
    (("fulfil", "fba", "merchant", "easy ship", "amazon-fulfilled"), "fulfilment_comparison", {"type": "bar", "x": "fulfilment", "y": "cancel_rate"}),
    (("cancel", "return", "status"), "status_breakdown", {"type": "bar", "x": "status_group", "y": "lines"}),
    (("promo", "discount", "offer"), "promotion_effect", {"type": "none"}),
    (("b2b", "business"), "b2b_summary", {"type": "none"}),
    (("weekday", "day of week", "monday", "sunday", "weekend"), "weekday_pattern", {"type": "bar", "x": "weekday", "y": "avg_revenue"}),
    (("month", "monthly"), "monthly_summary", {"type": "bar", "x": "month", "y": "revenue"}),
    (("sku", "pareto", "top product"), "sku_concentration", {"type": "none"}),
    (("trend", "daily", "over time", "week"), "daily_trend", {"type": "line", "x": "order_date", "y": "revenue"}),
    (("revenue", "sales", "kpi", "orders", "aov", "average order", "total"), "kpis", {"type": "none"}),
]


def ask_offline(a: Analytics, question: str) -> AnalystResult:
    """No API key: pick the closest built-in analysis by keyword."""
    q = question.lower()
    for words, name, chart in OFFLINE_ROUTES:
        if any(w in q for w in words):
            df = a.query(name)
            chart = chart if chart.get("x") in df.columns and chart.get("y") in df.columns else {"type": "none"}
            return AnalystResult(question, sql=a.sql(name).strip(), data=df, chart=chart,
                                 title=name.replace("_", " ").capitalize(), mode="offline",
                                 answer="AI is off (no API key), so this is the closest built-in analysis for your question.")
    return AnalystResult(question, mode="offline",
                         error="AI is off (no API key) and no built-in analysis matches. Try words like state, size, "
                               "category, cancellation, trend or month, or add a Gemini key (see README).")


# --------------------------- executive summary ------------------------------- #
def executive_summary(llm: LLM, findings) -> str:
    """Turn the computed Insights into a short brief for a manager (numbers come from the findings)."""
    facts = "\n".join(f"- {f.title}: {f.finding} Recommendation: {f.recommendation}" for f in findings)
    return llm.chat([
        {"role": "system", "content": "You are a data analyst writing for a busy e-commerce manager. Use only the facts "
                                      "given; do not add numbers. Write a 3-sentence overview, then 3 prioritised "
                                      "actions as a numbered list, each with the number that justifies it."},
        {"role": "user", "content": f"Findings from the Amazon India sales data:\n{facts}"},
    ], max_tokens=4096)
