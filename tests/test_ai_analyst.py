"""AI analyst logic, tested with a scripted fake model (no API key or network needed)."""

import json

import pytest

from analytics import ai_analyst as ai


class FakeLLM:
    label = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, max_tokens=0):
        self.calls.append(messages)
        return self.replies.pop(0)


TOP_STATES = {"sql": "SELECT state, ROUND(SUM(revenue)) AS revenue_inr FROM f_orders WHERE state <> 'Unknown' "
                     "GROUP BY state ORDER BY revenue_inr DESC LIMIT 3",
              "chart": {"type": "bar", "x": "state", "y": "revenue_inr"}, "title": "Top states"}


def test_question_to_sql_to_answer(a):
    fake = FakeLLM(json.dumps(TOP_STATES), "The top state is shown first.")
    res = ai.ask(a, fake, "top 3 states by revenue")
    assert res.ok and res.attempts == 1 and len(res.data) == 3
    assert res.chart["x"] == "state" and res.answer.startswith("The top state")
    # the answer call sees the real result table
    assert res.data["state"].iloc[0] in fake.calls[1][-1]["content"]


def test_broken_sql_is_repaired_using_the_error(a):
    broken = dict(TOP_STATES, sql="SELECT stat, SUM(revenue) FROM f_orders GROUP BY 1")
    fake = FakeLLM("```json\n" + json.dumps(broken) + "\n```", json.dumps(TOP_STATES), "ok")
    res = ai.ask(a, fake, "top states")
    assert res.ok and res.attempts == 2
    assert "failed" in fake.calls[1][-1]["content"] and "stat" in fake.calls[1][-1]["content"]


def test_gives_up_after_two_failures(a):
    bad = json.dumps({"sql": "SELECT nope FROM nowhere"})
    res = ai.ask(a, FakeLLM(bad, bad), "x")
    assert not res.ok and res.data is None


def test_unsafe_sql_from_the_model_is_never_run(a):
    res = ai.ask(a, FakeLLM(json.dumps({"sql": "DROP TABLE raw_sales"}), json.dumps({"sql": "SELECT * FROM read_csv('x')"})), "x")
    assert not res.ok
    assert a.con.execute("SELECT COUNT(*) FROM raw_sales").fetchone()[0] > 0


def test_unanswerable_question_is_declined(a):
    res = ai.ask(a, FakeLLM(json.dumps({"sql": None, "reason": "There is no customer age in this data."})), "average customer age?")
    assert not res.ok and "age" in res.error


def test_follow_up_questions_get_earlier_sql_as_context(a):
    first = ai.ask(a, FakeLLM(json.dumps(TOP_STATES), "ok"), "top 3 states by revenue")
    fake = FakeLLM(json.dumps(TOP_STATES), "ok")
    ai.ask(a, fake, "now only for Kurta", history=[first])
    sent = json.dumps(fake.calls[0])
    assert "top 3 states by revenue" in sent and "revenue_inr" in sent


def test_made_up_numbers_are_flagged(a):
    df = a.run_sql(TOP_STATES["sql"])
    real = df["revenue_inr"].iloc[0]
    answer = f"{df['state'].iloc[0]} leads with ₹{real / 1e5:.1f} lakh. Total sales were ₹98.76 crore."
    assert ai.check_numbers(answer, df) == ["98.76 crore"]


def test_rates_years_and_small_counts_are_not_flagged(a):
    kpis = a.query("kpis")
    rate = kpis["cancel_rate"].iloc[0] * 100
    assert ai.check_numbers(f"In 2022, the top 5 states... cancellation rate was {rate:.1f}%.", kpis) == []


def test_offline_mode_uses_built_in_analysis(a):
    res = ai.ask(a, None, "Which size is cancelled most?")
    assert res.ok and res.mode == "offline" and "size" in res.data.columns


def test_empty_question():
    assert ai.ask(None, None, "   ").error


@pytest.mark.parametrize("reply", ['{"sql": "SELECT 1"}', 'Sure! ```json\n{"sql": "SELECT 1"}\n```'])
def test_json_is_extracted_from_chatty_replies(reply):
    assert ai.parse_json(reply)["sql"] == "SELECT 1"
