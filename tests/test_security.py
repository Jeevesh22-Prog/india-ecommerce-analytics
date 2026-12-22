"""Ad-hoc SQL (typed by a user or written by the AI) must only ever read the sales tables."""

import pytest

from analytics.db import clean_sql

BAD = [
    "DROP TABLE raw_sales",
    "SELECT 1; DROP TABLE raw_sales",
    "DELETE FROM raw_sales",
    "COPY fact_sales TO 'leak.csv'",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_text('C:/Users/secret.txt')",
    "SELECT * FROM glob('*')",
    "SELECT getenv('GEMINI_API_KEY')",
    "WITH x AS (SELECT 1) INSERT INTO raw_sales SELECT * FROM x",
    "ATTACH 'other.db'",
    "INSTALL httpfs",
    "SET enable_external_access = true",
]


@pytest.mark.parametrize("sql", BAD)
def test_dangerous_sql_is_rejected(a, sql):
    with pytest.raises(Exception):
        a.run_sql(sql)
    assert a.con.execute("SELECT COUNT(*) FROM raw_sales").fetchone()[0] > 0


def test_files_cannot_be_read_even_with_plain_select(a):
    # Not caught by the keyword check, so this proves the engine itself has file access switched off.
    with pytest.raises(Exception, match="(?i)permission|disabled|external"):
        a.run_sql(f"SELECT * FROM '{a.data_file.as_posix()}' LIMIT 1")


def test_engine_settings_are_locked(a):
    with pytest.raises(Exception):
        a.con.execute("SET enable_external_access = true")


def test_markdown_fences_and_comments_are_stripped():
    assert clean_sql("```sql\nSELECT 1 -- note\n;\n```") == "SELECT 1"
    assert clean_sql("/* hi */ SELECT 2;") == "SELECT 2"


def test_fenced_llm_sql_still_runs(a):
    assert a.run_sql("```sql\nSELECT COUNT(*) AS n FROM f_orders;\n```")["n"].iloc[0] > 0
