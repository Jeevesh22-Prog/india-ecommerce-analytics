"""DuckDB access layer: loads the SQL views, applies dashboard filters and runs named queries.

Every business question lives in its own file in ``sql/``. Queries read from two filtered views:

* ``f_sales``  - cleaned order lines (``fact_sales``) for the selected dates, states, categories, fulfilment
* ``f_orders`` - the same lines rolled up to one row per order (``agg_orders('f_sales')``)

Filter values are validated against the data before they are written into SQL, so user input can
never inject SQL. After loading, file and network access are switched off and the configuration is
locked, so ad-hoc SQL (typed by a user or written by the AI analyst) can only read these tables.
"""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import List, Optional

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = ROOT / "sql"
DATA_DIR = ROOT / "data" / "raw"
DATA_FILE = DATA_DIR / "amazon_sale_report.parquet"          # real Kaggle data (download, see README)
SAMPLE_FILE = ROOT / "data" / "sample" / "sample_sale_report.parquet"  # synthetic, same columns


def default_data_file() -> Path:
    """The real report if it has been downloaded, otherwise the synthetic sample."""
    return DATA_FILE if DATA_FILE.exists() else SAMPLE_FILE


QUERIES = sorted(p.stem for p in SQL_DIR.glob("*.sql") if not p.stem.startswith("00_"))
SIZE_ORDER = ["XS", "S", "M", "L", "XL", "XXL", "3XL", "4XL", "5XL", "6XL", "Free"]


@dataclass(frozen=True)
class Filters:
    start: Optional[date] = None
    end: Optional[date] = None
    states: tuple = ()
    categories: tuple = ()
    fulfilment: tuple = ()


# Write / admin keywords. External access is already off at the engine level; this is a second layer
# that also gives a clear error message.
_BLOCKED = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|DETACH|COPY|EXPORT|IMPORT|INSTALL|LOAD|PRAGMA|SET|RESET|CALL|CHECKPOINT|VACUUM)\b"
    r"|\b(read_\w+|glob|getenv)\s*\(",
    re.IGNORECASE,
)


def clean_sql(sql: str) -> str:
    """Strip markdown fences, comments and a trailing semicolon (LLMs often add them)."""
    text = re.sub(r"^```(?:sql)?|```$", "", (sql or "").strip(), flags=re.IGNORECASE | re.MULTILINE)
    text = re.sub(r"--[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text.strip().rstrip(";").strip()


def _quote(values) -> str:
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in values)


class Analytics:
    def __init__(self, data_file: Optional[Path] = None):
        self.data_file = Path(data_file or default_data_file())
        if not self.data_file.exists():
            raise FileNotFoundError(f"No data at {self.data_file}. See 'Data' in README.md.")
        self.is_sample = self.data_file.resolve() == SAMPLE_FILE.resolve()
        self.con = duckdb.connect(database=":memory:")
        views = (SQL_DIR / "00_views.sql").read_text(encoding="utf-8")
        self.con.execute(views.replace("{data_file}", self.data_file.as_posix().replace("'", "''")))
        # The data is now in memory: no more file or network access, and no way to turn it back on.
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")

        def distinct(col):
            return [r[0] for r in self.con.execute(f"SELECT DISTINCT {col} FROM fact_sales WHERE {col} IS NOT NULL ORDER BY 1").fetchall()]

        self.all_states = [s for s in distinct("state") if s != "Unknown"]
        self.all_categories = distinct("category")
        self.all_fulfilment = distinct("fulfilment")
        self.min_date, self.max_date = self.con.execute("SELECT MIN(order_date), MAX(order_date) FROM fact_sales").fetchone()
        self.filters: Optional[Filters] = None
        self.apply(Filters())

    # ------------------------------------------------------------------ #
    def apply(self, f: Filters) -> None:
        """(Re)create the filtered views used by every query."""
        bad = set(f.states) - set(self.all_states)
        bad |= set(f.categories) - set(self.all_categories)
        bad |= set(f.fulfilment) - set(self.all_fulfilment)
        if bad:
            raise ValueError(f"Unknown filter values: {sorted(bad)}")
        start, end = f.start or self.min_date, f.end or self.max_date
        if not (isinstance(start, date) and isinstance(end, date)):
            raise ValueError("start and end must be dates")

        where = [f"order_date BETWEEN DATE '{start.isoformat()}' AND DATE '{end.isoformat()}'"]
        if f.states:
            where.append(f"state IN ({_quote(f.states)})")
        if f.categories:
            where.append(f"category IN ({_quote(f.categories)})")
        if f.fulfilment:
            where.append(f"fulfilment IN ({_quote(f.fulfilment)})")
        self.con.execute(f"CREATE OR REPLACE VIEW f_sales AS SELECT * FROM fact_sales WHERE {' AND '.join(where)}")
        self.con.execute("CREATE OR REPLACE VIEW f_orders AS SELECT * FROM agg_orders('f_sales')")
        self.filters = f

    # ------------------------------------------------------------------ #
    @staticmethod
    def sql(name: str) -> str:
        if name not in QUERIES:
            raise KeyError(f"Unknown query '{name}'. Available: {QUERIES}")
        return (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")

    def query(self, name: str) -> pd.DataFrame:
        return self.con.execute(self.sql(name)).df()

    def run_sql(self, sql: str, limit: int = 1000) -> pd.DataFrame:
        """Read-only ad-hoc SQL for the SQL explorer and the AI analyst."""
        statement = clean_sql(sql)
        first = statement.split(None, 1)[0].upper() if statement else ""
        if first not in ("SELECT", "WITH", "DESCRIBE", "SUMMARIZE", "SHOW") or ";" in statement:
            raise ValueError("Only a single read-only SELECT / WITH / DESCRIBE / SUMMARIZE / SHOW statement is allowed.")
        blocked = _BLOCKED.search(statement)
        if blocked:
            raise ValueError(f"'{blocked.group(0).strip()}' is not allowed in read-only queries.")
        cursor = self.con.cursor()
        if first in ("SELECT", "WITH"):
            return cursor.execute(f"SELECT * FROM ({statement}) LIMIT {int(limit)}").df()
        return cursor.execute(statement).df()
