"""The three fixed SQL templates and their parameter plumbing."""

import logging
from pathlib import Path

import pandas as pd

from prozorro.db import connect_ro
from prozorro.investigations.params import extract_param

logger = logging.getLogger(__name__)

# A supplier is identified by its EDRPOU code, not by the name string: the same
# company is spelled several ways in Prozorro, so grouping by name splits it into
# several rows and undercounts its wins (measured on the live data: the top supplier
# had 2,960 wins by name vs 3,188 by code). The name shown is any_value() of its spellings.
#
# Masking convention ("Оборонний постачальник" / "Приховано") baked directly
# into every template below, so (unlike free-form generated SQL) this
# exclusion can never be skipped by an LLM that didn't fully comply with a
# prompt rule.
_MASKED_SUPPLIER_EXCLUSION = (
    "supplier_name NOT ILIKE '%оборонний постачальник%' "
    "AND supplier_name NOT ILIKE '%приховано%'"
)


def _run_query(db_path: Path, sql: str, params: list) -> pd.DataFrame:
    logger.debug("investigation SQL params=%s\n%s", params, sql.strip())
    con = connect_ro(db_path)
    try:
        return con.execute(sql, params).fetchdf()
    finally:
        con.close()


# --------------------------------------------------------------------------
# Template 1: Tender splitting (дроблення)
# --------------------------------------------------------------------------
# Ukrainian procurement law exempts purchases below a threshold (~100,000
# UAH) from open competitive bidding — repeatedly awarding several
# just-under-the-threshold contracts to the same supplier is a classic way
# to dodge that requirement without ever triggering a single tender over
# the limit.

_SPLITTING_SQL_TEMPLATE = f"""
SELECT buyer_name, any_value(supplier_name) AS supplier_name, supplier_edrpou,
       COUNT(*) AS n_contracts,
       SUM(awarded_amount) AS total_amount,
       MIN(awarded_amount) AS min_amount, MAX(awarded_amount) AS max_amount,
       string_agg(tender_number, ', ') AS tender_numbers
FROM tenders
WHERE awarded_amount BETWEEN 90000 AND 99999
  AND buyer_name IS NOT NULL AND supplier_edrpou IS NOT NULL
  AND {_MASKED_SUPPLIER_EXCLUSION}
  {{buyer_filter}}
GROUP BY buyer_name, supplier_edrpou
HAVING COUNT(*) >= 3
ORDER BY n_contracts DESC, total_amount DESC
LIMIT 20
"""


def run_splitting(db_path: Path, llm_model: str, query: str) -> pd.DataFrame:
    buyer = extract_param(
        llm_model, query, "buyer_name",
        "конкретний замовник, якщо згаданий — інакше NONE (перевірка йде по всій базі)",
        example_query="Чи є дроблення тендерів у Департаменту муніципальної безпеки ОМР?",
        example_answer="Департамент муніципальної безпеки ОМР",
    )
    if buyer:
        sql = _SPLITTING_SQL_TEMPLATE.format(buyer_filter="AND buyer_name ILIKE ?")
        params = [f"%{buyer}%"]
    else:
        sql = _SPLITTING_SQL_TEMPLATE.format(buyer_filter="")
        params = []
    return _run_query(db_path, sql, params)


# --------------------------------------------------------------------------
# Template 2: Local monopoly / favoritism (улюблені постачальники)
# --------------------------------------------------------------------------

_MONOPOLY_SQL = f"""
SELECT any_value(supplier_name) AS supplier_name, supplier_edrpou,
       COUNT(*) AS n_wins, SUM(awarded_amount) AS total_amount,
       string_agg(tender_number, ', ') AS tender_numbers
FROM tenders
WHERE buyer_name ILIKE ?
  AND supplier_edrpou IS NOT NULL
  AND {_MASKED_SUPPLIER_EXCLUSION}
GROUP BY supplier_edrpou
ORDER BY n_wins DESC, total_amount DESC
LIMIT 20
"""


def run_monopoly(db_path: Path, llm_model: str, query: str) -> pd.DataFrame | None:
    buyer = extract_param(
        llm_model, query, "buyer_name",
        "замовник, чиїх постачальників перевіряємо на фаворитизм",
        example_query="Чи є монополія постачальників для Департаменту муніципальної безпеки ОМР?",
        example_answer="Департамент муніципальної безпеки ОМР",
    )
    if not buyer:
        return None
    return _run_query(db_path, _MONOPOLY_SQL, [f"%{buyer}%"])


# --------------------------------------------------------------------------
# Template 3: Apples-to-apples overpricing for one exact item
# --------------------------------------------------------------------------
# Unlike generate_sql()'s free-form CTE pattern (which an LLM could still
# widen to a whole category — see V9's fix), this template structurally
# can only ever compare an item to statistics computed over that exact
# same ILIKE pattern — there is no broader-category code path here at all.

_OVERPRICING_SQL = """
WITH item_stats AS (
    SELECT AVG(unit_amount) AS avg_unit_amount,
           MEDIAN(unit_amount) AS median_unit_amount,
           MAX(unit_amount) AS max_unit_amount,
           COUNT(*) AS sample_size
    FROM items
    WHERE description ILIKE ? AND unit_amount IS NOT NULL
)
SELECT t.tender_number, i.description, i.unit_amount,
       s.avg_unit_amount, s.median_unit_amount, s.sample_size,
       (i.unit_amount / s.median_unit_amount) AS ratio_to_median
FROM items i
JOIN item_stats s ON TRUE
JOIN tenders t ON t.tender_id = i.tender_id
WHERE i.description ILIKE ?
  AND i.unit_amount = s.max_unit_amount
"""


def run_overpricing(db_path: Path, llm_model: str, query: str) -> pd.DataFrame | None:
    item = extract_param(
        llm_model, query, "item_name",
        "конкретна модель чи тип товару, напр. 'Mavic 3T'",
        example_query="Чи є переплата за Mavic 3T?",
        example_answer="Mavic 3T",
    )
    if not item:
        return None
    pattern = f"%{item}%"
    return _run_query(db_path, _OVERPRICING_SQL, [pattern, pattern])
