"""
SQL Generator for AI-MADAC.
Translates optimized SQLExecutionUnits and TaskSpecs into safe, valid, dialect-aware SQL statements:
- Multi-metric SELECT queries
- Dialect handling for PostgreSQL and SQLite
- Proper quoting and aliasing
- WHERE and HAVING clauses
- ORDER BY and LIMIT
"""

import re
from typing import Any, Optional
import logging

from app.agents.sql.dialect import SQLDialect
from app.agents.sql.execution_optimizer import SQLExecutionUnit
from app.schemas.query_contract import QueryContract
from app.schemas.query_plan import TaskSpec
from app.utils.schema_resolver import SchemaResolver
from app.utils.temporal import is_temporal_column

logger = logging.getLogger(__name__)


class SQLGenerator:
    """Generates dialect-compliant SELECT statements."""

    def __init__(self, dialect_name: str = "sqlite"):
        self.dialect = SQLDialect(dialect_name)

    def generate_sql_for_unit(
        self,
        unit: SQLExecutionUnit,
        schema: dict[str, Any],
        safe_table: str,
    ) -> str:
        """
        Generate SQL query for a physical SQLExecutionUnit.
        """
        raw_cols = schema.get("columns", []) if isinstance(schema, dict) else []
        col_map = {c.get("name", "").lower(): c.get("name") for c in raw_cols if isinstance(c, dict)}

        def quote_c(name: str) -> str:
            exact = col_map.get(name.lower(), name)
            return self.dialect.quote_identifier(exact)

        def quote_expr(expr: Optional[str]) -> str:
            if not expr or expr in ("*", "total_records"):
                return "*"
            parts = re.split(r"(\s*[\*\+\-\/]\s*)", expr)
            res = []
            for part in parts:
                cleaned = part.strip()
                if cleaned in ("*", "+", "-", "/"):
                    res.append(f" {cleaned} ")
                elif cleaned:
                    clean_id = cleaned.replace('"', '').strip()
                    if clean_id.lower() in col_map:
                        res.append(self.dialect.quote_identifier(col_map[clean_id.lower()]))
                    else:
                        res.append(self.dialect.quote_identifier(clean_id))
            return "".join(res)

        # 1. Build WHERE conditions
        where_conditions = []
        op_map = {
            "=": "=", "==": "=", "equals": "=", "equal": "=",
            "!=": "!=", "<>": "!=", "not_equal": "!=", "not_equals": "!=",
            ">": ">", "greater_than": ">",
            ">=": ">=", "greater_than_or_equal": ">=", "greater_or_equal": ">=",
            "<": "<", "less_than": "<",
            "<=": "<=", "less_than_or_equal": "<=", "less_or_equal": "<=",
            "like": "LIKE", "contains": "LIKE",
        }
        for f in unit.filters:
            col_q = quote_c(f.get("column", ""))
            val = f.get("value")
            op = op_map.get(str(f.get("operator", "=")).lower(), "=")
            if isinstance(val, str):
                safe_v = val.replace("'", "''")
                if op == "LIKE":
                    where_conditions.append(f"{col_q} LIKE '%{safe_v}%'")
                else:
                    where_conditions.append(f"{col_q} {op} '{safe_v}'")
            elif val is not None:
                where_conditions.append(f"{col_q} {op} {val}")

        # 2. Add Grouping Dimensions to SELECT and NOT NULL
        select_items = []
        group_items = []
        not_null_items = []

        is_grouped = bool(unit.group_by)
        for g in unit.group_by:
            g_q = quote_c(g)
            # Check temporal
            if is_temporal_column(g, schema=schema):
                temporal_expr = self.dialect.format_temporal_expression(g_q, grain="month")
                select_items.append(f"{temporal_expr} AS {g_q}")
                group_items.append(temporal_expr)
            else:
                select_items.append(g_q)
                group_items.append(g_q)
            not_null_items.append(f"{g_q} IS NOT NULL")

        # 3. Add Measures to SELECT
        for m in unit.measures:
            meas_name = m.get("measure") or "metric"
            agg = (m.get("aggregation") or "SUM").upper()
            alias = self.dialect.quote_identifier(m.get("alias") or f"{agg.lower()}_{meas_name.lower()}")
            expr = quote_expr(m.get("measure_expression") or meas_name)

            if agg == "COUNT_DISTINCT":
                col_q = quote_c(meas_name)
                select_items.append(f"COUNT(DISTINCT {col_q}) AS {alias}")
                not_null_items.append(f"{col_q} IS NOT NULL")
            elif agg == "COUNT":
                select_items.append(f"COUNT(*) AS {alias}")
            elif agg == "AVG":
                round_expr = self.dialect.format_round(f"AVG({expr})", 2)
                select_items.append(f"{round_expr} AS {alias}")
                if expr != "*":
                    not_null_items.append(f"{expr} IS NOT NULL")
            elif agg == "MIN":
                round_expr = self.dialect.format_round(f"MIN({expr})", 2)
                select_items.append(f"{round_expr} AS {alias}")
                if expr != "*":
                    not_null_items.append(f"{expr} IS NOT NULL")
            elif agg == "MAX":
                round_expr = self.dialect.format_round(f"MAX({expr})", 2)
                select_items.append(f"{round_expr} AS {alias}")
                if expr != "*":
                    not_null_items.append(f"{expr} IS NOT NULL")
            else:  # SUM
                round_expr = self.dialect.format_round(f"SUM({expr})", 2)
                select_items.append(f"{round_expr} AS {alias}")
                if expr != "*":
                    not_null_items.append(f"{expr} IS NOT NULL")

        # 4. Build HAVING conditions
        having_conditions = []
        for h in unit.having:
            op = getattr(h, "operator", ">") if hasattr(h, "operator") else h.get("operator", ">")
            val = getattr(h, "value", 0) if hasattr(h, "value") else h.get("value", 0)
            raw_expr = getattr(h, "expression", None) if hasattr(h, "expression") else h.get("expression")
            col = getattr(h, "column", None) if hasattr(h, "column") else h.get("column")
            agg = getattr(h, "aggregation", "COUNT") if hasattr(h, "aggregation") else h.get("aggregation", "COUNT")

            if raw_expr:
                having_conditions.append(f"{raw_expr} {op} {val}")
            elif col:
                c_q = quote_c(col)
                h_agg = str(agg).upper()
                if h_agg == "COUNT":
                    having_conditions.append(f"COUNT(*) {op} {val}")
                elif h_agg == "COUNT_DISTINCT":
                    having_conditions.append(f"COUNT(DISTINCT {c_q}) {op} {val}")
                else:
                    having_conditions.append(f"{h_agg}({c_q}) {op} {val}")
            else:
                having_conditions.append(f"COUNT(*) {op} {val}")

        # Combine WHERE
        all_where = where_conditions + not_null_items
        where_clause = f" WHERE {' AND '.join(all_where)}" if all_where else ""

        # Assemble SQL
        select_clause = f"SELECT {', '.join(select_items)} FROM {self.dialect.quote_identifier(safe_table)}"

        if is_grouped:
            group_clause = f" GROUP BY {', '.join(group_items)}"
            having_clause = f" HAVING {' AND '.join(having_conditions)}" if having_conditions else ""

            # Order by first metric descending by default unless specified
            order_clause = ""
            if unit.sort_field:
                order_clause = f" ORDER BY {quote_c(unit.sort_field)} {unit.sort_direction.upper()}"
            elif unit.measures:
                first_alias = unit.measures[0].get("alias")
                if first_alias:
                    order_clause = f" ORDER BY {self.dialect.quote_identifier(first_alias)} DESC"

            limit_clause = f" LIMIT {unit.limit}" if unit.limit else " LIMIT 500"
            return f"{select_clause}{where_clause}{group_clause}{having_clause}{order_clause}{limit_clause}"
        else:
            return f"{select_clause}{where_clause}"


sql_generator = SQLGenerator()
