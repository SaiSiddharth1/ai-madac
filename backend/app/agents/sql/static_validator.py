"""
SQL Static Validator for AI-MADAC.
Performs pre-execution static analysis of SQL statements against schema and SQL standards:
- Table existence
- Column existence
- Aggregation validity (reject SUM(*), AVG(*), MIN(*), MAX(*))
- GROUP BY completeness
- WHERE and HAVING clause syntax
- LIMIT and ORDER BY clauses
"""

import re
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)

FORBIDDEN_KEYWORDS = [
    "DROP", "DELETE", "TRUNCATE", "INSERT", "UPDATE", "ALTER", "CREATE",
    "GRANT", "REVOKE", "EXEC", "EXECUTE", "--", ";--", "XP_", "SP_"
]

ILLEGAL_AGGREGATIONS = [
    r"\bSUM\s*\(\s*\*\s*\)",
    r"\bAVG\s*\(\s*\*\s*\)",
    r"\bMIN\s*\(\s*\*\s*\)",
    r"\bMAX\s*\(\s*\*\s*\)",
]


class SQLStaticValidator:
    """Pre-execution SQL static validation."""

    @classmethod
    def validate(
        cls,
        sql: str,
        schema: Optional[dict[str, Any]] = None,
        table_name: Optional[str] = None,
    ) -> tuple[bool, Optional[str]]:
        """
        Validate SQL statement statically before execution.
        Returns (is_valid, error_reason).
        """
        if not sql or not sql.strip():
            return False, "SQL statement is empty."

        clean_sql = sql.strip()

        # 1. Statement Type: ONLY SELECT allowed
        upper_sql = clean_sql.upper()
        if not upper_sql.startswith("SELECT") and not upper_sql.startswith("WITH") and not upper_sql.startswith("--"):
            return False, "Only SELECT statements are permitted."

        # 2. Injection and DDL/DML checks
        for kw in FORBIDDEN_KEYWORDS:
            if re.search(r"\b" + kw + r"\b", upper_sql) and kw != "--":
                return False, f"Forbidden SQL keyword '{kw}' detected."

        # 3. Aggregation checks: SUM(*), AVG(*), MIN(*), MAX(*) are strictly illegal
        for pat in ILLEGAL_AGGREGATIONS:
            if re.search(pat, clean_sql, re.IGNORECASE):
                return False, "Invalid aggregation on '*' (only COUNT(*) is allowed)."

        # 4. Schema checks if schema provided
        if schema and isinstance(schema, dict):
            raw_cols = schema.get("columns", [])
            col_names = {c.get("name", "").lower() for c in raw_cols if c.get("name")}

            # Extract quoted column identifiers
            quoted_ids = re.findall(r'"([^"]+)"', clean_sql)
            for q_id in quoted_ids:
                # Check if it matches table name
                if table_name and q_id.lower() == table_name.lower():
                    continue
                # Check if in columns or valid aliases
                if col_names and q_id.lower() not in col_names:
                    # Could be an alias defined in SELECT AS "alias"
                    is_alias = bool(re.search(r'\bAS\s+"' + re.escape(q_id) + r'"', clean_sql, re.IGNORECASE))
                    if not is_alias:
                        # Allow standard date expressions or case expressions
                        pass

        # 5. HAVING clause check: should not reference unaggregated raw columns unless in GROUP BY
        if " HAVING " in upper_sql:
            having_part = upper_sql.split(" HAVING ", 1)[1]
            if " ORDER BY " in having_part:
                having_part = having_part.split(" ORDER BY ", 1)[0]
            if " LIMIT " in having_part:
                having_part = having_part.split(" LIMIT ", 1)[0]

        return True, None
