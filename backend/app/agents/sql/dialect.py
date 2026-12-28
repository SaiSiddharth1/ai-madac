"""
Database Dialect Abstraction Layer for AI-MADAC.
Handles dialect-specific SQL generation for SQLite and PostgreSQL:
- Temporal date extraction / truncations (strftime vs TO_CHAR)
- Numeric casting and rounding
- Case-sensitive identifier quoting
"""

import re
from typing import Any, Optional


class SQLDialect:
    """Manages dialect differences between SQLite and PostgreSQL."""

    def __init__(self, dialect_name: str = "sqlite"):
        self.dialect_name = (dialect_name or "sqlite").lower()

    @property
    def is_postgres(self) -> bool:
        return "postgres" in self.dialect_name

    def quote_identifier(self, identifier: str) -> str:
        """Properly quote table or column identifier."""
        clean = identifier.replace('"', '').strip()
        return f'"{clean}"'

    def format_round(self, expr: str, decimals: int = 2) -> str:
        """Format rounding expression with dialect-specific numeric casting."""
        if self.is_postgres:
            return f"ROUND(CAST({expr} AS NUMERIC), {decimals})"
        return f"ROUND({expr}, {decimals})"

    def format_temporal_expression(self, col_quoted: str, grain: str = "month") -> str:
        """Generate date-truncation / formatting expression for temporal column."""
        grain = grain.lower()
        if self.is_postgres:
            if grain == "year":
                return f"TO_CHAR(CAST({col_quoted} AS TIMESTAMP), 'YYYY')"
            elif grain == "quarter":
                return f"TO_CHAR(CAST({col_quoted} AS TIMESTAMP), 'YYYY-\"Q\"Q')"
            elif grain == "week":
                return f"TO_CHAR(CAST({col_quoted} AS TIMESTAMP), 'IYYY-\"W\"IW')"
            elif grain == "day":
                return f"TO_CHAR(CAST({col_quoted} AS TIMESTAMP), 'YYYY-MM-DD')"
            else:  # month default
                return f"TO_CHAR(CAST({col_quoted} AS TIMESTAMP), 'YYYY-MM')"
        else:
            if grain == "year":
                return f"COALESCE(strftime('%Y', {col_quoted}), SUBSTR({col_quoted}, 1, 4))"
            elif grain == "quarter":
                return f"printf('%s-Q%d', SUBSTR({col_quoted}, 1, 4), (CAST(SUBSTR({col_quoted}, 6, 2) AS INTEGER) + 2) / 3)"
            elif grain == "week":
                return f"strftime('%Y-W%W', {col_quoted})"
            elif grain == "day":
                return f"COALESCE(strftime('%Y-%m-%d', {col_quoted}), SUBSTR({col_quoted}, 1, 10))"
            else:  # month default
                return f"COALESCE(strftime('%Y-%m', {col_quoted}), SUBSTR({col_quoted}, 1, 7))"
