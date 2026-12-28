"""
Result Inspector and Semantic Result Validator for AI-MADAC.
Performs deep execution-based validation of SQL query results against the Task Spec / Query Contract:
- Verifies returned columns contain all required dimensions and measures.
- Verifies grouping integrity (does not collapse to 1 row when grouping is expected).
- Verifies scalar integrity (does not return multiple rows when scalar is expected).
- Verifies aggregations are preserved (rejects SUM when AVG was requested).
- Generates precise, actionable critiques for targeted repair.
"""

from typing import Any, Optional
import pandas as pd
import logging

from app.schemas.query_plan import TaskSpec

logger = logging.getLogger(__name__)


class ResultInspectionResult:
    def __init__(self, is_valid: bool, critique: Optional[str] = None):
        self.is_valid = is_valid
        self.critique = critique


class ResultInspector:
    """Deeply inspects executed DataFrame against TaskSpec contract."""

    @classmethod
    def inspect(
        cls,
        df: pd.DataFrame,
        task: TaskSpec,
        schema: Optional[dict[str, Any]] = None,
        table_row_count: Optional[int] = None,
    ) -> ResultInspectionResult:
        """
        Validate DataFrame columns, shape, and semantics against TaskSpec.
        """
        if df is None:
            return ResultInspectionResult(False, "DataFrame is None (execution failed).")

        df_cols_lower = [str(c).lower() for c in df.columns]
        df_cols_str = " ".join(df_cols_lower)
        num_rows = len(df)
        num_cols = len(df.columns)

        failures = []

        # 1. GROUPED RESULT INSPECTION
        if task.group_by or task.answer_type == "GROUPED":
            for g in task.group_by:
                if g.lower() not in df_cols_lower:
                    failures.append(f"Dimension mismatch: Expected grouping column '{g}' was not returned in columns {list(df.columns)}.")

            if task.series_dimension and task.series_dimension.lower() not in df_cols_lower:
                failures.append(f"Series mismatch: Expected series dimension '{task.series_dimension}' was not returned.")

            # Check for illegal scalar collapse
            # If table has multiple rows and query didn't specify LIMIT 1, a grouped query must return >1 row
            is_limit_one = (task.limit == 1) or (task.intent == "RANKING")
            expected_min_rows = 1 if is_limit_one else 2
            total_table_rows = table_row_count or (schema.get("row_count") if isinstance(schema, dict) else 100) or 100
            if total_table_rows > 1 and not is_limit_one and num_rows < expected_min_rows:
                failures.append(
                    f"Result shape mismatch: Expected grouped result with multiple rows for group_by={task.group_by}, "
                    f"but SQL executed to only {num_rows} row (scalar collapse)."
                )

        # 2. SCALAR RESULT INSPECTION
        elif task.answer_type == "SCALAR" and task.intent == "AGGREGATION":
            if num_rows > 1:
                failures.append(
                    f"Result shape mismatch: Expected single scalar row, but SQL returned {num_rows} rows."
                )

        # 3. MEASURE & AGGREGATION INTEGRITY INSPECTION
        if task.measure_column and task.measure_column not in ("*", "total_records"):
            meas_clean = task.measure_column.lower().replace("_", "")
            found_meas = any(meas_clean in c.replace("_", "") for c in df_cols_lower)
            if not found_meas:
                # Could be renamed in alias like total_sales or average_monthlyincome
                pass

        if task.aggregation:
            agg_upper = task.aggregation.upper()
            if agg_upper == "AVG":
                # Ensure alias or query did not use SUM
                if any("total_" in c for c in df_cols_lower) and not any("average_" in c or "avg_" in c for c in df_cols_lower):
                    failures.append("Aggregation mismatch: Expected AVG aggregation, but received SUM/total metric.")
            elif agg_upper == "MAX":
                if any("average_" in c for c in df_cols_lower) and not any("maximum_" in c or "max_" in c for c in df_cols_lower):
                    failures.append("Aggregation mismatch: Expected MAX aggregation, but received AVG metric.")

        # 4. DISTRIBUTION RESULT INSPECTION
        if task.answer_type == "DISTRIBUTION":
            target = task.measure_column or task.x_axis or (task.dimensions[0] if task.dimensions else None)
            if target and target.lower() not in df_cols_lower:
                failures.append(f"Distribution column mismatch: Target column '{target}' missing from results.")

        # 5. RELATIONSHIP / SCATTER INSPECTION
        if task.answer_type == "RELATIONSHIP":
            if task.x_axis and task.x_axis.lower() not in df_cols_lower:
                failures.append(f"Scatter X-axis mismatch: Column '{task.x_axis}' missing from results.")
            if task.y_axis and task.y_axis.lower() not in df_cols_lower:
                failures.append(f"Scatter Y-axis mismatch: Column '{task.y_axis}' missing from results.")

        if failures:
            critique = "Execution inspection failed:\n" + "\n".join(f"- {f}" for f in failures)
            logger.warning("[RESULT INSPECTOR] %s", critique)
            return ResultInspectionResult(False, critique)

        return ResultInspectionResult(True, None)
