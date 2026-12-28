"""
Final Result Reconciler for AI-MADAC.
Reconciles isolated task results from the TaskResultStore into a unified,
verified analytical payload for the Visualization Agent, Report Agent, and Frontend:
- Resolves multi-metric and multi-question summaries.
- Reconciles derived calculations, comparisons, and rankings.
- Ensures all outputs are JSON-safe without NaN or Timestamp objects.
"""

from typing import Any, Optional
import pandas as pd
import logging

from app.agents.sql.task_result_store import TaskResult, TaskResultStore
from app.schemas.query_plan import QueryPlan
from app.utils.serialization import to_json_safe

logger = logging.getLogger(__name__)


class FinalResultReconciler:
    """Reconciles multi-task results into a coherent final response payload."""

    @classmethod
    def reconcile(
        cls,
        plan: QueryPlan,
        store: TaskResultStore,
        question: str,
        table_name: str,
    ) -> dict[str, Any]:
        """
        Synthesize all executed tasks into a unified sql_result and validated_result dictionary.
        """
        all_results = store.get_all_results()
        tasks_summary = []
        combined_rows = []
        combined_columns = []
        executed_sqls = []

        primary_task = plan.tasks[0] if plan.tasks else None
        last_task = plan.tasks[-1] if plan.tasks else None

        primary_scalar_val = None
        primary_formatted_val = None
        primary_metric_name = None
        primary_response_type = "SCALAR"

        # Check for calculation result
        calc_result_dict = None
        ranking_result_dict = None
        comparison_result_dict = None

        for task in plan.tasks:
            tr = all_results.get(task.task_id)
            if not tr:
                continue

            if tr.sql:
                executed_sqls.append(tr.sql)

            tasks_summary.append({
                "task_id": tr.task_id,
                "description": task.description or task.task_id,
                "intent": task.intent,
                "status": tr.status,
                "metric_name": tr.metric_name,
                "scalar_value": tr.scalar_value,
                "formatted_value": tr.formatted_value,
                "row_count": tr.row_count,
                "columns": tr.columns,
                "error": tr.error,
                "metadata": tr.metadata,
            })

            # Check if calculation
            if task.intent == "CALCULATION" and tr.metadata.get("calculation"):
                calc_result_dict = tr.metadata["calculation"]

            # Check if ranking
            if task.intent == "RANKING" and tr.metadata.get("ranking"):
                ranking_result_dict = tr.metadata["ranking"]

            # Check if comparison
            if task.intent == "COMPARISON" and tr.metadata.get("comparison"):
                comparison_result_dict = tr.metadata["comparison"]

        # Determine primary display dataset and response type
        # 1. If multi-metric grouped query exists (e.g. Sales and Profit by Region)
        multi_metric_task = next(
            (t for t in plan.tasks if t.intent == "AGGREGATION" and bool(t.group_by) and all_results.get(t.task_id) and all_results[t.task_id].rows),
            None
        )
        if multi_metric_task:
            tr = all_results[multi_metric_task.task_id]
            combined_columns = list(tr.columns)
            combined_rows = list(tr.rows)
            primary_response_type = "GROUPED"

            # Check if another grouped task exists with the same group dimension (e.g. T2 Profit by Region)
            other_grouped = [
                t for t in plan.tasks
                if t.task_id != multi_metric_task.task_id and t.intent == "AGGREGATION" and t.group_by == multi_metric_task.group_by and all_results.get(t.task_id)
            ]
            if other_grouped:
                # Merge columns into combined table
                df_merged = pd.DataFrame(combined_rows)
                for ot in other_grouped:
                    otr = all_results[ot.task_id]
                    df_ot = pd.DataFrame(otr.rows)
                    group_cols = [c for c in multi_metric_task.group_by if c in df_merged.columns and c in df_ot.columns]
                    if group_cols:
                        meas_cols = [c for c in df_ot.columns if c not in group_cols]
                        if meas_cols:
                            df_merged = pd.merge(df_merged, df_ot[group_cols + meas_cols], on=group_cols, how="outer")
                combined_columns = df_merged.columns.tolist()
                combined_rows = to_json_safe(df_merged)

        elif last_task and all_results.get(last_task.task_id) and all_results[last_task.task_id].rows:
            tr = all_results[last_task.task_id]
            combined_columns = list(tr.columns)
            combined_rows = list(tr.rows)
            primary_response_type = last_task.answer_type
            primary_scalar_val = tr.scalar_value
            primary_formatted_val = tr.formatted_value
            primary_metric_name = tr.metric_name

        elif primary_task and all_results.get(primary_task.task_id):
            tr = all_results[primary_task.task_id]
            combined_columns = list(tr.columns)
            combined_rows = list(tr.rows)
            primary_response_type = primary_task.answer_type
            primary_scalar_val = tr.scalar_value
            primary_formatted_val = tr.formatted_value
            primary_metric_name = tr.metric_name

        # If there is a calculation task, make its scalar value prominently available
        calc_task = next((t for t in plan.tasks if t.intent == "CALCULATION" and all_results.get(t.task_id)), None)
        if calc_task:
            ctr = all_results[calc_task.task_id]
            if ctr.scalar_value is not None and primary_response_type == "SCALAR":
                primary_scalar_val = ctr.scalar_value
                primary_formatted_val = ctr.formatted_value
                primary_metric_name = ctr.metric_name

        combined_sql = ";\n\n".join(executed_sqls) if executed_sqls else "-- Multi-task plan"

        result_data = {
            "query": combined_sql,
            "source_question": question,
            "analysis_plan": plan.to_dict(),
            "columns": combined_columns,
            "rows": combined_rows[:1000],
            "row_count": len(combined_rows),
            "displayed_row_count": len(combined_rows[:1000]),
            "response_type": primary_response_type,
            "scalar_value": primary_scalar_val,
            "formatted_value": primary_formatted_val,
            "metric_name": primary_metric_name,
            "calculation_result": calc_result_dict,
            "ranking_result": ranking_result_dict,
            "comparison_result": comparison_result_dict,
            "tasks_summary": tasks_summary,
            "task_results": store.to_dict(),
        }

        validated_result = {
            "question_id": plan.query_id,
            "dataset_id": plan.dataset_id,
            "operation": plan.final_operation,
            "columns_used": combined_columns,
            "group_by": primary_task.group_by if primary_task else [],
            "result": combined_rows[:1000],
            "row_count": len(combined_rows),
            "validated": True,
            "query": combined_sql,
            "response_type": primary_response_type,
            "scalar_value": primary_scalar_val,
            "formatted_value": primary_formatted_val,
            "metric_name": primary_metric_name,
            "calculation_result": calc_result_dict,
            "tasks_summary": tasks_summary,
            "task_results": store.to_dict(),
        }

        return {
            "sql_query": combined_sql,
            "sql_result": result_data,
            "validated_result": validated_result,
        }
