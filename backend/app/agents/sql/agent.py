"""
SQL Agent for AI-MADAC.
Translates structured Query Contracts and natural language questions into safe,
deterministic SQL queries, executes them against PostgreSQL/SQLite, and validates the result shape.
"""

import datetime
from decimal import Decimal
import json
import logging
import re
from typing import Any, Optional

import pandas as pd
import sqlalchemy as sa
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.state import AgentState
from app.agents.sql.coverage_validator import TaskCoverageValidator
from app.agents.sql.decomposer import query_decomposer
from app.agents.sql.dependency_graph import DependencyGraph
from app.agents.sql.execution_optimizer import SQLExecutionOptimizer, SQLExecutionUnit
from app.agents.sql.generator import sql_generator
from app.agents.sql.repair_loop import sql_repair_loop
from app.agents.sql.result_inspector import ResultInspector
from app.agents.sql.result_validator import SQLResultValidator
from app.agents.sql.reconciler import FinalResultReconciler
from app.agents.sql.task_result_store import TaskResult, TaskResultStore
from app.analytics.calculation_engine import CalculationEngine
from app.core.llm_provider import extract_llm_text, get_llm
from app.db.database import sync_engine
from app.schemas.query_contract import QueryContract, AnalysisSpec
from app.schemas.analysis_spec_validator import AnalysisSpecValidator
from app.schemas.query_plan import QueryPlan, TaskSpec
from app.utils.schema_resolver import SchemaResolver
from app.utils.serialization import to_json_safe
from app.utils.sql_validator import sanitize_table_name, validate_sql
from app.utils.temporal import is_temporal_column

logger = logging.getLogger(__name__)

SQL_AGENT_PROMPT = """You are an expert SQL Data Analyst Agent.
Your task is to write a PostgreSQL/SQLite compatible SELECT query to answer the user's question based on the provided table schema.

CRITICAL RULES:
1. ONLY generate SELECT statements. Never write INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, or CREATE.
2. Use the EXACT table name provided in double quotes: "{table_name}".
3. Use the EXACT column names provided in double quotes.
4. If the question asks for a single scalar metric (e.g. "total revenue", "total quantity", "average price") with NO grouping requested, NEVER use GROUP BY! Return a single scalar row.
5. If the user asks for grouping (e.g. "by country"), GROUP BY the requested dimension.
6. For unique/distinct counting (e.g. "unique customers"), use COUNT(DISTINCT "column_name").
7. If calculating revenue and no 'revenue' column exists, but 'Quantity' and 'UnitPrice' exist, use SUM("Quantity" * "UnitPrice").
8. Apply NOT NULL filters to grouping dimensions and numeric measures.
9. Output ONLY the raw SQL query. Do NOT include markdown code blocks or explanations.

Schema details for table "{table_name}":
{schema_description}
"""


class SQLAgent:
    """
    SQL Agent executing deterministic and validated queries based on the Query Contract.
    """

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm(temperature=0.0)
        return self._llm

    def run(self, state: AgentState) -> dict[str, Any]:
        """
        Execute SQL query based on Query Contract and return validated tabular data.
        """
        table_name = state.get("table_name", "")
        question = state.get("question", "")
        schema = state.get("schema", {})
        query_id = state.get("query_id", "")
        dataset_id = state.get("dataset_id", "")

        safe_table = sanitize_table_name(table_name)
        if not safe_table:
            return {
                "errors": ["Invalid table name provided for SQL execution."],
                "sql_result": None,
            }

        # Handle metadata questions directly
        q_clean = question.lower().strip()
        schema_cols = schema.get("columns", [])
        if re.search(r"\b(?:how many|number of|count of)\s+columns\b", q_clean):
            col_count = len(schema_cols)
            return {
                "sql_query": f"-- Schema inspection\nSELECT {col_count} AS total_columns",
                "sql_result": {
                    "query": f"SELECT {col_count} AS total_columns",
                    "source_question": question,
                    "columns": ["total_columns"],
                    "rows": [{"total_columns": col_count}],
                    "row_count": 1,
                    "displayed_row_count": 1,
                    "response_type": "SCALAR",
                    "scalar_value": col_count,
                    "formatted_value": str(col_count),
                    "metric_name": "Total Columns",
                },
                "validated_result": {
                    "question_id": query_id,
                    "dataset_id": dataset_id,
                    "operation": "METADATA",
                    "columns_used": ["total_columns"],
                    "result": [{"total_columns": col_count}],
                    "row_count": 1,
                    "validated": True,
                    "query": f"SELECT {col_count} AS total_columns",
                },
                "agents_used": state.get("agents_used", []) + ["sql_agent"],
            }

        if re.search(r"\b(?:what are the column names|column names|list (?:the )?columns|what columns)\b", q_clean):
            rows = [{"column_name": c.get("name"), "data_type": str(c.get("dtype"))} for c in schema_cols]
            return {
                "sql_query": "-- Schema inspection\nSELECT column_name, data_type FROM schema",
                "sql_result": {
                    "query": "SELECT column_name, data_type FROM schema",
                    "source_question": question,
                    "columns": ["column_name", "data_type"],
                    "rows": rows,
                    "row_count": len(rows),
                    "displayed_row_count": len(rows),
                    "response_type": "GROUPED",
                },
                "validated_result": {
                    "question_id": query_id,
                    "dataset_id": dataset_id,
                    "operation": "METADATA",
                    "columns_used": ["column_name", "data_type"],
                    "result": rows,
                    "row_count": len(rows),
                    "validated": True,
                    "query": "SELECT column_name, data_type FROM schema",
                },
                "agents_used": state.get("agents_used", []) + ["sql_agent"],
            }

        # Step 0: Direct dataset-agnostic metadata & profiling handlers
        if re.search(r"\b(?:missing values?|null values?|empty values?|na values?|nan values?|which columns.*missing|columns.*missing)\b", q_clean):
            all_cols = [str(c.get("name")) for c in schema_cols if isinstance(c, dict) and c.get("name")]
            try:
                miss_sql = f'SELECT * FROM "{safe_table}"'
                df_all = pd.read_sql(sa.text(miss_sql), con=sync_engine)
                total_len = len(df_all)
                miss_rows = []
                for col in all_cols:
                    if col not in df_all.columns:
                        continue
                    s = df_all[col]
                    null_cnt = int(s.isna().sum())
                    empty_cnt = int((s.astype(str).str.strip() == "").sum()) if s.dtype == object else 0
                    missing_cnt = max(null_cnt, 0) + max(empty_cnt, 0)
                    miss_rows.append({
                        "column": col,
                        "missing_count": missing_cnt,
                        "missing_pct": round((missing_cnt / total_len) * 100, 2) if total_len else 0.0,
                        "non_null_count": total_len - missing_cnt,
                    })
                miss_rows.sort(key=lambda r: r["missing_count"], reverse=True)
                miss_cols = ["column", "missing_count", "missing_pct", "non_null_count"]
                return {
                    "sql_query": miss_sql,
                    "sql_result": {
                        "query": miss_sql,
                        "source_question": question,
                        "columns": miss_cols,
                        "rows": miss_rows,
                        "row_count": len(miss_rows),
                        "displayed_row_count": len(miss_rows),
                        "response_type": "GROUPED",
                        "metric_name": "Missing Values Summary",
                    },
                    "validated_result": {
                        "question_id": query_id,
                        "dataset_id": dataset_id,
                        "operation": "SUMMARY",
                        "columns_used": miss_cols,
                        "result": miss_rows,
                        "row_count": len(miss_rows),
                        "validated": True,
                        "query": miss_sql,
                        "response_type": "GROUPED",
                    },
                    "agents_used": state.get("agents_used", []) + ["sql_agent"],
                }
            except Exception as e:
                logger.warning("Missing value inspection failed: %s", e)

        if re.search(r"\bunique values?\b.*\bcategorical\b|\bcategorical\b.*\bunique\b", q_clean):
            cat_cols = [
                str(c.get("name"))
                for c in schema_cols
                if isinstance(c, dict)
                and c.get("name")
                and (
                    c.get("semantic_type") == "categorical"
                    or (
                        not c.get("semantic_type")
                        and not any(t in str(c.get("dtype", "")).lower() for t in ("int", "float", "double", "decimal", "numeric", "number", "datetime", "timestamp"))
                    )
                )
            ]
            try:
                if cat_cols:
                    quoted_cat = ", ".join(f'"{c}"' for c in cat_cols)
                    cat_sql = f'SELECT {quoted_cat} FROM "{safe_table}"'
                    df_cat = pd.read_sql(sa.text(cat_sql), con=sync_engine)
                    cat_rows = []
                    for col in cat_cols:
                        if col not in df_cat.columns:
                            continue
                        s = df_cat[col].dropna()
                        top_vals = ", ".join(str(v) for v in s.value_counts().head(5).index.tolist())
                        cat_rows.append({
                            "column": col,
                            "unique_count": int(s.nunique()),
                            "sample_values": top_vals,
                        })
                    out_cols = ["column", "unique_count", "sample_values"]
                    return {
                        "sql_query": cat_sql,
                        "sql_result": {
                            "query": cat_sql,
                            "source_question": question,
                            "columns": out_cols,
                            "rows": cat_rows,
                            "row_count": len(cat_rows),
                            "displayed_row_count": len(cat_rows),
                            "response_type": "GROUPED",
                            "metric_name": "Categorical Unique Values",
                        },
                        "validated_result": {
                            "question_id": query_id,
                            "dataset_id": dataset_id,
                            "operation": "SUMMARY",
                            "columns_used": out_cols,
                            "result": cat_rows,
                            "row_count": len(cat_rows),
                            "validated": True,
                            "query": cat_sql,
                            "response_type": "GROUPED",
                        },
                        "agents_used": state.get("agents_used", []) + ["sql_agent"],
                    }
            except Exception as e:
                logger.warning("Categorical unique inspection failed: %s", e)

        asks_summary_stats = bool(re.search(
            r"\b(?:basic|summary|descriptive)\s+(?:stat(?:istic)?s?|metrics)\b|\bdescribe\s+(?:the\s+)?(?:dataset|data|numerical|numeric|columns)\b|\bsummary\s+of\s+(?:this\s+|the\s+)?dataset\b",
            q_clean,
        ))
        if asks_summary_stats:
            numeric_cols = [
                str(c.get("name"))
                for c in schema_cols
                if isinstance(c, dict)
                and c.get("name")
                and any(t in str(c.get("dtype", "")).lower() for t in ("int", "float", "double", "decimal", "numeric", "number"))
            ]
            try:
                if numeric_cols:
                    quoted_num = ", ".join(f'"{c}"' for c in numeric_cols)
                    stats_sql = f'SELECT {quoted_num} FROM "{safe_table}"'
                    df_num = pd.read_sql(sa.text(stats_sql), con=sync_engine)
                    stat_rows = []
                    for col in numeric_cols:
                        if col not in df_num.columns:
                            continue
                        s = pd.to_numeric(df_num[col], errors="coerce").dropna()
                        if s.empty:
                            continue
                        stat_rows.append({
                            "column": col,
                            "count": int(s.count()),
                            "mean": round(float(s.mean()), 2),
                            "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
                            "min": round(float(s.min()), 2),
                            "p25": round(float(s.quantile(0.25)), 2),
                            "median": round(float(s.median()), 2),
                            "p75": round(float(s.quantile(0.75)), 2),
                            "max": round(float(s.max()), 2),
                        })
                    stat_cols = ["column", "count", "mean", "std", "min", "p25", "median", "p75", "max"]
                else:
                    all_cols = [str(c.get("name")) for c in schema_cols if isinstance(c, dict) and c.get("name")]
                    stats_sql = f'SELECT * FROM "{safe_table}"'
                    df_all = pd.read_sql(sa.text(stats_sql), con=sync_engine)
                    stat_rows = []
                    for col in all_cols:
                        if col not in df_all.columns:
                            continue
                        s = df_all[col].dropna()
                        top_val = str(s.mode().iloc[0]) if not s.empty else None
                        stat_rows.append({
                            "column": col,
                            "non_null_count": int(s.count()),
                            "unique_count": int(s.nunique()),
                            "top_value": top_val,
                        })
                    stat_cols = ["column", "non_null_count", "unique_count", "top_value"]

                return {
                    "sql_query": stats_sql,
                    "sql_result": {
                        "query": stats_sql,
                        "source_question": question,
                        "columns": stat_cols,
                        "rows": stat_rows,
                        "row_count": len(stat_rows),
                        "displayed_row_count": len(stat_rows),
                        "response_type": "GROUPED",
                        "metric_name": "Summary Statistics",
                    },
                    "validated_result": {
                        "question_id": query_id,
                        "dataset_id": dataset_id,
                        "operation": "SUMMARY",
                        "columns_used": numeric_cols if numeric_cols else stat_cols,
                        "result": stat_rows,
                        "row_count": len(stat_rows),
                        "validated": True,
                        "query": stats_sql,
                        "response_type": "GROUPED",
                    },
                    "agents_used": state.get("agents_used", []) + ["sql_agent"],
                }
            except Exception as e:
                logger.warning("Summary statistics computation failed, falling back to plan SQL: %s", e)

        # Step 1: Decompose user message into authoritative QueryPlan (Section 3, 4, 5)
        plan = query_decomposer.decompose(
            question=question,
            schema=schema,
            dataset_id=dataset_id,
            query_id=query_id,
            profile=state.get("dataset_profile"),
        )

        # Check for schema mismatch or unrelated question (Section 12 & 54)
        if not plan.is_related_to_dataset or plan.final_operation == "UNRELATED":
            unrelated_msg = plan.unrelated_reason or (
                "The active dataset does not contain the required fields. Please select the appropriate dataset."
            )
            return {
                "sql_query": "-- Query not related to dataset",
                "sql_result": {
                    "query": None,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "displayed_row_count": 0,
                    "message": unrelated_msg,
                    "response_type": "UNRELATED",
                },
                "validated_result": None,
                "agents_used": state.get("agents_used", []) + ["sql_agent"],
            }

        # Step 2: Task Coverage Validation (Section 8)
        is_covered, missing = TaskCoverageValidator.validate_coverage(question, plan, schema)
        if not is_covered:
            plan = TaskCoverageValidator.repair_coverage(question, plan, schema, dataset_id, query_id)

        # Step 3: Build Task Dependency Graph (Section 9)
        dep_graph = DependencyGraph(plan)
        waves = dep_graph.get_execution_waves()

        # Step 4: Initialize Isolated Task Result Store (Section 10 & 11)
        task_store = TaskResultStore(query_id=query_id, dataset_id=dataset_id)

        # Step 5: SQL Execution Unit Optimizer (Section 2, 5, 24, 25)
        execution_units = SQLExecutionOptimizer.optimize_plan(plan, safe_table, schema)
        task_to_unit: dict[str, SQLExecutionUnit] = {}
        for u in execution_units:
            for tid in u.task_ids:
                task_to_unit[tid] = u

        unit_executed_dfs: dict[str, pd.DataFrame] = {}
        unit_executed_sqls: dict[str, str] = {}

        # Step 6: Execute tasks wave by wave respecting dependencies
        for wave in waves:
            for task_id in wave:
                task = plan.get_task(task_id)
                if not task:
                    continue

                # Check if task is blocked due to failed upstream dependencies
                failed_or_blocked = {
                    tid for tid, tr in task_store.get_all_results().items()
                    if tr.is_failed_or_blocked()
                }
                if dep_graph.is_task_blocked(task_id, failed_or_blocked):
                    task_store.mark_blocked(task_id, "Upstream task dependency failed.")
                    continue

                # Case A: CALCULATION TASK (Section 32, 33, 34)
                if task.intent == "CALCULATION" or task.calculation:
                    calc_task_res = CalculationEngine.compute_from_task_store(task, task_store)
                    task_store.store_result(calc_task_res)
                    continue

                # Case B: DERIVED RANKING TASK (Section 19)
                if task.intent == "RANKING" and task.depends_on:
                    parent_id = task.depends_on[0]
                    parent_res = task_store.get_result(parent_id)
                    if not parent_res or not parent_res.rows:
                        task_store.mark_blocked(task_id, f"Parent task '{parent_id}' returned no rows.")
                        continue

                    df_p = pd.DataFrame(parent_res.rows)
                    target_dim = task.ranking.target_dimension if task.ranking else (task.dimensions[0] if task.dimensions else None)
                    if not target_dim and df_p.columns.size > 0:
                        target_dim = df_p.columns[0]

                    metric_col = task.ranking.metric if task.ranking else None
                    if not metric_col:
                        metric_candidates = [c for c in df_p.columns if c != target_dim]
                        metric_col = metric_candidates[0] if metric_candidates else target_dim

                    is_desc = (task.ranking.order.upper() == "DESC") if task.ranking else True
                    if metric_col in df_p.columns:
                        df_sorted = df_p.sort_values(by=metric_col, ascending=not is_desc)
                    else:
                        df_sorted = df_p

                    rank_idx = (task.ranking.limit - 1) if task.ranking and task.ranking.limit > 1 else 0
                    if rank_idx < len(df_sorted):
                        selected_row = df_sorted.iloc[rank_idx].to_dict()
                        entity_val = selected_row.get(target_dim)
                        val_num = selected_row.get(metric_col)
                    else:
                        selected_row = {}
                        entity_val = "N/A"
                        val_num = 0

                    ranking_task_res = TaskResult(
                        query_id=query_id,
                        dataset_id=dataset_id,
                        task_id=task.task_id,
                        status="SUCCESS",
                        columns=[str(target_dim), str(metric_col)],
                        rows=[selected_row] if selected_row else [],
                        row_count=1 if selected_row else 0,
                        scalar_value=entity_val,
                        formatted_value=str(entity_val),
                        metric_name=f"Top {task.ranking.limit if task.ranking else 1} {target_dim}",
                        metadata={"ranking": {"entity": entity_val, "value": val_num, "rank": rank_idx + 1}},
                    )
                    task_store.store_result(ranking_task_res)
                    continue

                # Case C: COMPARISON TASK (Section 18)
                if task.intent == "COMPARISON" and task.comparison:
                    left_tid = task.comparison.metric_a_task_id or (task.depends_on[0] if len(task.depends_on) > 0 else None)
                    right_tid = task.comparison.metric_b_task_id or (task.depends_on[1] if len(task.depends_on) > 1 else None)
                    res_left = task_store.get_result(left_tid) if left_tid else None
                    res_right = task_store.get_result(right_tid) if right_tid else None

                    if not res_left or not res_right or not res_left.is_success() or not res_right.is_success():
                        task_store.mark_blocked(task_id, "Comparison operands did not succeed.")
                        continue

                    val_l = res_left.scalar_value or 0.0
                    val_r = res_right.scalar_value or 0.0
                    diff = round(float(val_l) - float(val_r), 2)
                    comp_task_res = TaskResult(
                        query_id=query_id,
                        dataset_id=dataset_id,
                        task_id=task.task_id,
                        status="SUCCESS",
                        columns=["comparison_difference"],
                        rows=[{"comparison_difference": diff}],
                        row_count=1,
                        scalar_value=diff,
                        formatted_value=f"{diff:,.2f}",
                        metric_name="Group Comparison Difference",
                        metadata={
                            "comparison": {
                                "left_task": left_tid,
                                "left_value": val_l,
                                "right_task": right_tid,
                                "right_value": val_r,
                                "difference": diff,
                            }
                        },
                    )
                    task_store.store_result(comp_task_res)
                    continue

                # Case D: STANDARD SQL TASK (AGGREGATION, DATA_RETRIEVAL, DISTRIBUTION, RELATIONSHIP)
                # Check if task is mapped to a combined multi-metric execution unit
                assigned_unit = task_to_unit.get(task_id)
                if assigned_unit and len(assigned_unit.task_ids) > 1 and assigned_unit.sql_type == "SQL_QUERY":
                    u_id = assigned_unit.unit_id
                    if u_id not in unit_executed_dfs:
                        # Generate unit SQL
                        unit_sql = sql_generator.generate_sql_for_unit(assigned_unit, schema, safe_table)
                        df_u, final_unit_sql, err = sql_repair_loop.execute_with_repair(
                            unit_sql, task, schema, safe_table, question
                        )
                        if err or df_u is None:
                            task_store.store_result(TaskResult(
                                query_id=query_id,
                                dataset_id=dataset_id,
                                task_id=task_id,
                                status="FAILED",
                                sql=unit_sql,
                                error=err or "Execution unit failed.",
                            ))
                            continue
                        unit_executed_dfs[u_id] = df_u
                        unit_executed_sqls[u_id] = final_unit_sql
                    else:
                        df_u = unit_executed_dfs[u_id]
                        final_unit_sql = unit_executed_sqls[u_id]

                    # Extract task's columns and rows
                    meas_info = next((m for m in assigned_unit.measures if m["task_id"] == task_id), None)
                    meas_alias = meas_info.get("alias") if meas_info else None
                    group_cols = [c for c in assigned_unit.group_by if c in df_u.columns]

                    task_cols = list(group_cols)
                    if meas_alias and meas_alias in df_u.columns:
                        task_cols.append(meas_alias)
                    elif df_u.columns.size > len(group_cols):
                        other_cols = [c for c in df_u.columns if c not in group_cols]
                        if other_cols:
                            task_cols.append(other_cols[0])

                    df_task = df_u[task_cols] if task_cols else df_u
                    rows_task = to_json_safe(df_task)
                    scalar_v = None
                    formatted_v = None
                    if task.answer_type == "SCALAR" and len(rows_task) >= 1 and len(df_task.columns) >= 1:
                        c_first = df_task.columns[0]
                        raw_v = rows_task[0].get(c_first)
                        scalar_v = raw_v
                        formatted_v = f"{float(raw_v):,.2f}" if isinstance(raw_v, (int, float, Decimal)) else str(raw_v)

                    task_store.store_result(TaskResult(
                        query_id=query_id,
                        dataset_id=dataset_id,
                        task_id=task_id,
                        status="SUCCESS",
                        sql=final_unit_sql,
                        columns=list(df_task.columns),
                        rows=rows_task,
                        row_count=len(df_task),
                        scalar_value=scalar_v,
                        formatted_value=formatted_v,
                        metric_name=task.measure or (meas_alias.replace("_", " ").title() if meas_alias else None),
                    ))
                    continue

                # Single execution unit task
                contract = task.to_query_contract(query_id, dataset_id, question)
                initial_sql = self._build_query_from_contract(contract, schema, safe_table)
                df_task, executed_sql, error = sql_repair_loop.execute_with_repair(
                    initial_sql, task, schema, safe_table, question
                )

                if error or df_task is None:
                    task_store.store_result(TaskResult(
                        query_id=query_id,
                        dataset_id=dataset_id,
                        task_id=task_id,
                        status="FAILED",
                        sql=initial_sql,
                        error=error or "Task query failed.",
                    ))
                    continue

                rows_task = to_json_safe(df_task)
                scalar_v = None
                formatted_v = None
                metric_n = task.measure or (df_task.columns[0].replace("_", " ").title() if df_task.columns.size else None)

                if task.answer_type == "SCALAR" and len(rows_task) >= 1 and len(df_task.columns) >= 1:
                    c_first = df_task.columns[0]
                    raw_v = rows_task[0].get(c_first)
                    scalar_v = raw_v
                    if isinstance(raw_v, (int, float, Decimal)):
                        formatted_v = f"{float(raw_v):,.2f}"
                    else:
                        formatted_v = str(raw_v)

                task_store.store_result(TaskResult(
                    query_id=query_id,
                    dataset_id=dataset_id,
                    task_id=task_id,
                    status="SUCCESS",
                    sql=executed_sql,
                    columns=list(df_task.columns),
                    rows=rows_task,
                    row_count=len(df_task),
                    scalar_value=scalar_v,
                    formatted_value=formatted_v,
                    metric_name=metric_n,
                ))

        # Step 7: Final Result Reconciliation (Section 62)
        reconciled = FinalResultReconciler.reconcile(plan, task_store, question, safe_table)

        # Collect any execution errors
        failed_tasks = [t for t in task_store.get_all_results().values() if t.is_failed_or_blocked()]
        errors = [f"Task {t.task_id} failed: {t.error}" for t in failed_tasks if t.error]

        # Primary QueryContract for visualization and state compatibility
        primary_contract = plan.tasks[0].to_query_contract(query_id, dataset_id, question)
        contract_dict = primary_contract.model_dump()

        return {
            "sql_query": reconciled["sql_query"],
            "sql_result": reconciled["sql_result"],
            "validated_result": reconciled["validated_result"],
            "query_contract": contract_dict,
            "analysis_spec": contract_dict,
            "errors": state.get("errors", []) + errors,
            "agents_used": state.get("agents_used", []) + ["sql_agent"],
        }

    def _generate_sql_with_gemini(
        self,
        question: str,
        schema: dict[str, Any],
        safe_table: str,
    ) -> Optional[str]:
        """Use Gemini to generate a safe, read-only SQLite SELECT query grounded in the exact dataset schema."""
        try:
            cols_info = []
            for c in (schema.get("columns", []) if isinstance(schema, dict) else []):
                if isinstance(c, dict) and c.get("name"):
                    samples = ", ".join(str(s) for s in (c.get("sample_values") or [])[:4])
                    cols_info.append(f'- "{c["name"]}" ({c.get("dtype", "text")}) samples: [{samples}]')
            schema_text = "\n".join(cols_info)
            prompt = (
                f'You are an expert SQLite data engineer. Write ONE valid, read-only SQLite SELECT query '
                f'against table "{safe_table}" to accurately answer the user question.\n'
                f'RULES:\n'
                f'1. Output ONLY raw SQL (no markdown fences, no explanation).\n'
                f'2. Quote EVERY column name and the table name with double quotes.\n'
                f'3. Use ONLY columns listed below. Include all attributes explicitly requested by the user.\n'
                f'4. For string equality/city/name filters, use case-insensitive matching: LOWER("Col") = LOWER(\'val\') or LIKE.\n'
                f'5. For numeric sorting/top-N on columns that may be stored as text, use CAST("Col" AS REAL).\n'
                f'6. NEVER emit INSERT, UPDATE, DELETE, DROP, ALTER, or multiple statements.\n\n'
                f'COLUMNS:\n{schema_text}\n\n'
                f'USER QUESTION: {question}'
            )
            llm = get_llm(temperature=0.0)
            resp = llm.invoke(prompt)
            raw_sql = extract_llm_text(resp.content)
            if raw_sql.startswith("```"):
                raw_sql = raw_sql.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            raw_sql = raw_sql.rstrip(";").strip()
            ok, err = validate_sql(raw_sql)
            if ok:
                logger.info("Gemini Text-to-SQL generated valid query: %s", raw_sql)
                return raw_sql
            logger.warning("Gemini Text-to-SQL failed validation (%s): %s", err, raw_sql)
        except Exception as e:
            logger.warning("Gemini Text-to-SQL failed: %s", e)
        return None

    def _build_query_from_contract(
        self,
        contract: QueryContract,
        schema: dict[str, Any],
        safe_table: str,
    ) -> str:
        """
        Build exact deterministic SQL matching the Query Contract without guessing or unwanted grouping.
        """
        cols_map = {}
        for c in (schema.get("columns", []) if isinstance(schema, dict) else schema or []):
            name = c.get("name", "") if isinstance(c, dict) else str(c)
            if name:
                cols_map[name.lower()] = name

        def quote_col(col_name: str) -> str:
            # Check if column is in schema
            exact = cols_map.get(col_name.lower(), col_name)
            return f'"{exact}"'

        def quote_expr(expr: Optional[str]) -> str:
            if not expr:
                return "*"
            # If expression has arithmetic e.g. Quantity * UnitPrice, quote identifiers
            parts = re.split(r"(\s*[\*\+\-\/]\s*)", expr)
            res = []
            for part in parts:
                cleaned = part.strip()
                if cleaned in ("*", "+", "-", "/"):
                    res.append(f" {cleaned} ")
                elif cleaned:
                    clean_id = cleaned.replace('"', '').strip()
                    if clean_id.lower() in cols_map:
                        res.append(f'"{cols_map[clean_id.lower()]}"')
                    else:
                        res.append(f'"{clean_id}"')
            return "".join(res)

        # Filters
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
        for f in contract.filters:
            col_q = quote_col(f.column)
            val = f.value
            op = getattr(f, "operator", "=") or "="
            sql_op = op_map.get(str(op).lower(), "=")
            if isinstance(val, str):
                safe_val = val.replace("'", "''")
                if sql_op == "LIKE":
                    where_conditions.append(f"{col_q} LIKE '%{safe_val}%'")
                else:
                    where_conditions.append(f"{col_q} {sql_op} '{safe_val}'")
            elif val is not None:
                where_conditions.append(f"{col_q} {sql_op} {val}")

        # 0. CALCULATION SPECIFICATION
        if contract.calculation and contract.calculation.operands:
            calc = contract.calculation
            select_items = []
            not_nulls = []

            # Add group dimensions if grouped
            if contract.group_by:
                for g in contract.group_by:
                    g_q = quote_col(g)
                    select_items.append(g_q)
                    not_nulls.append(f"{g_q} IS NOT NULL")

            for i, op in enumerate(calc.operands):
                op_meas = op.measure_column or op.measure
                op_agg = (op.aggregation or "SUM").upper()
                op_alias = self._sanitize_alias(op.name or f"operand_{i+1}")

                if not op_meas or op_meas in ("total_records", "*") or op_agg == "COUNT":
                    op_val_expr = "1"
                    op_q = "*"
                else:
                    op_val_expr = quote_col(op_meas)
                    op_q = op_val_expr

                # Check if this operand has specific filters (e.g. Technology category)
                if op.filters:
                    conds = []
                    for f in op.filters:
                        fq = quote_col(f.column)
                        safe_v = str(f.value).replace("'", "''")
                        conds.append(f"{fq} = '{safe_v}'")
                    cond_str = " AND ".join(conds)
                    case_expr = f"CASE WHEN {cond_str} THEN {op_val_expr} ELSE 0 END"
                    select_items.append(f"ROUND(CAST(SUM({case_expr}) AS NUMERIC), 2) AS {op_alias}")
                else:
                    if op_agg == "COUNT_DISTINCT":
                        select_items.append(f"COUNT(DISTINCT {op_q}) AS {op_alias}")
                    elif op_agg == "COUNT":
                        select_items.append(f"COUNT(*) AS {op_alias}")
                    elif op_agg == "AVG":
                        select_items.append(f"ROUND(CAST(AVG({op_q}) AS NUMERIC), 2) AS {op_alias}")
                    else:
                        select_items.append(f"ROUND(CAST(SUM({op_q}) AS NUMERIC), 2) AS {op_alias}")
                    if op_meas and op_agg != "COUNT" and op_meas not in ("total_records", "*"):
                        not_nulls.append(f"{op_q} IS NOT NULL")

            all_where = where_conditions + not_nulls
            where_sql = f" WHERE {' AND '.join(all_where)}" if all_where else ""

            if contract.group_by:
                group_sql = ", ".join([quote_col(g) for g in contract.group_by])
                return f'SELECT {", ".join(select_items)} FROM "{safe_table}"{where_sql} GROUP BY {group_sql} ORDER BY {group_sql} ASC'
            else:
                return f'SELECT {", ".join(select_items)} FROM "{safe_table}"{where_sql}'

        # 1. SCALAR AGGREGATION: GROUPING MUST NEVER BE INVENTED
        if contract.answer_type == "SCALAR":
            agg = (contract.aggregation or "COUNT").upper()
            expr = quote_expr(contract.measure_expression or contract.measure_column)

            # Rule: SUM, AVG, MIN, MAX require an actual column; if no column or *, enforce COUNT(*)
            if (not contract.measure_column or expr == "*") and agg in ("SUM", "AVG", "MIN", "MAX"):
                logger.warning("Invalid scalar aggregation %s on '*' or missing column. Forcing COUNT(*).", agg)
                agg = "COUNT"

            # Not-null check on measure columns
            not_null_cols = []
            if contract.measure_column and agg != "COUNT":
                for part in re.findall(r'[a-zA-Z_]\w*', contract.measure_column):
                    if part.lower() in cols_map:
                        not_null_cols.append(f'"{cols_map[part.lower()]}" IS NOT NULL')

            all_where = where_conditions + not_null_cols
            where_sql = f" WHERE {' AND '.join(all_where)}" if all_where else ""

            alias_name = self._sanitize_alias(contract.measure or "metric")
            if agg == "COUNT_DISTINCT":
                col_name = contract.measure_column or contract.measure or "id"
                col_q = quote_col(col_name)
                return f'SELECT COUNT(DISTINCT {col_q}) AS unique_{alias_name} FROM "{safe_table}"{where_sql}'
            elif agg == "COUNT":
                return f'SELECT COUNT(*) AS total_records FROM "{safe_table}"{where_sql}'
            elif agg == "AVG":
                return f'SELECT ROUND(CAST(AVG({expr}) AS NUMERIC), 2) AS average_{alias_name} FROM "{safe_table}"{where_sql}'
            elif agg == "MIN":
                return f'SELECT ROUND(CAST(MIN({expr}) AS NUMERIC), 2) AS minimum_{alias_name} FROM "{safe_table}"{where_sql}'
            elif agg == "MAX":
                return f'SELECT ROUND(CAST(MAX({expr}) AS NUMERIC), 2) AS maximum_{alias_name} FROM "{safe_table}"{where_sql}'
            else:  # SUM
                return f'SELECT ROUND(CAST(SUM({expr}) AS NUMERIC), 2) AS total_{alias_name} FROM "{safe_table}"{where_sql}'

        # 2. GROUPED AGGREGATION: Grouping strictly by requested group_by columns
        if contract.answer_type == "GROUPED" or contract.group_by:
            group_cols = [quote_col(g) for g in contract.group_by]
            group_sql = ", ".join(group_cols)

            agg = (contract.aggregation or "COUNT").upper()
            expr = quote_expr(contract.measure_expression or contract.measure_column)

            # Rule: SUM, AVG, MIN, MAX require an actual column; if no column or *, enforce COUNT(*)
            if (not contract.measure_column or expr == "*") and agg in ("SUM", "AVG", "MIN", "MAX"):
                logger.warning("Invalid grouped aggregation %s on '*' or missing column. Forcing COUNT(*).", agg)
                agg = "COUNT"

            not_null_conds = [f"{g} IS NOT NULL" for g in group_cols]
            if contract.measure_column and agg != "COUNT":
                for part in re.findall(r'[a-zA-Z_]\w*', contract.measure_column):
                    if part.lower() in cols_map:
                        not_null_conds.append(f'"{cols_map[part.lower()]}" IS NOT NULL')

            all_where = where_conditions + not_null_conds
            where_sql = f" WHERE {' AND '.join(all_where)}" if all_where else ""

            alias_name = self._sanitize_alias(contract.measure or "metric")
            if agg == "COUNT_DISTINCT":
                col_name = contract.measure_column or contract.measure or "id"
                col_q = quote_col(col_name)
                agg_select = f"COUNT(DISTINCT {col_q}) AS unique_{alias_name}"
                order_col = f"unique_{alias_name}"
            elif agg == "COUNT":
                agg_select = "COUNT(*) AS total_records"
                order_col = "total_records"
            elif agg == "AVG":
                agg_select = f"ROUND(CAST(AVG({expr}) AS NUMERIC), 2) AS average_{alias_name}"
                order_col = f"average_{alias_name}"
            elif agg == "MIN":
                agg_select = f"ROUND(CAST(MIN({expr}) AS NUMERIC), 2) AS minimum_{alias_name}"
                order_col = f"minimum_{alias_name}"
            elif agg == "MAX":
                agg_select = f"ROUND(CAST(MAX({expr}) AS NUMERIC), 2) AS maximum_{alias_name}"
                order_col = f"maximum_{alias_name}"
            else:  # SUM
                agg_select = f"ROUND(CAST(SUM({expr}) AS NUMERIC), 2) AS total_{alias_name}"
                order_col = f"total_{alias_name}"

            if contract.secondary_measure_column:
                sec_expr = quote_expr(contract.secondary_measure_column)
                sec_alias = self._sanitize_alias(contract.secondary_measure or "secondary_metric")
                if any(k in contract.secondary_measure_column.lower() for k in ("id", "code", "no", "number", "name")):
                    agg_select += f', COUNT(DISTINCT {sec_expr}) AS total_{sec_alias}'
                else:
                    agg_select += f', ROUND(CAST(SUM({sec_expr}) AS NUMERIC), 2) AS total_{sec_alias}'

            # Ordering and grouping:
            # 1. Genuine temporal time-series queries
            temporal_col = next((
                g for g in contract.group_by
                if is_temporal_column(g)
            ), None)

            is_line_or_trend = (
                contract.intent in ("TIME_SERIES", "TREND")
                or contract.suggested_chart_type in ("line", "multi_line")
            )

            is_pg = (sync_engine.dialect.name == "postgresql")

            # Build HAVING clause if specified
            having_conditions = []
            if hasattr(contract, "having") and contract.having:
                for h in contract.having:
                    op = getattr(h, "operator", ">") or ">"
                    val = h.value
                    if getattr(h, "expression", None):
                        having_conditions.append(f"{h.expression} {op} {val}")
                    elif getattr(h, "column", None):
                        col_q = quote_col(h.column)
                        h_agg = (getattr(h, "aggregation", None) or "COUNT").upper()
                        if h_agg == "COUNT":
                            having_conditions.append(f"COUNT(*) {op} {val}")
                        elif h_agg == "COUNT_DISTINCT":
                            having_conditions.append(f"COUNT(DISTINCT {col_q}) {op} {val}")
                        elif h_agg in ("AVG", "SUM", "MIN", "MAX"):
                            having_conditions.append(f"{h_agg}({col_q}) {op} {val}")
                    elif getattr(h, "aggregation", None):
                        having_conditions.append(f"COUNT(*) {op} {val}")

            having_sql = f" HAVING {' AND '.join(having_conditions)}" if having_conditions else ""

            if temporal_col:
                grain = (contract.time_granularity or "month").lower()
                if is_pg:
                    if grain == "year":
                        time_sql_expr = f"TO_CHAR(CAST({quote_col(temporal_col)} AS TIMESTAMP), 'YYYY')"
                    elif grain == "quarter":
                        time_sql_expr = f"TO_CHAR(CAST({quote_col(temporal_col)} AS TIMESTAMP), 'YYYY-\"Q\"Q')"
                    elif grain == "week":
                        time_sql_expr = f"TO_CHAR(CAST({quote_col(temporal_col)} AS TIMESTAMP), 'IYYY-\"W\"IW')"
                    elif grain == "day":
                        time_sql_expr = f"TO_CHAR(CAST({quote_col(temporal_col)} AS TIMESTAMP), 'YYYY-MM-DD')"
                    else:  # month default
                        time_sql_expr = f"TO_CHAR(CAST({quote_col(temporal_col)} AS TIMESTAMP), 'YYYY-MM')"
                else:
                    if grain == "year":
                        time_sql_expr = f"COALESCE(strftime('%Y', {quote_col(temporal_col)}), SUBSTR({quote_col(temporal_col)}, 1, 4))"
                    elif grain == "quarter":
                        time_sql_expr = f"printf('%s-Q%d', SUBSTR({quote_col(temporal_col)}, 1, 4), (CAST(SUBSTR({quote_col(temporal_col)}, 6, 2) AS INTEGER) + 2) / 3)"
                    elif grain == "week":
                        time_sql_expr = f"strftime('%Y-W%W', {quote_col(temporal_col)})"
                    elif grain == "day":
                        time_sql_expr = f"COALESCE(strftime('%Y-%m-%d', {quote_col(temporal_col)}), SUBSTR({quote_col(temporal_col)}, 1, 10))"
                    else:  # month default
                        time_sql_expr = f"COALESCE(strftime('%Y-%m', {quote_col(temporal_col)}), SUBSTR({quote_col(temporal_col)}, 1, 7))"

                other_group_cols = [quote_col(g) for g in contract.group_by if g != temporal_col]
                if other_group_cols:
                    group_select_sql = f'{time_sql_expr} AS {quote_col(temporal_col)}, {", ".join(other_group_cols)}'
                    group_clause_sql = f'{time_sql_expr}, {", ".join(other_group_cols)}'
                else:
                    group_select_sql = f'{time_sql_expr} AS {quote_col(temporal_col)}'
                    group_clause_sql = time_sql_expr

                order_col = time_sql_expr
                direction = "ASC"
                if contract.sort:
                    direction = contract.sort.direction.upper()
                limit_sql = f" LIMIT {contract.limit}" if contract.limit else " LIMIT 500"

                return (
                    f'SELECT {group_select_sql}, {agg_select} FROM "{safe_table}"'
                    f'{where_sql} GROUP BY {group_clause_sql}{having_sql} ORDER BY {order_col} {direction}{limit_sql}'
                )
            elif is_line_or_trend:
                # Non-temporal numeric or ordinal line chart (e.g. Age, or Age + Gender)
                x_col = contract.group_by[0]
                other_group_cols = [quote_col(g) for g in contract.group_by[1:]]
                order_expr = quote_col(x_col)
                direction = "ASC"
                if contract.sort:
                    direction = contract.sort.direction.upper()
                order_clause = f"{order_expr} {direction}" + (f", {', '.join(other_group_cols)}" if other_group_cols else "")
                limit_sql = f" LIMIT {contract.limit}" if contract.limit else " LIMIT 500"

                return (
                    f'SELECT {group_sql}, {agg_select} FROM "{safe_table}"'
                    f'{where_sql} GROUP BY {group_sql}{having_sql} ORDER BY {order_clause}{limit_sql}'
                )
            else:
                direction = "DESC"
                if contract.sort:
                    direction = contract.sort.direction.upper()
                limit_val = contract.limit
                if not limit_val and re.search(r"\b(?:which|what)\s+[a-zA-Z_]+\s+has\s+(?:the\s+)?(?:highest|most|lowest|least|maximum|minimum)\b", contract.original_query.lower()):
                    limit_val = 1
                limit_sql = f" LIMIT {limit_val}" if limit_val else " LIMIT 15"

                if any("COUNT" in hc for hc in having_conditions) and "total_orders" not in agg_select and "total_records" not in agg_select:
                    agg_select += ", COUNT(*) AS total_orders"

                return (
                    f'SELECT {group_sql}, {agg_select} FROM "{safe_table}"'
                    f'{where_sql} GROUP BY {group_sql}{having_sql} ORDER BY {order_col} {direction}{limit_sql}'
                )

        # 3. DISTRIBUTION / HISTOGRAM (Raw observations)
        if contract.answer_type == "DISTRIBUTION":
            target_col = contract.measure_column or contract.x_axis
            if not target_col:
                num_cols = [c for c in cols_map.values() if SchemaResolver.is_numeric_column(c, schema)]
                target_col = num_cols[0] if num_cols else list(cols_map.values())[0]
            target_q = quote_col(target_col)
            where_sql = f" WHERE {target_q} IS NOT NULL"
            return f'SELECT {target_q} FROM "{safe_table}"{where_sql} LIMIT 5000'

        # 4. RELATIONSHIP / SCATTER (Raw observations)
        if contract.answer_type == "RELATIONSHIP":
            x_col = contract.x_axis
            y_col = contract.y_axis
            if not x_col or not y_col:
                num_cols = [c for c in cols_map.values() if SchemaResolver.is_numeric_column(c, schema)]
                if not x_col:
                    x_col = num_cols[0] if num_cols else list(cols_map.values())[0]
                if not y_col:
                    y_col = num_cols[1] if len(num_cols) > 1 else x_col
            x_q, y_q = quote_col(x_col), quote_col(y_col)
            where_conds = [f"{x_q} IS NOT NULL", f"{y_q} IS NOT NULL"]
            select_cols = [x_q, y_q]
            if contract.color_by and contract.color_by.lower() in cols_map:
                color_q = quote_col(cols_map[contract.color_by.lower()])
                select_cols.append(color_q)
                where_conds.append(f"{color_q} IS NOT NULL")
            where_sql = f" WHERE {' AND '.join(where_conds)}"
            return f'SELECT {", ".join(select_cols)} FROM "{safe_table}"{where_sql} LIMIT 5000'

        # 5. DATA_RETRIEVAL / RECORDS (Raw preview)
        limit_sql = f" LIMIT {contract.limit or 50}"
        return f'SELECT * FROM "{safe_table}"{limit_sql}'

    def _validate_and_repair_result(
        self,
        df: pd.DataFrame,
        contract: QueryContract,
        schema: dict[str, Any],
        safe_table: str,
        current_sql: str,
    ) -> tuple[pd.DataFrame, str]:
        """
        Validate executed DataFrame against AnalysisSpec (QueryContract).
        If result contains incorrect shape, scalar collapse when grouped, or unwanted grouping,
        repair and re-execute deterministically.
        """
        is_valid, reason = SQLResultValidator.validate(df, contract, schema)
        if not is_valid:
            logger.warning(
                "[SQL RESULT VALIDATOR] %s. Regenerating SQL query from AnalysisSpec.",
                reason,
            )
            if "EXPECTED GROUPED RESULT" in (reason or ""):
                # Ensure group_by columns and answer_type are intact
                contract.answer_type = "GROUPED"
                repaired_sql = self._build_query_from_contract(contract, schema, safe_table)
                logger.info("[SQL RESULT VALIDATOR] Re-executing grouped query:\n%s", repaired_sql)
                escaped_sql = repaired_sql.replace("%", "%%") if ("%" in repaired_sql and not re.search(r"%\([a-zA-Z0-9_]+\)s", repaired_sql)) else repaired_sql
                repaired_df = pd.read_sql(sa.text(escaped_sql), con=sync_engine)
                return repaired_df, repaired_sql

            elif "EXPECTED SCALAR RESULT" in (reason or ""):
                contract.group_by = []
                contract.answer_type = "SCALAR"
                repaired_sql = self._build_query_from_contract(contract, schema, safe_table)
                logger.info("[SQL RESULT VALIDATOR] Re-executing scalar query:\n%s", repaired_sql)
                escaped_sql = repaired_sql.replace("%", "%%") if ("%" in repaired_sql and not re.search(r"%\([a-zA-Z0-9_]+\)s", repaired_sql)) else repaired_sql
                repaired_df = pd.read_sql(sa.text(escaped_sql), con=sync_engine)
                return repaired_df, repaired_sql

            elif "EXPECTED DISTRIBUTION" in (reason or ""):
                contract.answer_type = "DISTRIBUTION"
                contract.group_by = []
                repaired_sql = self._build_query_from_contract(contract, schema, safe_table)
                logger.info("[SQL RESULT VALIDATOR] Re-executing distribution query:\n%s", repaired_sql)
                escaped_sql = repaired_sql.replace("%", "%%") if ("%" in repaired_sql and not re.search(r"%\([a-zA-Z0-9_]+\)s", repaired_sql)) else repaired_sql
                repaired_df = pd.read_sql(sa.text(escaped_sql), con=sync_engine)
                return repaired_df, repaired_sql

        return df, current_sql


    def _build_fallback_query(
        self,
        question: str,
        schema: dict[str, Any],
        safe_table: str,
    ) -> str:
        """Fallback query builder when standard generation encounters issues."""
        q_lower = question.lower()
        cols = schema.get("columns", [])
        names = [str(c.get("name", "")) for c in cols]

        # Check for count
        if re.search(r"\b(?:count|number of rows|how many rows|records)\b", q_lower):
            return f'SELECT COUNT(*) AS total_records FROM "{safe_table}"'

        # Check for revenue
        if "revenue" in q_lower:
            qty_col = next((n for n in names if any(t in n.lower() for t in ("quantity", "qty", "units"))), None)
            price_col = next((n for n in names if any(t in n.lower() for t in ("unitprice", "price", "unit_price"))), None)
            if qty_col and price_col:
                if "by country" in q_lower:
                    country_col = next((n for n in names if "country" in n.lower()), "Country")
                    return (
                        f'SELECT "{country_col}", ROUND(CAST(SUM("{qty_col}" * "{price_col}") AS NUMERIC), 2) AS total_revenue '
                        f'FROM "{safe_table}" WHERE "{country_col}" IS NOT NULL '
                        f'GROUP BY "{country_col}" ORDER BY total_revenue DESC LIMIT 10'
                    )
                return f'SELECT ROUND(CAST(SUM("{qty_col}" * "{price_col}") AS NUMERIC), 2) AS total_revenue FROM "{safe_table}"'

        return f'SELECT * FROM "{safe_table}" LIMIT 50'

    @staticmethod
    def _sanitize_alias(alias: str) -> str:
        """Create valid clean SQL identifier alias."""
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", alias.lower().strip())
        return re.sub(r"_+", "_", clean).strip("_")

    @staticmethod
    def _build_heuristic_query(question: str, schema: dict, table_name: str, structured_intent: dict | None = None) -> str:
        """Create a useful, safe query when an LLM provider is unavailable."""
        q = question.lower()
        columns = schema.get("columns", [])
        names = [str(column.get("name", "")) for column in columns]

        structured_intent = structured_intent or SQLAgent._parse_intent(question, schema)

        def quoted(name: str) -> str:
            return '"' + name.replace('"', '""') + '"'

        def matches_question(name: str) -> bool:
            normalized = name.lower().replace("_", " ")
            plural = name.lower()[:-1] + "ies" if name.lower().endswith("y") else name.lower() + "s"
            return name.lower() in q or normalized in q or plural in q

        def asks_for_count() -> bool:
            return bool(re.search(r"\b(?:how many|number of|count)\b", q))

        target = structured_intent.get("target_column")
        operation = structured_intent.get("operation")
        filters = SQLAgent._infer_filters(question, names)
        where_parts = []
        for column, value in filters.items():
            where_parts.append(f"{quoted(column)} = '{value.replace(chr(39), chr(39) * 2)}'")
        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        non_null = f"{quoted(target)} IS NOT NULL" if target else ""
        group_where = f" WHERE {non_null}" if non_null else ""
        if where_parts and non_null:
            group_where = f" WHERE {' AND '.join(where_parts + [non_null])}"

        if operation == "PERCENTAGE" and target:
            return (
                f"SELECT {quoted(target)}, COUNT(*) AS investor_count, "
                f"ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS percentage "
                f"FROM {quoted(table_name)}{group_where} GROUP BY {quoted(target)} "
                f"ORDER BY investor_count DESC"
            )

        avenue = next((name for name in names if name.lower() == "avenue"), None)
        objective = next((name for name in names if name.lower() == "objective"), None)
        expect = next((name for name in names if name.lower() in {"expect", "expected_return", "expected return"}), None)
        range_match = re.search(r"(\d+)\s*[-–—]\s*(\d+)\s*%", question)
        asks_avenue = "avenue" in q
        asks_objective = "objective" in q
        if operation == "FREQUENCY" and asks_avenue and asks_objective and avenue and objective:
            clauses = [f"{quoted(avenue)} IS NOT NULL", f"{quoted(objective)} IS NOT NULL"]
            if expect and range_match:
                low, high = range_match.groups()
                expect_dtype = next((str(c.get("dtype", "")).lower() for c in columns if c.get("name") == expect), "")
                if expect_dtype in {"int", "int64", "float", "float64", "integer", "number"}:
                    clauses.append(f"{quoted(expect)} BETWEEN {low} AND {high}")
                else:
                    clauses.append(f"{quoted(expect)} = '{low}-{high}%'")
            return (
                f"SELECT {quoted(avenue)}, {quoted(objective)}, COUNT(*) AS investor_count "
                f"FROM {quoted(table_name)} WHERE {' AND '.join(clauses)} "
                f"GROUP BY {quoted(avenue)}, {quoted(objective)} ORDER BY investor_count DESC"
            )
        asks_visual = bool(re.search(r"\b(?:chart|plot|graph|visualize|pie|bar|bargraph|distribution|histogram)\b", q))
        numeric_metric_requested = any(word in q for word in (
            "total", "sum", "average", "mean", "highest", "lowest", "largest", "smallest",
            "commitment", "revenue", "funding", "amount", "value", "price", "sales", "cost"
        ))
        is_numeric_aggregation = (
            numeric_metric_requested
            or (structured_intent and structured_intent.get("aggregation") in {"SUM", "AVG"})
        )
        if asks_visual and target and not is_numeric_aggregation:
            limit = " LIMIT 1" if any(phrase in q for phrase in ("most popular", "most common", "least popular", "least common")) else ""
            return (
                f"SELECT {quoted(target)}, COUNT(*) AS investor_count FROM {quoted(table_name)}"
                f"{group_where} GROUP BY {quoted(target)} ORDER BY investor_count DESC{limit}"
            )
        if operation == "AGGREGATE" and asks_for_count() and target and not structured_intent.get("group_by_needed") and ("unique" in q or not filters):
            return f"SELECT COUNT(DISTINCT {quoted(target)}) AS {target}_count FROM {quoted(table_name)}{where_sql}"
        if operation == "FREQUENCY" and target:
            limit = " LIMIT 1" if any(phrase in q for phrase in ("most popular", "most common", "least popular", "least common")) else ""
            return (
                f"SELECT {quoted(target)}, COUNT(*) AS investor_count FROM {quoted(table_name)}"
                f"{group_where} GROUP BY {quoted(target)} ORDER BY investor_count DESC{limit}"
            )
        if operation == "RANK":
            measure = next((name for name in names if str(name).lower().replace("_", " ") in q), None)
            numeric_matches = [name for name in names if any(token in name.lower() for token in ("amount", "sales", "value", "commitment", "revenue", "price"))]
            measure = numeric_matches[0] if numeric_matches else measure
            if measure:
                order = "ASC" if any(word in q for word in ("bottom", "lowest", "least")) else "DESC"
                limit_match = re.search(r"\b(?:top|bottom)\s+(\d+)", q)
                limit = f" LIMIT {limit_match.group(1)}" if limit_match else " LIMIT 10"
                if "project" in q:
                    project_column = next((name for name in names if "project" in name.lower()), None)
                    if project_column:
                        return (f"SELECT {quoted(project_column)}, {quoted(measure)} FROM {quoted(table_name)} "
                                f"WHERE {quoted(project_column)} IS NOT NULL AND {quoted(measure)} IS NOT NULL "
                                f"ORDER BY {quoted(measure)} {order}{limit}")
                return f"SELECT * FROM {quoted(table_name)} WHERE {quoted(measure)} IS NOT NULL ORDER BY {quoted(measure)} {order}{limit}"
        if operation == "AGGREGATE" and structured_intent.get("aggregation") in {"SUM", "AVG"} and target:
            measure = next((name for name in names if any(token in name.lower() for token in ("amount", "sales", "value", "commitment", "revenue", "price"))), None)
            function = structured_intent["aggregation"]
            alias = ("total" if function == "SUM" else "average") + "_" + (measure or "value")
            if measure:
                limit_match = re.search(r"\b(?:top|bottom)\s+(\d+)", q)
                limit = f" LIMIT {limit_match.group(1)}" if limit_match else ""
                return (f"SELECT {quoted(target)}, {function}({quoted(measure)}) AS {quoted(alias)} FROM {quoted(table_name)} "
                        f"WHERE {quoted(target)} IS NOT NULL AND {quoted(measure)} IS NOT NULL GROUP BY {quoted(target)} ORDER BY {quoted(alias)} DESC{limit}")
        if operation == "AGGREGATE" and asks_for_count() and not target:
            return f"SELECT COUNT(*) AS total_rows FROM {quoted(table_name)}{where_sql}"
        if operation == "AGGREGATE" and asks_for_count() and target and not structured_intent.get("group_by_needed"):
            return f"SELECT COUNT(*) AS investor_count FROM {quoted(table_name)}{where_sql}"
        if operation == "AGGREGATE" and target and structured_intent.get("group_by_needed"):
            return (
                f"SELECT {quoted(target)}, COUNT(*) AS investor_count FROM {quoted(table_name)}"
                f"{group_where} GROUP BY {quoted(target)} ORDER BY investor_count DESC"
            )

        categories = [
            name for name in names
            if any(token in name.lower() for token in ("country", "sector", "status", "type", "category", "source", "region", "project", "year", "date"))
        ]
        numeric = [
            str(column.get("name", "")) for column in columns
            if str(column.get("dtype", "")).lower() in {"int", "int64", "integer", "float", "float64", "double", "number"}
            or any(token in str(column.get("name", "")).lower() for token in ("amount", "commitment", "revenue", "profit", "value", "cost", "price", "capital"))
        ]

        requested_categories = [
            name for name in categories
            if matches_question(name) or any(token in q for token in name.lower().split("_") if len(token) > 2)
        ]
        category = requested_categories[0] if requested_categories else (categories[0] if categories else None)
        requested_numeric = [
            name for name in numeric
            if matches_question(name) or any(token in q for token in name.lower().split("_") if len(token) > 2)
        ]
        measure = requested_numeric[0] if requested_numeric else (numeric[0] if numeric else None)

        if asks_for_count() and requested_categories:
            selected = requested_categories[0]
            return f"SELECT COUNT(DISTINCT {quoted(selected)}) AS {selected}_count FROM {quoted(table_name)}"

        numeric_metric_requested = any(word in q for word in (
            "total", "sum", "average", "mean", "highest", "lowest", "largest", "smallest",
            "commitment", "revenue", "funding", "amount", "value",
        ))

        if category and "project" in category.lower() and requested_categories and measure and any(word in q for word in ("top", "bottom")):
            order = "ASC" if "bottom" in q else "DESC"
            top_match = re.search(r"\b(?:top|bottom)\s+(\d+)", q)
            limit = f" LIMIT {top_match.group(1)}" if top_match else " LIMIT 10"
            return f"SELECT {quoted(category)}, {quoted(measure)} FROM {quoted(table_name)} WHERE {quoted(category)} IS NOT NULL AND {quoted(measure)} IS NOT NULL ORDER BY {quoted(measure)} {order}{limit}"

        if requested_categories and category and measure and any(word in q for word in ("by ", "each ", "per ", "highest", "lowest", "top", "bottom", "compare")) and numeric_metric_requested:
            if any(word in q for word in ("average", "mean")):
                function, alias_prefix = "AVG", "average"
            elif any(word in q for word in ("highest", "largest")):
                function, alias_prefix = "MAX", "maximum"
            elif any(word in q for word in ("lowest", "smallest")):
                function, alias_prefix = "MIN", "minimum"
            else:
                function, alias_prefix = "SUM", "total"
            alias = f"{alias_prefix}_{measure}"
            order = "ASC" if any(word in q for word in ("lowest", "smallest", "bottom")) else "DESC"
            top_match = re.search(r"\b(?:top|bottom)\s+(\d+)", q)
            limit = f" LIMIT {top_match.group(1)}" if top_match else (" LIMIT 10" if any(word in q for word in ("top", "bottom")) else "")
            return (
                f"SELECT {quoted(category)}, {function}({quoted(measure)}) AS {quoted(alias)} "
                f"FROM {quoted(table_name)} WHERE {quoted(category)} IS NOT NULL "
                f"AND {quoted(measure)} IS NOT NULL GROUP BY {quoted(category)} "
                f"ORDER BY {quoted(alias)} {order}{limit}"
            )

        if category and not numeric_metric_requested and any(word in q for word in ("chart", "plot", "graph", "visualize", "distribution")):
            return (
                f"SELECT {quoted(category)}, COUNT(*) AS project_count FROM {quoted(table_name)} "
                f"WHERE {quoted(category)} IS NOT NULL GROUP BY {quoted(category)} ORDER BY project_count DESC"
            )

        if measure and any(word in q for word in ("total", "sum", "average", "mean", "highest", "largest", "lowest", "smallest")):
            if any(word in q for word in ("average", "mean")):
                function, alias = "AVG", "average"
            elif any(word in q for word in ("highest", "largest")):
                function, alias = "MAX", "maximum"
            elif any(word in q for word in ("lowest", "smallest")):
                function, alias = "MIN", "minimum"
            else:
                function, alias = "SUM", "total"
            return f"SELECT {function}({quoted(measure)}) AS {quoted(alias + '_' + measure)} FROM {quoted(table_name)} WHERE {quoted(measure)} IS NOT NULL"

        if category and (asks_for_count() or "breakdown" in q):
            return (
                f"SELECT {quoted(category)}, COUNT(*) AS project_count FROM {quoted(table_name)} "
                f"WHERE {quoted(category)} IS NOT NULL GROUP BY {quoted(category)} ORDER BY project_count DESC"
            )

        return f'SELECT * FROM "{safe_table}" LIMIT 50'

    @staticmethod
    def _parse_intent(question: str, schema: dict) -> dict[str, Any]:
        """Local counterpart for direct SQL-agent calls outside the graph."""
        q = question.lower()
        names = [str(c.get("name", "")) for c in schema.get("columns", [])]
        def score(name: str) -> int:
            words = name.lower().replace("_", " ")
            singular = words[:-1] if words.endswith("s") else words
            plural = words[:-1] + "ies" if words.endswith("y") else words + "s"
            if words in q or singular in q or plural in q:
                return 100 + len(words)
            return sum(1 for part in words.split() if part not in {"id", "of"} and part in q)
        candidates = sorted(((score(name), name) for name in names), reverse=True)
        percentage = any(word in q for word in ("percentage", "percent", "proportion", "share"))
        frequency = any(word in q for word in ("most popular", "most common", "for each", "each ", "frequency"))
        count = bool(re.search(r"\b(?:how many|count|number of)\b", q))
        rank = bool(re.search(r"\b(?:top|bottom|highest|lowest)\b", q))
        requested_aggregate = "AVG" if any(word in q for word in ("average", "mean")) else "SUM" if any(word in q for word in ("total", "sum")) else None
        numeric_names = {
            str(c.get("name", "")) for c in schema.get("columns", [])
            if str(c.get("dtype", "")).lower() in {"int", "int64", "integer", "float", "float64", "double", "number"}
        }
        dimension_candidates = [(value, name) for value, name in candidates if name not in numeric_names]
        target = (dimension_candidates[0][1] if requested_aggregate and dimension_candidates and dimension_candidates[0][0]
                  else candidates[0][1] if candidates and candidates[0][0] else None)
        avenue_column = next((name for name in names if name.lower() == "avenue"), None)
        if "avenue" in q and avenue_column:
            target = avenue_column
        entity_rank = bool(re.search(r"\b(?:transaction|record|project)s?\b", q))
        grouped = bool(target and (frequency or percentage or requested_aggregate or (rank and not entity_rank) or "each" in q))
        return {
            "operation": "PERCENTAGE" if percentage else "FREQUENCY" if frequency else "RANK" if rank and not requested_aggregate else "AGGREGATE" if count or requested_aggregate else "RETRIEVE",
            "target_column": target,
            "group_by_needed": grouped,
            "aggregation": requested_aggregate or ("COUNT" if count else None),
        }

    @staticmethod
    def _infer_filters(question: str, column_names: list[str]) -> dict[str, str]:
        """Recognize explicitly named categorical values for safe count filters."""
        q = question.lower()
        aliases = {name.lower().replace("_", " "): name for name in column_names}
        filters: dict[str, str] = {}
        has_male = bool(re.search(r"\bmales?\b", q))
        has_female = bool(re.search(r"\bfemales?\b", q))
        if has_female and has_male:
            pass
        elif has_female and "gender" in aliases:
            filters[aliases["gender"]] = "Female"
        elif has_male and "gender" in aliases:
            filters[aliases["gender"]] = "Male"
        objective = aliases.get("objective")
        if objective:
            for value in ("Wealth Creation", "Capital Preservation", "Growth", "Income"):
                if value.lower() in q:
                    filters[objective] = value
                    break
        expect = next((name for name in column_names if name.lower() in {"expect", "expected_return"}), None)
        range_match = re.search(r"(\d+)\s*[-–—]\s*(\d+)\s*%", question)
        if expect and range_match:
            filters[expect] = f"{range_match.group(1)}-{range_match.group(2)}%"
        return filters

    @staticmethod
    def _requires_metric_guardrail(question: str) -> bool:
        """Return true when a wrong aggregation would change the answer's meaning."""
        return bool(re.search(
            r"\b(?:total|sum|average|mean|highest|lowest|largest|smallest|count|how many|number of|commitment|funding|revenue|amount)\b",
            question.lower(),
        ))

    @staticmethod
    def _unsupported_metric_message(question: str, schema: dict) -> str | None:
        """Prevent a made-up financial metric from being answered with another column."""
        q = question.lower()
        column_text = " ".join(str(column.get("name", "")).lower().replace("_", " ") for column in schema.get("columns", []))
        requested = {
            "profit": ("profit",),
            "market capitalization": ("market capitalization", "market cap"),
            "market cap": ("market capitalization", "market cap"),
        }
        for label, terms in requested.items():
            if label in q and not any(term in column_text for term in terms):
                return f"This dataset does not contain a '{label}' column, so it cannot calculate that value."
        return None

    @staticmethod
    def _result_answers_intent(columns: list[str], structured_intent: dict[str, Any]) -> bool:
        """Reject result shapes that cannot answer a structured aggregation."""
        operation = structured_intent.get("operation")
        target = structured_intent.get("target_column")
        cols_lower = [c.lower() for c in columns]
        target_lower = target.lower() if target else None

        if operation in {"FREQUENCY", "PERCENTAGE"}:
            if target_lower and target_lower in cols_lower and len(columns) == 1:
                return True
            return bool(
                target_lower and target_lower in cols_lower and (
                    any("count" in c or "percentage" in c or c in ("investor_count", "count") for c in cols_lower)
                    or len(columns) >= 2
                )
            )
        if operation == "AGGREGATE":
            if structured_intent.get("group_by_needed"):
                return bool(target_lower and target_lower in cols_lower and (len(columns) >= 2 or any("count" in c or "total" in c for c in cols_lower)))
            return (
                "investor_count" in cols_lower
                or "total_rows" in cols_lower
                or any("count" in c or "total" in c for c in cols_lower)
                or bool(target_lower and target_lower in cols_lower)
                or len(columns) == 1
            )
        return True


# Singleton instance
sql_agent = SQLAgent()
