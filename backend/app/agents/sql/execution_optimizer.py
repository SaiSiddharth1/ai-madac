"""
SQL Execution Unit Optimizer for AI-MADAC.
Optimizes execution by distinguishing logical analytical tasks from SQL execution units:
- Merges compatible tasks (same table, same grouping, compatible filters) into single efficient SQL queries.
- Dispatches pure calculations to the Calculation Engine without running redundant SQL.
- Dispatches in-memory rankings and filtering from existing query results.
- Preserves full logical task decomposition in the Task Result Store.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field
import logging

from app.schemas.query_plan import QueryPlan, TaskSpec

logger = logging.getLogger(__name__)


class SQLExecutionUnit(BaseModel):
    """
    Physical SQL Execution Unit representing one SQL query execution.
    Can fulfill one or multiple logical analytical tasks.
    """
    unit_id: str
    task_ids: list[str] = Field(default_factory=list)
    sql_type: str = "SQL_QUERY"  # "SQL_QUERY", "CALCULATION", "DERIVED_RANKING", "DERIVED_FILTER"
    table_name: Optional[str] = None
    group_by: list[str] = Field(default_factory=list)
    measures: list[dict[str, Any]] = Field(default_factory=list)  # list of {task_id, measure, agg, alias}
    filters: list[dict[str, Any]] = Field(default_factory=list)
    having: list[dict[str, Any]] = Field(default_factory=list)
    sort_field: Optional[str] = None
    sort_direction: str = "desc"
    limit: Optional[int] = None
    raw_sql: Optional[str] = None


class SQLExecutionOptimizer:
    """Optimizes QueryPlan tasks into SQL execution units."""

    @classmethod
    def optimize_plan(
        cls,
        plan: QueryPlan,
        table_name: str,
        schema: dict[str, Any],
    ) -> list[SQLExecutionUnit]:
        """
        Partition plan tasks into optimized execution units.
        """
        units: list[SQLExecutionUnit] = []
        sql_tasks: list[TaskSpec] = []
        calc_tasks: list[TaskSpec] = []
        ranking_tasks: list[TaskSpec] = []

        for task in plan.tasks:
            if task.intent == "CALCULATION" or task.calculation:
                calc_tasks.append(task)
            elif task.intent == "RANKING" and task.depends_on:
                ranking_tasks.append(task)
            elif task.intent in ("AGGREGATION", "DATA_RETRIEVAL", "DISTRIBUTION", "RELATIONSHIP", "COMPARISON"):
                sql_tasks.append(task)
            else:
                sql_tasks.append(task)

        # 1. Group compatible SQL tasks
        # Compatible if: same group_by, same filters, same answer_type (SCALAR or GROUPED)
        clusters: list[list[TaskSpec]] = []
        for t in sql_tasks:
            assigned = False
            for cluster in clusters:
                rep = cluster[0]
                same_grouping = sorted(t.group_by) == sorted(rep.group_by)
                same_answer_type = (t.answer_type == rep.answer_type) or (bool(t.group_by) == bool(rep.group_by))
                # Compare filters
                t_f = [(f.column, getattr(f, 'operator', '='), f.value) for f in t.filters]
                rep_f = [(f.column, getattr(f, 'operator', '='), f.value) for f in rep.filters]
                same_filters = (t_f == rep_f)

                # Cannot merge if one is relationship/scatter or distribution
                is_special = t.answer_type in ("DISTRIBUTION", "RELATIONSHIP") or rep.answer_type in ("DISTRIBUTION", "RELATIONSHIP")

                if same_grouping and same_answer_type and same_filters and not is_special:
                    cluster.append(t)
                    assigned = True
                    break
            if not assigned:
                clusters.append([t])

        # 2. Build SQL execution units from clusters
        for i, cluster in enumerate(clusters):
            u_id = f"EU_{i+1}"
            rep = cluster[0]
            unit = SQLExecutionUnit(
                unit_id=u_id,
                task_ids=[t.task_id for t in cluster],
                sql_type="SQL_QUERY",
                table_name=table_name,
                group_by=list(rep.group_by),
                filters=[f.model_dump() for f in rep.filters],
                having=[h.model_dump() for h in rep.having],
                limit=rep.limit,
                sort_field=rep.sort.field if rep.sort else None,
                sort_direction=rep.sort.direction if rep.sort else "desc",
            )
            for t in cluster:
                meas_name = t.measure_column or t.measure or "metric"
                agg = t.aggregation or "SUM"
                alias = f"{agg.lower()}_{meas_name.lower()}".replace(" ", "_").replace("*", "records")
                unit.measures.append({
                    "task_id": t.task_id,
                    "measure": meas_name,
                    "measure_expression": t.measure_expression,
                    "aggregation": agg,
                    "alias": alias,
                    "dimensions": list(t.dimensions),
                    "series_dimension": t.series_dimension,
                })
            units.append(unit)

        # 3. Add derived ranking units
        for rt in ranking_tasks:
            units.append(SQLExecutionUnit(
                unit_id=f"EU_RANK_{rt.task_id}",
                task_ids=[rt.task_id],
                sql_type="DERIVED_RANKING",
            ))

        # 4. Add calculation units
        for ct in calc_tasks:
            units.append(SQLExecutionUnit(
                unit_id=f"EU_CALC_{ct.task_id}",
                task_ids=[ct.task_id],
                sql_type="CALCULATION",
            ))

        logger.info(
            "[SQL EXECUTION OPTIMIZER] Optimized %d logical tasks into %d execution units.",
            len(plan.tasks),
            len(units),
        )
        return units
