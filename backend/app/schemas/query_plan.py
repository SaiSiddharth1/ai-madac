"""
Query Plan Schema.
Defines the authoritative structured multi-task Query Plan and Task Contract
for agentic decomposition, dependency graphs, execution optimization, and result reconciliation.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field

from app.schemas.query_contract import CalculationSpec, FilterSpec, HavingSpec, OperandSpec, QueryContract, SortSpec


class RankingSpec(BaseModel):
    """Specification for finding highest/lowest/top-N entities."""
    order: str = "DESC"  # "DESC" (highest/top), "ASC" (lowest/bottom)
    limit: int = 1
    target_dimension: Optional[str] = None
    metric: Optional[str] = None


class ComparisonSpec(BaseModel):
    """Specification for comparing groups or metrics."""
    dimension: Optional[str] = None
    baseline_value: Optional[Any] = None
    target_value: Optional[Any] = None
    measure: Optional[str] = None
    metric_a_task_id: Optional[str] = None
    metric_b_task_id: Optional[str] = None


class TaskSpec(BaseModel):
    """
    Individual logical analytical task within a decomposed query plan.
    Every task owns its own measure, aggregation, dimensions, filters, ranking, and calculation.
    """
    task_id: str  # e.g. "T1", "T2", "T3"
    description: str = ""
    intent: str = "AGGREGATION"  # AGGREGATION, CALCULATION, COMPARISON, RANKING, DATA_RETRIEVAL, DISTRIBUTION, RELATIONSHIP, UNRELATED
    answer_type: str = "SCALAR"  # SCALAR, GROUPED, DISTRIBUTION, RELATIONSHIP, RECORDS, UNRELATED

    # Measure definition
    measure: Optional[str] = None
    measure_column: Optional[str] = None
    measure_expression: Optional[str] = None
    aggregation: Optional[str] = None  # SUM, AVG, MIN, MAX, COUNT, COUNT_DISTINCT

    # Dimensions & Grouping
    dimensions: list[str] = Field(default_factory=list)
    group_by: list[str] = Field(default_factory=list)
    series_dimension: Optional[str] = None

    # Filters & Having
    filters: list[FilterSpec] = Field(default_factory=list)
    having: list[HavingSpec] = Field(default_factory=list)

    # Ordering & Limits
    sort: Optional[SortSpec] = None
    limit: Optional[int] = None

    # Analytical extensions
    ranking: Optional[RankingSpec] = None
    comparison: Optional[ComparisonSpec] = None
    calculation: Optional[dict[str, Any]] = None  # operator, left_operand, right_operand, operands

    # Visualization
    requested_visualization: bool = False
    suggested_chart_type: Optional[str] = None
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None
    color_by: Optional[str] = None

    # Task Graph Dependencies
    depends_on: list[str] = Field(default_factory=list)  # list of task_ids

    # Execution State
    status: str = "PENDING"  # PENDING, RUNNING, SUCCESS, FAILED, BLOCKED
    error: Optional[str] = None

    def to_query_contract(
        self,
        query_id: str,
        dataset_id: str,
        original_query: str,
        is_related_to_dataset: bool = True,
        unrelated_reason: Optional[str] = None,
    ) -> QueryContract:
        """
        Convert this task into an authoritative single QueryContract
        for backward compatibility and downstream component execution.
        """
        calc_spec = None
        if self.calculation:
            calc_operands = []
            raw_ops = self.calculation.get("operands") or []
            if raw_ops:
                for i, op in enumerate(raw_ops):
                    if isinstance(op, str):
                        calc_operands.append(OperandSpec(name=op))
                    elif isinstance(op, dict):
                        calc_operands.append(OperandSpec(**op))
            else:
                left = self.calculation.get("left_operand")
                right = self.calculation.get("right_operand")
                if left:
                    calc_operands.append(OperandSpec(name=str(left)))
                if right:
                    calc_operands.append(OperandSpec(name=str(right)))

            calc_spec = CalculationSpec(
                operator=self.calculation.get("operator", "SUBTRACT"),
                operands=calc_operands,
                label=self.calculation.get("label"),
                target_column_name=self.calculation.get("target_column_name"),
            )

        return QueryContract(
            query_id=query_id,
            dataset_id=dataset_id,
            original_query=original_query,
            is_related_to_dataset=is_related_to_dataset,
            unrelated_reason=unrelated_reason,
            intent=self.intent,
            answer_type=self.answer_type,
            measure=self.measure,
            measure_column=self.measure_column,
            measure_expression=self.measure_expression,
            aggregation=self.aggregation,
            dimensions=list(self.dimensions),
            group_by=list(self.group_by),
            series_dimension=self.series_dimension,
            filters=list(self.filters),
            having=list(self.having),
            sort=self.sort,
            limit=self.limit,
            calculation=calc_spec,
            requested_visualization=self.requested_visualization,
            should_visualize=bool(self.requested_visualization or self.suggested_chart_type),
            suggested_chart_type=self.suggested_chart_type,
            x_axis=self.x_axis,
            y_axis=self.y_axis,
            color_by=self.color_by,
        )


class TaskDependency(BaseModel):
    """Formal dependency representation: task_id depends on depends_on list."""
    task_id: str
    depends_on: list[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """
    Authoritative Multi-Task Query Plan produced by Query Decomposer and Task Coverage Validator.
    Acts as the structured analytical master plan for the SQL Agent.
    """
    query_id: str
    dataset_id: str
    original_question: str
    task_count: int = 1
    tasks: list[TaskSpec] = Field(default_factory=list)
    dependencies: list[TaskDependency] = Field(default_factory=list)
    final_operation: str = "AGGREGATION"  # AGGREGATION, CALCULATION, COMPARISON, RANKING, MULTI_METRIC, RECONCILIATION
    is_related_to_dataset: bool = True
    unrelated_reason: Optional[str] = None
    requested_visualization: Optional[dict[str, Any]] = None

    def get_task(self, task_id: str) -> Optional[TaskSpec]:
        """Retrieve task by task_id."""
        for t in self.tasks:
            if t.task_id == task_id:
                return t
        return None

    def get_dependencies_for_task(self, task_id: str) -> list[str]:
        """Get all task IDs that task_id depends on."""
        for dep in self.dependencies:
            if dep.task_id == task_id:
                return dep.depends_on
        task = self.get_task(task_id)
        return task.depends_on if task else []

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
