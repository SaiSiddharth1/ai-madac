"""
Task Result Store for AI-MADAC.
Guarantees isolated execution storage for multi-task analytical pipelines:
- Every result carries query_id, dataset_id, and task_id.
- Zero cross-task or cross-query contamination.
- Replaces any implicit reliance on last_result, previous_result, or current_result.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field

from app.utils.serialization import to_json_safe


class TaskResult(BaseModel):
    """
    Isolated execution result for an analytical task.
    """
    query_id: str
    dataset_id: str
    task_id: str
    sql: Optional[str] = None
    status: str = "PENDING"  # PENDING, SUCCESS, FAILED, BLOCKED
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    scalar_value: Any = None
    formatted_value: Optional[str] = None
    metric_name: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None

    def is_success(self) -> bool:
        return self.status == "SUCCESS"

    def is_failed_or_blocked(self) -> bool:
        return self.status in ("FAILED", "BLOCKED")

    def to_dict(self) -> dict[str, Any]:
        return to_json_safe(self.model_dump(mode="json"))


class TaskResultStore:
    """
    In-memory isolated storage for task results within a single query execution.
    Enforces query_id and dataset_id integrity.
    """

    def __init__(self, query_id: str, dataset_id: str):
        self.query_id = str(query_id)
        self.dataset_id = str(dataset_id)
        self._results: dict[str, TaskResult] = {}

    def store_result(self, result: TaskResult) -> None:
        """Store a task result, strictly enforcing query and dataset isolation."""
        if str(result.query_id) != self.query_id:
            raise ValueError(
                f"Query isolation violation: Cannot store result with query_id '{result.query_id}' "
                f"in store for query_id '{self.query_id}'."
            )
        if str(result.dataset_id) != self.dataset_id:
            raise ValueError(
                f"Dataset isolation violation: Cannot store result with dataset_id '{result.dataset_id}' "
                f"in store for dataset_id '{self.dataset_id}'."
            )
        self._results[result.task_id] = result

    def get_result(self, task_id: str) -> Optional[TaskResult]:
        """Retrieve task result by task_id."""
        return self._results.get(task_id)

    def mark_blocked(self, task_id: str, reason: str) -> None:
        """Mark a downstream task as BLOCKED due to upstream dependency failure."""
        self._results[task_id] = TaskResult(
            query_id=self.query_id,
            dataset_id=self.dataset_id,
            task_id=task_id,
            status="BLOCKED",
            error=f"Blocked: Upstream dependency failed - {reason}",
        )

    def get_all_results(self) -> dict[str, TaskResult]:
        """Return shallow copy of all task results."""
        return dict(self._results)

    def has_task(self, task_id: str) -> bool:
        return task_id in self._results

    def all_successful(self) -> bool:
        return bool(self._results) and all(r.is_success() for r in self._results.values())

    def any_failed(self) -> bool:
        return any(r.is_failed_or_blocked() for r in self._results.values())

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() for k, v in self._results.items()}
