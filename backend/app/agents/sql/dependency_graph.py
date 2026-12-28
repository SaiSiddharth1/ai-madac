"""
Task Dependency Graph Builder for AI-MADAC.
Constructs directed acyclic graphs (DAG) of analytical tasks:
- Determines topological execution waves.
- Tracks dependency resolution.
- Blocks downstream tasks if upstream dependencies fail.
"""

from collections import defaultdict, deque
from typing import Any, Optional
import logging

from app.schemas.query_plan import QueryPlan, TaskSpec

logger = logging.getLogger(__name__)


class DependencyGraph:
    """Directed Acyclic Graph of analytical tasks."""

    def __init__(self, plan: QueryPlan):
        self.plan = plan
        self.tasks: dict[str, TaskSpec] = {t.task_id: t for t in plan.tasks}
        self.adj_list: dict[str, list[str]] = defaultdict(list)
        self.in_degree: dict[str, int] = {t.task_id: 0 for t in plan.tasks}

        self._build_graph()

    def _build_graph(self) -> None:
        """Construct adjacency list and in-degree from plan dependencies."""
        for task in self.plan.tasks:
            deps = self.plan.get_dependencies_for_task(task.task_id)
            for dep_id in deps:
                if dep_id in self.tasks:
                    self.adj_list[dep_id].append(task.task_id)
                    self.in_degree[task.task_id] += 1

    def get_execution_waves(self) -> list[list[str]]:
        """
        Topological sort returning tasks organized into concurrent execution waves.
        Wave 0: Tasks with 0 dependencies.
        Wave 1: Tasks that depend only on Wave 0 tasks, etc.
        """
        in_deg = dict(self.in_degree)
        queue = deque([tid for tid, deg in in_deg.items() if deg == 0])
        waves: list[list[str]] = []

        visited_count = 0
        while queue:
            current_wave = []
            for _ in range(len(queue)):
                curr = queue.popleft()
                current_wave.append(curr)
                visited_count += 1
                for neighbor in self.adj_list[curr]:
                    in_deg[neighbor] -= 1
                    if in_deg[neighbor] == 0:
                        queue.append(neighbor)
            waves.append(current_wave)

        if visited_count < len(self.tasks):
            logger.error("[DEPENDENCY GRAPH] Circular dependency detected in tasks!")
            # Fallback: linear order
            return [[t.task_id for t in self.plan.tasks]]

        return waves

    def is_task_ready(self, task_id: str, completed_task_ids: set[str]) -> bool:
        """Check if all dependencies for a task have completed successfully."""
        deps = self.plan.get_dependencies_for_task(task_id)
        return all(d in completed_task_ids for d in deps)

    def is_task_blocked(self, task_id: str, failed_or_blocked_ids: set[str]) -> bool:
        """Check if any upstream dependency failed or was blocked."""
        deps = self.plan.get_dependencies_for_task(task_id)
        return any(d in failed_or_blocked_ids for d in deps)
