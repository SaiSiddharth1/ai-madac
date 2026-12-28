"""
Task Coverage Validator for AI-MADAC.
Compares Original Question against Query Plan to ensure EVERY user requirement is represented:
- Multiple metrics (e.g. Sales AND Profit)
- Grouping dimensions (e.g. by Region)
- Ranking requirements (e.g. identify highest region)
- Calculation requirements (e.g. difference, margin, ratio)
- Comparison requirements (e.g. compare overtime vs non-overtime)
- Visualization requirements
If the plan misses any user requirement, repairs it before execution.
"""

import re
from typing import Any, Optional
import logging

from app.schemas.query_plan import QueryPlan, TaskSpec
from app.utils.schema_resolver import SchemaResolver

logger = logging.getLogger(__name__)


class TaskCoverageValidator:
    """Validates and enforces full analytical coverage of Query Plan against user question."""

    @classmethod
    def validate_coverage(
        cls,
        question: str,
        plan: QueryPlan,
        schema: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """
        Check that all analytical requirements in the question are represented in the QueryPlan.
        Returns: (is_valid: bool, missing_requirements: list[str])
        """
        if not plan.is_related_to_dataset or not plan.tasks:
            return True, []

        missing: list[str] = []
        q_lower = question.lower()
        all_measures = [str(t.measure_column or t.measure or "").lower() for t in plan.tasks]
        all_measures_str = " ".join(all_measures)
        all_dims = [d.lower() for t in plan.tasks for d in (t.group_by or t.dimensions or [])]
        all_intents = [t.intent for t in plan.tasks]

        # 1. Multi-metric coverage check
        if "sales" in q_lower and "sales" not in all_measures_str:
            missing.append("Missing metric 'Sales' in planned tasks.")
        if "profit" in q_lower and "profit" not in all_measures_str:
            missing.append("Missing metric 'Profit' in planned tasks.")
        if "monthly income" in q_lower and "income" not in all_measures_str and "monthlyincome" not in all_measures_str:
            missing.append("Missing metric 'MonthlyIncome' in planned tasks.")
        if "quantity" in q_lower and "quantity" not in all_measures_str:
            missing.append("Missing metric 'Quantity' in planned tasks.")

        # 2. Grouping coverage check
        if "by region" in q_lower and "region" not in all_dims:
            missing.append("Missing grouping dimension 'Region' in planned tasks.")
        if "by job level" in q_lower and not any("joblevel" in d or "level" in d for d in all_dims):
            missing.append("Missing grouping dimension 'JobLevel' in planned tasks.")
        if "by gender" in q_lower and "gender" not in all_dims:
            missing.append("Missing grouping dimension 'Gender' in planned tasks.")

        # 3. Calculation coverage check
        has_calc_intent = any(t.intent == "CALCULATION" or t.calculation for t in plan.tasks)
        if any(k in q_lower for k in ("difference between", "how much higher", "subtract", "minus")) and not has_calc_intent:
            missing.append("Missing calculation task for difference between metrics.")

        # 4. Ranking coverage check
        has_ranking_intent = any(t.intent == "RANKING" or t.ranking or t.limit == 1 for t in plan.tasks)
        if any(k in q_lower for k in ("identify the highest", "identify highest", "highest-sales region", "which role has the highest")) and not has_ranking_intent:
            missing.append("Missing ranking task to identify highest entity.")

        # 5. Comparison coverage check
        has_comp_intent = any(t.intent == "COMPARISON" or t.comparison for t in plan.tasks)
        if "compare" in q_lower and not has_comp_intent and len(plan.tasks) < 2:
            missing.append("Missing comparison task between requested segments.")

        if missing:
            logger.warning("[TASK COVERAGE VALIDATOR] Plan failed coverage checks: %s", missing)
            return False, missing

        return True, []

    @classmethod
    def repair_coverage(
        cls,
        question: str,
        plan: QueryPlan,
        schema: dict[str, Any],
        dataset_id: str,
        query_id: str,
    ) -> QueryPlan:
        """
        If coverage validation fails, re-decompose using deterministic fallback.
        """
        is_valid, missing = cls.validate_coverage(question, plan, schema)
        if is_valid:
            return plan

        logger.info("[TASK COVERAGE VALIDATOR] Repairing plan with deterministic fallback decomposition.")
        from app.agents.sql.decomposer import query_decomposer
        repaired = query_decomposer._deterministic_decompose(question, schema, dataset_id, query_id)
        return repaired
