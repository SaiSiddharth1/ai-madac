"""
SQL Repair Loop for AI-MADAC.
Implements the self-correction execution feedback loop:
- Catches syntax, execution, and semantic validation failures.
- Formulates targeted critique identifying exact mismatch (e.g. aggregation mismatch, column mismatch).
- Regenerates repaired SQL and re-executes up to 3 attempts.
"""

from typing import Any, Optional
import pandas as pd
import sqlalchemy as sa
import logging

from app.agents.sql.generator import sql_generator
from app.agents.sql.result_inspector import ResultInspector
from app.agents.sql.static_validator import SQLStaticValidator
from app.core.llm_provider import get_llm
from app.db.database import sync_engine
from app.schemas.query_plan import TaskSpec

logger = logging.getLogger(__name__)

REPAIR_PROMPT = """You are the SQL Repair Agent for AI-MADAC.
The previous SQL execution or semantic inspection failed.
Your task is to fix the SQL query to strictly fulfill the Task Contract.

TABLE NAME:
"{table_name}"

SCHEMA:
{schema_desc}

TASK CONTRACT:
{task_desc}

GENERATED SQL THAT FAILED:
{failed_sql}

FAILURE CRITIQUE / ERROR:
{critique}

CRITICAL RULES:
1. Fix the EXACT issues listed in the failure critique.
2. If aggregation mismatch: use the exact requested aggregation (AVG, SUM, MAX, MIN, COUNT).
3. If dimension mismatch: group by the exact requested dimensions.
4. Output ONLY the raw SQL query. No markdown, no explanations.
"""


class SQLRepairLoop:
    """Manages iterative repair of SQL queries based on execution critique."""

    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm(temperature=0.0)
        return self._llm

    def execute_with_repair(
        self,
        initial_sql: str,
        task: TaskSpec,
        schema: dict[str, Any],
        safe_table: str,
        question: str = "",
    ) -> tuple[Optional[pd.DataFrame], str, Optional[str]]:
        """
        Execute SQL statement with up to max_attempts repair cycles.
        Returns: (df, final_sql, error)
        """
        current_sql = initial_sql
        last_error = None

        for attempt in range(1, self.max_attempts + 1):
            logger.info("[SQL REPAIR LOOP] Attempt %d/%d for Task %s: %s", attempt, self.max_attempts, task.task_id, current_sql)

            # 1. Static validation
            is_valid, static_err = SQLStaticValidator.validate(current_sql, schema, safe_table)
            if not is_valid:
                last_error = f"Static validation error: {static_err}"
                current_sql = self._repair_sql(current_sql, task, schema, safe_table, last_error)
                continue

            # 2. Execution
            try:
                escaped_sql = current_sql.replace("%", "%%") if ("%" in current_sql and "%(" not in current_sql) else current_sql
                df = pd.read_sql(sa.text(escaped_sql), con=sync_engine)
            except Exception as e:
                last_error = f"Database execution error: {str(e)}"
                logger.warning("[SQL REPAIR LOOP] Execution error on attempt %d: %s", attempt, last_error)
                if attempt < self.max_attempts:
                    current_sql = self._repair_sql(current_sql, task, schema, safe_table, last_error)
                continue

            # 3. Execution-based Semantic Result Inspection
            inspection = ResultInspector.inspect(df, task, schema)
            if not inspection.is_valid:
                last_error = inspection.critique
                logger.warning("[SQL REPAIR LOOP] Semantic inspection failed on attempt %d:\n%s", attempt, last_error)
                if attempt < self.max_attempts:
                    current_sql = self._repair_sql(current_sql, task, schema, safe_table, last_error)
                continue

            # Successful validation and execution!
            logger.info("[SQL REPAIR LOOP] Task %s succeeded on attempt %d.", task.task_id, attempt)
            return df, current_sql, None

        logger.error("[SQL REPAIR LOOP] Task %s failed all %d repair attempts. Last error: %s", task.task_id, self.max_attempts, last_error)
        return None, current_sql, last_error

    def _repair_sql(
        self,
        failed_sql: str,
        task: TaskSpec,
        schema: dict[str, Any],
        safe_table: str,
        critique: str,
    ) -> str:
        """Formulate targeted repair SQL using critique."""
        raw_cols = schema.get("columns", []) if isinstance(schema, dict) else []
        col_desc = "\n".join([f"- {c.get('name')} ({c.get('dtype')})" for c in raw_cols if isinstance(c, dict)])

        # First try deterministic contract builder
        if "dimension mismatch" in critique.lower() or "aggregation mismatch" in critique.lower():
            # Build deterministic contract query
            contract = task.to_query_contract("repair", "repair", task.description)
            from app.agents.sql.agent import sql_agent
            repaired = sql_agent._build_query_from_contract(contract, schema, safe_table)
            if repaired != failed_sql:
                return repaired

        # LLM-assisted targeted repair
        try:
            from langchain_core.messages import SystemMessage, HumanMessage
            prompt = REPAIR_PROMPT.format(
                table_name=safe_table,
                schema_desc=col_desc,
                task_desc=task.model_dump_json(indent=2),
                failed_sql=failed_sql,
                critique=critique,
            )
            response = self.llm.invoke([SystemMessage(content="You are an expert SQL repair agent."), HumanMessage(content=prompt)])
            text = response.content.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return text
        except Exception as e:
            logger.warning("[SQL REPAIR LOOP] LLM repair call failed: %s", e)
            return failed_sql


sql_repair_loop = SQLRepairLoop()
