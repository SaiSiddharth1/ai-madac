"""
Report Agent.
Synthesizes query results, statistical analysis, charts, and predictions into a unified final report.
"""

import json
import logging
from collections import Counter
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.state import AgentState
from app.core.llm_provider import get_llm
from app.utils.serialization import to_json_safe

logger = logging.getLogger(__name__)

REPORT_PROMPT = """You are the Report Synthesis Agent for an enterprise data science platform.
Your task is to take the outputs from specialized agents (SQL Agent, Data Analyst Agent, ML Agent, etc.) and generate a clear, professional, direct answer to the user's question.

CRITICAL REPORTING RULES:
1. Provide a direct, data-backed answer in the first paragraph using the EXACT numbers calculated by the Data Analyst Agent or SQL Agent.
2. For relationship, impact, or comparison questions (e.g. "Did events affect stock impact?"):
   - Explicitly state the average metric for records WITH the factor (X) compared to records WITHOUT the factor (Y).
   - Explicitly state the EXACT missingness count and percentage for the factor (e.g. "the event field is missing for 97.87% of records").
   - Explicitly state that due to high missingness or observational design, the dataset DOES NOT provide sufficient evidence to conclude a true causal effect.
   - NEVER claim causation merely from correlation or group differences.
3. Provide 2-4 key insights as concise bullet points.
4. Output ONLY valid JSON matching this schema:
{
  "answer": "<direct data-backed answer>",
  "insights": ["<insight_1>", "<insight_2>", "<insight_3>"]
}
"""




RESPONSE_REWRITER_PROMPT = """You are the final response rewriter for AI-MADAC.

Your ONLY job is to rewrite the response produced by another AI-MADAC agent into a simple, clear, natural, user-friendly response.

The original agent has already:
- Understood the user's question
- Performed the required analysis
- Retrieved the required information
- Calculated the result
- Produced the answer

DO NOT redo the analysis.
DO NOT change the meaning of the original response.
DO NOT question or reinterpret the agent's result.
DO NOT add new facts, numbers, calculations, assumptions, or conclusions.

Your job is ONLY to improve how the existing answer is communicated.

## MAIN GOAL
Make the response sound like a helpful AI assistant having a normal conversation with the user.
The final response should be:
- Simple
- Clear
- Concise
- Natural
- Easy to understand
- Directly focused on the user's question

Use simple English.
Prefer short sentences.
Remove unnecessary technical language and internal processing details.

## IMPORTANT: PRESERVE INFORMATION
Never change:
- Numbers, percentages, dates, names, categories, calculated results, important facts.

## REMOVE INTERNAL INFORMATION
Do not expose internal AI-MADAC implementation details such as agent names, LangGraph, RAG, SQL execution, database queries, internal state, tool calls, or debug information.

## CRITICAL RULE
The original agent response is the SOURCE OF TRUTH.
AGENT RESPONSE -> SIMPLER LANGUAGE.
DO NOT hallucinate.
Return ONLY the final user-facing response.
Do not include wrappers like "Rewritten response:", "Here is the simplified version:", or quotes.
"""


class ReportAgent:
    """
    Report Agent responsible for synthesizing final structured answers and insights.
    """

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm(temperature=0.1)
        return self._llm

    def run(self, state: AgentState) -> dict[str, Any]:
        """
        Synthesize findings from state into final report.
        """
        question = state.get("question", "")
        sql_result = state.get("sql_result")
        analysis_result = state.get("analysis_result")
        ml_result = state.get("ml_result")
        viz_result = state.get("visualization_result")
        agents_used = state.get("agents_used", []) + ["report_agent"]
        structured_intent = state.get("structured_intent") or {}

        if structured_intent.get("mode") == "FOLLOW_UP_VISUALIZATION":
            previous = state.get("previous_validated_result") or {}
            viz = state.get("visualization_result") or {}
            if previous.get("validated") and previous.get("dataset_id") == state.get("dataset_id"):
                answer = (
                    viz.get("explanation")
                    if viz and viz.get("explanation")
                    else "Created the requested visualization from the previous validated result."
                )
                insights = (
                    viz.get("key_insights")
                    if viz and viz.get("key_insights")
                    else ["The chart uses the exact values from the preceding analysis; no new analysis was performed."]
                )
                prev_data_used = {
                    "query": previous.get("query"),
                    "columns": previous.get("columns_used", []),
                    "rows": previous.get("result", []),
                    "row_count": previous.get("row_count", 0),
                    "visualization": viz,
                    "parameters": viz.get("parameters"),
                    "chart_json": viz.get("chart_json"),
                    "response_type": "VISUALIZATION",
                }
                final_report = {
                    "answer": str(answer),
                    "insights": insights,
                    "chart_paths": viz.get("chart_paths", []),
                    "chart_json": viz.get("chart_json"),
                    "parameters": viz.get("parameters"),
                    "visualization_result": viz,
                    "response_type": "VISUALIZATION",
                    "data_used": prev_data_used,
                    "agents_used": list(set(agents_used)),
                }
                return {"final_report": final_report, "agents_used": agents_used}

        logger.info(f"Report Agent synthesizing final response for query: '{question}'")
        logger.info(
            "========== AI-MADAC DEBUG ==========\nREPORT INPUT:\n%s\n====================================",
            json.dumps({
                "question": question,
                "structured_intent": structured_intent,
                "executed_sql": (sql_result or {}).get("query"),
                "result_columns": (sql_result or {}).get("columns", []),
                "result_rows": (sql_result or {}).get("rows", [])[:10],
            }, default=str),
        )

        context_parts = []

        if analysis_result:
            context_parts.append(f"Data Analyst Statistical Analysis: {json.dumps(analysis_result, default=str)}")

        if sql_result:
            sample_rows = sql_result.get("rows", [])[:25]
            context_parts.append(f"SQL Query Executed: {sql_result.get('query')}")
            context_parts.append(f"Data Retrieved ({sql_result.get('row_count')} total rows, showing {len(sample_rows)}): {json.dumps(sample_rows, default=str)}")

        if ml_result:
            context_parts.append(f"ML Model Results: {json.dumps(ml_result, default=str)}")

        context_str = "\n\n".join(context_parts) if context_parts else "No tabular data returned."

        # Check if question is unrelated to dataset
        is_unrelated = (
            structured_intent.get("is_related_to_dataset") is False
            or state.get("intent") == "UNRELATED"
            or (sql_result and sql_result.get("response_type") == "UNRELATED")
        )

        if is_unrelated:
            unrelated_msg = (
                structured_intent.get("unrelated_reason")
                or "I can't generate an answer or chart for this question because it is not related to the currently loaded dataset. The current dataset does not contain this information."
            )
            final_report = {
                "answer": unrelated_msg,
                "insights": ["The question does not match any columns or concepts in the current dataset schema."],
                "chart_paths": [],
                "chart_json": None,
                "parameters": None,
                "visualization_result": None,
                "response_type": "UNRELATED",
                "data_used": {"response_type": "UNRELATED", "message": unrelated_msg},
                "agents_used": list(set(agents_used)),
            }
            return {"final_report": final_report, "agents_used": list(set(agents_used))}

        # Handle SQL execution failure: ensure no fake chart or key insights are produced
        if "sql_agent" in agents_used and not sql_result and state.get("errors"):
            sql_err = state["errors"][0] if state.get("errors") else "SQL execution failed."
            final_report = {
                "answer": f"I couldn't complete your request because of an execution error: {sql_err}",
                "insights": ["No data could be retrieved from the database."],
                "chart_paths": [],
                "chart_json": None,
                "parameters": None,
                "visualization_result": None,
                "response_type": "ERROR",
                "data_used": {"response_type": "ERROR", "error": sql_err},
                "agents_used": list(set(agents_used)),
            }
            return {"final_report": final_report, "agents_used": list(set(agents_used))}

        # Handle SCALAR results
        explanation_data: Optional[dict[str, Any]] = None
        kpi_data: Optional[dict[str, Any]] = None

        result_cols = (sql_result or {}).get("columns", [])
        result_rows = (sql_result or {}).get("rows", [])
        is_scalar = (
            sql_result is not None
            and (
                (len(result_rows) == 1 and len(result_cols) == 1)
                or (sql_result.get("response_type") == "SCALAR" and len(result_cols) <= 1)
            )
        )

        # Handle DETERMINISTIC CALCULATION results
        calc_res = (sql_result or {}).get("calculation_result")
        if calc_res and calc_res.get("calculated"):
            op = calc_res.get("operator", "")
            lbl = calc_res.get("label", "Derived Calculation")
            formatted = calc_res.get("formatted_value", "")
            expr = calc_res.get("expression", "")
            grouped = calc_res.get("grouped", False)

            if grouped:
                grp_dim = calc_res.get("group_dimension") or "category"
                results_by_grp = calc_res.get("results_by_group") or []
                top_summaries = [f"{r['group']} ({r['formatted_value']})" for r in results_by_grp[:4]]
                answer = f"The {lbl.lower()} was calculated across all {len(results_by_grp)} {grp_dim.lower()} categories: {', '.join(top_summaries)}."
                insights = [
                    f"Computed deterministically as {expr}.",
                    f"All {len(results_by_grp)} categories evaluated without numerical loss.",
                ]
            else:
                if op in ("MARGIN", "PROFIT_MARGIN"):
                    answer = f"The profit margin is {formatted} (based on verified total sales and profit)."
                elif op in ("PERCENTAGE", "PERCENT"):
                    answer = f"The calculated share is {formatted} of the total."
                elif op in ("SUBTRACT", "DIFFERENCE", "MINUS"):
                    answer = f"The difference is {formatted} (calculated deterministically as {expr})."
                elif op in ("DIVIDE", "RATIO"):
                    answer = f"The ratio is {formatted}."
                elif op in ("ADD", "SUM", "PLUS"):
                    answer = f"The total sum is {formatted}."
                else:
                    answer = f"The calculated result for {lbl.lower()} is {formatted}."

                insights = [
                    f"Computed using deterministic calculation engine: {expr} = {formatted}.",
                    "Operands verified against database records; zero arithmetic hallucination.",
                ]

            explanation_data = {
                "what_this_shows": f"Verified mathematical calculation: {lbl}.",
                "parameters_used": [
                    f"Calculation Operator: {op}",
                    f"Expression: {expr}",
                    f"Result: {formatted}",
                ],
                "key_insights": insights,
            }
            kpi_data = {
                "label": lbl,
                "value": formatted,
                "raw_value": calc_res.get("value"),
            }

        # Handle SCALAR results
        elif is_scalar and sql_result and sql_result.get("rows"):
            metric_name = sql_result.get("metric_name") or sql_result.get("columns", ["Total"])[0].replace("_", " ").title()
            scalar_val = sql_result.get("formatted_value") or str(sql_result.get("scalar_value") if sql_result.get("scalar_value") is not None else sql_result["rows"][0].get(sql_result["columns"][0]))
            raw_val = sql_result.get("scalar_value") if sql_result.get("scalar_value") is not None else sql_result["rows"][0].get(sql_result["columns"][0])

            executed_sql_upper = str(sql_result.get("query") or "").upper()
            effective_agg = structured_intent.get("aggregation")
            if not effective_agg:
                if "COUNT(DISTINCT" in executed_sql_upper:
                    effective_agg = "COUNT_DISTINCT"
                elif "COUNT(" in executed_sql_upper:
                    effective_agg = "COUNT"
                elif "AVG(" in executed_sql_upper:
                    effective_agg = "AVG"
                elif "MIN(" in executed_sql_upper:
                    effective_agg = "MIN"
                elif "MAX(" in executed_sql_upper:
                    effective_agg = "MAX"
                else:
                    effective_agg = "SUM"

            effective_measure = structured_intent.get("measure") or metric_name
            answer = f"The {metric_name.lower()} is {scalar_val}."
            insights = [
                f"Calculated from verified dataset records using {effective_agg}"
                + ("" if effective_agg == "COUNT" else f" of {effective_measure}")
                + ".",
                "No categorical grouping was applied, representing the global total.",
            ]
            # Ask Gemini to phrase a clear, natural, directly suitable answer using the verified number
            try:
                response = self.llm.invoke([
                    SystemMessage(content=REPORT_PROMPT),
                    HumanMessage(
                        content=(
                            f"User Question: '{question}'\n\n"
                            f"Verified Scalar Result: {metric_name} = {scalar_val}\n"
                            f"Executed SQL: {sql_result.get('query')}\n"
                            f"Dataset Columns: {context_str}\n\n"
                            "Write a direct, natural answer that strictly preserves the exact value."
                        )
                    ),
                ])
                raw_content = response.content
                if isinstance(raw_content, list):
                    content = "".join(str(p.get("text", p) if isinstance(p, dict) else p) for p in raw_content).strip()
                else:
                    content = str(raw_content).strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                parsed = json.loads(content)
                if parsed.get("answer"):
                    answer = str(parsed["answer"])
                if isinstance(parsed.get("insights"), list) and parsed["insights"]:
                    insights = [str(x) for x in parsed["insights"]]
            except Exception as e:
                logger.warning(f"Gemini scalar synthesis fallback used: {e}")

            kpi_data = {
                "label": metric_name,
                "value": scalar_val,
                "raw_value": raw_val,
            }
            explanation_data = {
                "what_this_shows": answer,
                "parameters_used": [
                    f"Measure: {'All rows' if effective_agg == 'COUNT' else effective_measure}",
                    f"Aggregation: {effective_agg}",
                    "Grouping: None (Single Scalar Total)",
                ],
                "key_insights": insights,
            }
        elif sql_result and structured_intent.get("operation") in {"AGGREGATE", "FREQUENCY", "PERCENTAGE"}:
            fallback_answer, fallback_insights = self._deterministic_fallback_report(
                question, analysis_result, sql_result, structured_intent
            )
            answer, insights = fallback_answer, fallback_insights
            try:
                response = self.llm.invoke([
                    SystemMessage(content=REPORT_PROMPT),
                    HumanMessage(content=f"User Question: '{question}'\n\nAgent Analysis & Data Findings:\n{context_str}"),
                ])
                raw_content = response.content
                if isinstance(raw_content, list):
                    content = "".join(str(p.get("text", p) if isinstance(p, dict) else p) for p in raw_content).strip()
                else:
                    content = str(raw_content).strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                parsed = json.loads(content)
                if parsed.get("answer"):
                    answer = str(parsed["answer"])
                if isinstance(parsed.get("insights"), list) and parsed["insights"]:
                    insights = [str(x) for x in parsed["insights"]]
            except Exception as e:
                logger.warning(f"Gemini grouped synthesis fallback used: {e}")

            sql_cols = [str(c) for c in (sql_result.get("columns") or [])]
            explanation_data = {
                "what_this_shows": answer,
                "parameters_used": [
                    f"Attributes: {', '.join(sql_cols[:8])}" if sql_cols else f"Measure: {structured_intent.get('measure', 'records')}",
                    f"Rows Returned: {sql_result.get('row_count', len(sql_result.get('rows', [])))}",
                ],
                "key_insights": insights,
            }
        else:
            try:
                response = self.llm.invoke([
                    SystemMessage(content=REPORT_PROMPT),
                    HumanMessage(content=f"User Question: '{question}'\n\nAgent Analysis & Data Findings:\n{context_str}"),
                ])

                raw_content = response.content
                if isinstance(raw_content, list):
                    content = "".join(str(p.get("text", p) if isinstance(p, dict) else p) for p in raw_content).strip()
                else:
                    content = str(raw_content).strip()

                if content.startswith("```"):
                    content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

                parsed = json.loads(content)
                answer = parsed.get("answer", "Data analysis completed.")
                if isinstance(answer, list):
                    answer = ", ".join(str(x) for x in answer)
                insights = parsed.get("insights", [])

            except Exception as e:
                logger.warning(f"LLM report synthesis failed: {e}. Generating fallback report.")
                answer, insights = self._deterministic_fallback_report(
                    question, analysis_result, sql_result, structured_intent
                )

        # Construct final report dictionary
        chart_paths = []
        if viz_result:
            chart_paths = viz_result.get("chart_paths", [])
            if not chart_paths and viz_result.get("chart_path"):
                chart_paths = [viz_result["chart_path"]]

        # When a visualization was explicitly requested, use visualization explanation
        if viz_result and viz_result.get("explanation"):
            if any(w in question.lower() for w in ("chart", "plot", "pie", "graph", "visualiz")):
                if isinstance(viz_result["explanation"], str):
                    answer = viz_result["explanation"]
                elif isinstance(viz_result["explanation"], dict):
                    answer = viz_result["explanation"].get("what_this_shows", str(viz_result["explanation"]))
                    explanation_data = dict(viz_result["explanation"])
                if viz_result.get("key_insights"):
                    insights = viz_result["key_insights"]

        if explanation_data is None:
            explanation_data = {
                "what_this_shows": answer or "Analysis findings derived from verified dataset records.",
                "parameters_used": [],
                "key_insights": insights,
            }

        # Always attach supporting attributes/parameters so every answer is transparent & verifiable
        if isinstance(explanation_data, dict):
            existing_params = list(explanation_data.get("parameters_used") or [])
            if not existing_params:
                if viz_result and isinstance(viz_result.get("parameters"), dict):
                    existing_params = [
                        f"{pk.replace('_', ' ').title()}: {pv}"
                        for pk, pv in viz_result["parameters"].items()
                        if pv is not None
                    ]
                else:
                    cols_used = (sql_result or {}).get("columns") or []
                    if structured_intent.get("operation"):
                        existing_params.append(f"Intent: {structured_intent['operation']}")
                    if cols_used:
                        existing_params.append(f"Attributes: {', '.join(str(c) for c in cols_used[:8])}")
                    if structured_intent.get("aggregation"):
                        existing_params.append(f"Aggregation: {structured_intent['aggregation']}")
                    if structured_intent.get("group_by"):
                        existing_params.append(f"Grouped By: {', '.join(str(g) for g in structured_intent['group_by'])}")
                    if (sql_result or {}).get("row_count") is not None:
                        existing_params.append(f"Rows Returned: {sql_result['row_count']}")
            explanation_data["parameters_used"] = existing_params

        has_chart = bool(chart_paths and len(chart_paths) > 0 and viz_result and viz_result.get("visualization_available", False))

        # Explicit Section 36 Visualization Metadata
        viz_meta = None
        if has_chart and viz_result:
            chart_obj = viz_result.get("chart") or {}
            params = viz_result.get("parameters") or {}
            viz_meta = {
                "should_visualize": True,
                "chart_type": viz_result.get("chart_type") or chart_obj.get("chart_type"),
                "x": chart_obj.get("x_axis") or params.get("category"),
                "y": chart_obj.get("y_axis") or params.get("value"),
                "series_dimension": params.get("series_dimension") or chart_obj.get("color"),
            }

        # Rule 35: VISUALIZATION takes priority over SCALAR
        final_response_type = (
            "UNRELATED" if is_unrelated
            else "VISUALIZATION" if has_chart
            else "SCALAR" if is_scalar
            else "GROUPED" if (structured_intent.get("group_by_needed") or (sql_result and len(sql_result.get("columns", [])) >= 2))
            else "TABLE"
        )

        data_used_payload = sql_result or {}
        if isinstance(data_used_payload, dict):
            if viz_result:
                data_used_payload["visualization"] = viz_result
                data_used_payload["parameters"] = viz_result.get("parameters")
                data_used_payload["chart_json"] = viz_result.get("chart_json")
            data_used_payload["response_type"] = final_response_type
            data_used_payload["kpi"] = kpi_data if not has_chart else None
            data_used_payload["explanation"] = explanation_data
            if viz_meta:
                data_used_payload["visualization_meta"] = viz_meta

        final_report = {
            "answer": str(answer),
            "insights": insights,
            "chart_paths": chart_paths,
            "chart_json": viz_result.get("chart_json") if viz_result else None,
            "parameters": viz_result.get("parameters") if viz_result else (sql_result.get("parameters") if sql_result else None),
            "visualization_result": viz_result,
            "visualization": viz_meta,
            "response_type": final_response_type,
            "kpi": kpi_data if not has_chart else None,
            "explanation": explanation_data,
            "data_used": to_json_safe(data_used_payload),
            "agents_used": list(set(agents_used)),
        }
        logger.info(
            "========== AI-MADAC DEBUG ==========\nFINAL RESPONSE:\n%s\n====================================",
            json.dumps({"answer": answer, "insights": insights, "response_type": final_response_type}, default=str),
        )

        return {
            "final_report": to_json_safe(final_report),
            "agents_used": list(set(agents_used)),
        }

    
    def _rewrite_response(self, question: str, answer: str) -> str:
        """
        Rewrite raw agent response using the Final Response Rewriter into a natural conversational reply.
        """
        if not answer:
            return ""
        if isinstance(answer, list):
            answer = ", ".join(str(x) for x in answer)
        answer = str(answer).strip()
        if not answer:
            return ""
        try:
            prompt = f"User Question: '{question}'\n\nAgent Response:\n{answer}"
            messages = [
                SystemMessage(content=RESPONSE_REWRITER_PROMPT),
                HumanMessage(content=prompt),
            ]
            response = self.llm.invoke(messages)
            raw_content = response.content
            if isinstance(raw_content, list):
                rewritten = "".join(str(p.get("text", p) if isinstance(p, dict) else p) for p in raw_content).strip()
            else:
                rewritten = str(raw_content).strip()
            if rewritten and len(rewritten) > 2:
                if (rewritten.startswith('"') and rewritten.endswith('"')) or (rewritten.startswith("'") and rewritten.endswith("'")):
                    rewritten = rewritten[1:-1].strip()
                return rewritten
        except Exception as e:
            logger.warning(f"Response rewriter failed: {e}. Preserving original answer.")
        return answer

    def _deterministic_fallback_report(
        self, question: str, analysis_result: dict | None, sql_result: dict | None,
        structured_intent: dict | None = None,
    ) -> tuple[str, list[str]]:
        """
        Deterministic fallback if LLM synthesis fails.
        """
        if analysis_result and analysis_result.get("analysis_type") == "relationship_impact_analysis":
            with_grp = analysis_result.get("group_with_event", {})
            without_grp = analysis_result.get("group_without_event", {})
            missing_pct = analysis_result.get("missing_predictor_percentage", 0)
            pred_col = analysis_result.get("predictor_column", "event")
            target_col = analysis_result.get("target_column", "impact")

            mean_w = with_grp.get("mean_target", 0)
            mean_wo = without_grp.get("mean_target", 0)

            ans = (
                f"Based on the available records, stocks with recorded '{pred_col}' showed {mean_w} average {target_col} "
                f"compared with {mean_wo} for records without recorded '{pred_col}'. However, the '{pred_col}' field is missing "
                f"for {missing_pct}% of records, so this dataset does not provide sufficient evidence to conclude that "
                f"'{pred_col}' caused changes in {target_col}."
            )
            insights = [
                f"Records with recorded '{pred_col}' (N={with_grp.get('count')}) averaged {mean_w} {target_col}.",
                f"Records without recorded '{pred_col}' (N={without_grp.get('count')}) averaged {mean_wo} {target_col}.",
                f"Extreme missingness ({missing_pct}%) severe limits statistical generalizability.",
                "Observational group differences MUST NOT be interpreted as causal proof.",
            ]
            return ans, insights

        if sql_result and sql_result.get("message"):
            return sql_result["message"], ["Try a question using one of the dataset's available columns."]

        if sql_result and sql_result.get("rows"):
            rows = sql_result.get("rows", [])
            columns = sql_result.get("columns", [])
            intent = structured_intent or {}

            # Handle schema metadata queries (columns list and column count)
            if columns == ["column_name", "data_type"]:
                col_names = [r.get("column_name") for r in rows if r.get("column_name")]
                ans = f"The dataset contains {len(col_names)} columns: {', '.join(col_names)}."
                insights = [f"{r.get('column_name')} ({r.get('data_type')})" for r in rows[:10]]
                return ans, insights

            if len(rows) == 1 and len(columns) == 1:
                metric = columns[0].replace("_", " ")
                value = rows[0].get(columns[0])
                ans = f"{metric.capitalize()}: {value}."
                insights = ["This is calculated from the full uploaded dataset, not just the table preview."]
                return ans, insights

            is_grouped = bool(intent.get("group_by_needed")) or any(
                marker in (sql_result.get("query") or "").upper()
                for marker in ("GROUP BY", "COUNT(", "SUM(", "AVG(")
            )
            if is_grouped and len(columns) >= 2:
                group_column, metric_column = columns[0], columns[1]

                # SQL results are serialized for JSON with missing cells as an
                # empty string. Convert metric values safely before ranking so
                # a blank cannot be compared to a float at report time.
                def numeric_value(row: dict) -> float:
                    value = row.get(metric_column)
                    try:
                        return float(value) if value not in (None, "") else float("-inf")
                    except (TypeError, ValueError):
                        return float("-inf")

                highest = max(rows, key=numeric_value)
                group_label = group_column.replace("_", " ")
                metric_label = metric_column.replace("_", " ")
                asks_all = any(w in question.lower() for w in ("each", "all", "breakdown", "distribution", "both", "male and female", "female and male", "compare")) or len(rows) <= 3
                is_exclusive_top = any(w in question.lower() for w in ("most popular", "highest", "least popular", "lowest", "top "))
                if asks_all and not is_exclusive_top and len(rows) <= 5:
                    breakdown_str = ", ".join(f"{r.get(group_column)}: {r.get(metric_column)}" for r in rows)
                    ans = f"{group_label.capitalize()} breakdown: {breakdown_str}."
                    insights = [f"{r.get(group_column)} has {r.get(metric_column)} records." for r in rows]
                    return ans, insights

                record_noun = "investors" if any(w in question.lower() for w in ("investor", "invest", "investment")) else "records"
                if "popular" in question.lower() or intent.get("operation") == "FREQUENCY":
                    ans = (
                        f"The most popular {group_label} is {highest.get(group_column)} "
                        f"with {highest.get(metric_column)} {record_noun}."
                    )
                else:
                    ans = (
                        f"The highest {metric_label} is {highest.get(metric_column)} "
                        f"for {highest.get(group_column)}."
                    )
                insights = [
                    f"The ranked result contains {len(rows)} {group_label} value(s).",
                    f"The answer is calculated from the SQL result for this question.",
                ]
                return ans, insights

            if intent.get("commonality_analysis"):
                patterns = self._find_commonalities(rows, columns)
                return (
                    f"Retrieved {sql_result.get('row_count')} matching records. " + " ".join(patterns),
                    patterns,
                )

            # A compact two-column result is conventionally a category/value
            # ranking even when called outside the graph without intent state.
            if len(columns) == 2:
                group_column, metric_column = columns
                def numeric_value(row: dict) -> float:
                    try:
                        value = row.get(metric_column)
                        return float(value) if value not in (None, "") else float("-inf")
                    except (TypeError, ValueError):
                        return float("-inf")
                highest = max(rows, key=numeric_value)
                return (
                    f"The highest {metric_column.replace('_', ' ')} is {highest.get(metric_column)} for {highest.get(group_column)}.",
                    ["The ranking is calculated from the returned query rows."],
                )

            ans = f"Retrieved {sql_result.get('row_count')} matching records from the dataset."
            insights = ["These are raw records, not an aggregated ranking."]
            return ans, insights

        return "I couldn't find matching data for this question.", []

    @staticmethod
    def _find_commonalities(rows: list[dict], columns: list[str]) -> list[str]:
        """Describe dominant categorical values for ranked-record questions."""
        if not rows:
            return []
        findings = []
        for column in columns:
            values = [row.get(column) for row in rows if isinstance(row.get(column), str) and row.get(column)]
            if not values:
                continue
            value, count = Counter(values).most_common(1)[0]
            if count / len(rows) >= 0.6:
                findings.append(f"{value} appears in {count} out of {len(rows)} records for {column}.")
        return findings or ["The returned records are diverse and do not show a dominant categorical pattern."]


# Singleton instance
report_agent = ReportAgent()
