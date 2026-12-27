"use client";

import { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import {
  Sparkles,
  Send,
  BarChart3,
  Table2,
  Database,
  Copy,
  Check,
  AlertTriangle,
  AlertCircle,
  Loader2,
  Lightbulb,
  ChevronRight,
  Trash2,
  SlidersHorizontal,
} from "lucide-react";
import { apiGetDatasetQueries, apiDeleteQuery, apiClearDatasetQueries } from "@/lib/api";
import AgentStatusBadge from "./AgentStatusBadge";
import AgentWorkflow, { WorkflowState, AgentState } from "./AgentWorkflow";
import PlotlyChart from "./PlotlyChart";
import KpiCard from "./KpiCard";
import InteractiveTable from "./InteractiveTable";

interface ChatInterfaceProps {
  datasetId: string;
  datasetName: string;
}

const SAMPLE_QUESTIONS = [
  "Show a summary of this dataset.",
  "Show basic statistics for the numerical columns.",
  "Which columns contain missing values?",
  "What are the unique values in the categorical columns?",
  "Show the first 10 records.",
  "How many rows are in this dataset?",
  "How many columns are in this dataset?",
  "What are the column names?",
];

function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {}
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      aria-label={copied ? "Copied to clipboard" : `${label} to clipboard`}
      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium text-slate-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
    >
      {copied ? (
        <>
          <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
          <span className="text-emerald-400">Copied</span>
        </>
      ) : (
        <>
          <Copy className="w-3.5 h-3.5" aria-hidden="true" />
          <span>{label}</span>
        </>
      )}
    </button>
  );
}

export default function ChatInterface({ datasetId, datasetName }: ChatInterfaceProps) {
  const [history, setHistory] = useState<any[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [fetchingHistory, setFetchingHistory] = useState(true);
  const [workflowState, setWorkflowState] = useState<WorkflowState | null>(null);
  const [activeViews, setActiveViews] = useState<Record<string, "chart" | "table">>({});
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [clearingAll, setClearingAll] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const emptyStateRef = useRef<HTMLDivElement>(null);
  const sessionIdRef = useRef("");

  useEffect(() => {
    const key = `madac_session_${datasetId}`;
    let sessionId = localStorage.getItem(key);
    if (!sessionId) {
      sessionId = crypto.randomUUID();
      localStorage.setItem(key, sessionId);
    }
    sessionIdRef.current = sessionId;
  }, [datasetId]);

  useGSAP(
    () => {
      if (history.length > 0 || fetchingHistory) return;
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      gsap.from(".welcome-stagger", {
        opacity: 0,
        y: 16,
        duration: 0.55,
        stagger: 0.06,
        ease: "power3.out",
        clearProps: "transform",
      });
    },
    { scope: emptyStateRef, dependencies: [history.length, fetchingHistory] }
  );

  const getHistoricalWorkflowState = (query: any, report: any): WorkflowState => {
    const intent = query.intent || "DATA_RETRIEVAL";
    const plan = report.agents_used || ["sql_agent", "report_agent"];
    const agents: Record<string, AgentState> = {
      supervisor_agent: { status: "completed", message: "Intent detected: " + intent },
    };
    plan.forEach((agent: string) => {
      agents[agent] = { status: "completed", message: "Task completed successfully" };
    });
    const allAgents = [
      "sql_agent", "data_analyst_agent", "ml_agent",
      "visualization_agent", "visualization_validator", "chart_renderer",
      "rag_agent", "report_agent",
    ];
    allAgents.forEach((a) => {
      if (!plan.includes(a)) agents[a] = { status: "skipped", message: "Not required" };
    });
    if (report && !report.chart_paths?.length && (report.kpi || report.response_type === "SCALAR")) {
      if (agents.chart_renderer) {
        agents.chart_renderer = { status: "skipped", message: "Chart skipped — result is better represented as a KPI" };
      }
    }
    return { intent, executionPlan: plan, agents };
  };

  useEffect(() => {
    loadQueryHistory();
  }, [datasetId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [history, loading]);

  const loadQueryHistory = async () => {
    try {
      const data = await apiGetDatasetQueries(datasetId);
      setHistory(data.reverse());
    } catch (err) {
      console.error("Failed to load query history:", err);
    } finally {
      setFetchingHistory(false);
    }
  };

  const handleDeleteMessage = async (queryId?: string, localId?: string) => {
    if (!queryId && localId) {
      setHistory((prev) => prev.filter((m) => m.id !== localId));
      return;
    }
    if (!queryId) return;
    try {
      setDeletingId(queryId);
      await apiDeleteQuery(datasetId, queryId);
      setHistory((prev) => prev.filter((m) => (m.query?.id || m.id) !== queryId));
    } catch (err: any) {
      console.error("Failed to delete query:", err);
      alert(err.message || "Could not delete this message.");
    } finally {
      setDeletingId(null);
    }
  };

  const handleClearChat = async () => {
    if (history.length === 0 || clearingAll) return;
    if (!confirm(`Clear all chat messages for "${datasetName}"? This cannot be undone.`)) return;
    try {
      setClearingAll(true);
      await apiClearDatasetQueries(datasetId);
      setHistory([]);
    } catch (err: any) {
      console.error("Failed to clear chat:", err);
      alert(err.message || "Could not clear chat history.");
    } finally {
      setClearingAll(false);
    }
  };

  const handleSubmit = async (e?: React.FormEvent, customQuestion?: string) => {
    if (e) e.preventDefault();
    const q = (customQuestion || question).trim();
    if (!q || loading) return;

    const tempUserMsg = { id: "temp-" + Date.now(), question: q, isUser: true };
    setHistory((prev) => [...prev, tempUserMsg]);
    if (!customQuestion) setQuestion("");
    setLoading(true);

    const currentWorkflow: WorkflowState = {
      intent: "",
      executionPlan: [],
      agents: {
        supervisor_agent: { status: "running", message: "Understanding query and routing plan..." },
        sql_agent: { status: "waiting", message: "Waiting" },
        data_analyst_agent: { status: "waiting", message: "Waiting" },
        ml_agent: { status: "waiting", message: "Waiting" },
        visualization_agent: { status: "waiting", message: "Waiting" },
        rag_agent: { status: "waiting", message: "Waiting" },
        report_agent: { status: "waiting", message: "Waiting" },
      },
    };
    setWorkflowState(currentWorkflow);

    try {
      const token = localStorage.getItem("madac_token");
      const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

      const response = await fetch(`${API_BASE}/api/datasets/${datasetId}/query/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token || ""}`,
        },
        body: JSON.stringify({ question: q, session_id: sessionIdRef.current }),
      });

      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const errBody = await response.json();
          detail = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail || errBody);
        } catch {}
        throw new Error(`Failed to start workflow stream: ${detail}`);
      }

      const reader = response.body?.getReader();
      if (!reader) throw new Error("ReadableStream not supported by browser");

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const dataStr = line.slice(6).trim();
          if (!dataStr) continue;
          try {
            const event = JSON.parse(dataStr);
            const { agent, status, message, intent: eventIntent, execution_plan } = event;

            if (agent === "supervisor_agent" && status === "completed") {
              currentWorkflow.intent = eventIntent || "DATA_RETRIEVAL";
              currentWorkflow.executionPlan = execution_plan || [];
              const allAgents = [
                "sql_agent", "data_analyst_agent", "ml_agent",
                "visualization_agent", "visualization_validator", "chart_renderer",
                "rag_agent", "report_agent",
              ];
              allAgents.forEach((a) => {
                currentWorkflow.agents[a] = !execution_plan.includes(a)
                  ? { status: "skipped", message: "Not required for this query" }
                  : { status: "waiting", message: "Waiting" };
              });
            }

            if (currentWorkflow.agents[agent]) {
              currentWorkflow.agents[agent] = { status, message };
            }
            setWorkflowState({ ...currentWorkflow });

            if (status === "failed") {
              setHistory((prev) => [
                ...prev.filter((m) => m.id !== tempUserMsg.id),
                { id: "err-" + Date.now(), error: message || "The analysis workflow could not be completed.", question: q },
              ]);
              setWorkflowState(null);
            }

            if (event.result) {
              const res = event.result;
              const isChat = event.mode === "CHAT" || res.query?.intent === "CHAT" || res.report?.response_type === "CHAT";
              if (isChat) {
                res.mode = "CHAT";
                res.workflow = null;
              } else {
                res.workflow = { ...currentWorkflow };
              }
              setHistory((prev) => [...prev.filter((m) => m.id !== tempUserMsg.id), res]);
              setWorkflowState(null);
            }
          } catch (err) {
            console.error("Failed to parse event:", err);
          }
        }
      }
    } catch (err: any) {
      setHistory((prev) => [...prev, { id: "err-" + Date.now(), error: err.message || "Failed to process query", question: q }]);
      setWorkflowState(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex flex-col h-[calc(100vh-156px)] min-h-[520px]">
      {history.length > 0 && !fetchingHistory && (
        <div className="flex items-center justify-between gap-2 mb-2.5 px-1">
          <span className="text-xs text-slate-400">
            {history.length} {history.length === 1 ? "message" : "messages"}
          </span>
          <button
            type="button"
            onClick={handleClearChat}
            disabled={clearingAll || loading}
            aria-label="Clear all chat messages"
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-rose-500/25 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20 disabled:opacity-50 text-[11px] font-semibold transition-colors cursor-pointer"
          >
            {clearingAll ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />}
            <span>Clear Chat</span>
          </button>
        </div>
      )}

      <div className="flex-1 overflow-y-auto pr-2 flex flex-col gap-5 pb-4">
        {fetchingHistory ? (
          <div className="flex flex-col items-center justify-center py-20 gap-3 text-slate-400">
            <div className="spinner" />
            <span className="text-xs">Loading conversation history…</span>
          </div>
        ) : history.length === 0 ? (
          <div ref={emptyStateRef} className="glass-card my-auto px-6 py-10 sm:px-10 text-center flex flex-col items-center gap-5">
            <div className="welcome-stagger w-14 h-14 rounded-2xl bg-gradient-to-br from-indigo-500/20 to-cyan-500/20 border border-indigo-400/30 flex items-center justify-center glow">
              <Sparkles className="w-7 h-7 text-cyan-300" strokeWidth={1.75} aria-hidden="true" />
            </div>

            <div className="welcome-stagger space-y-2 max-w-lg">
              <h2 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
                Ask anything about <span className="gradient-text">{datasetName}</span>
              </h2>
              <p className="text-sm text-slate-400 leading-relaxed">
                Gemini routes each question across SQL, statistical analysis, 13 interactive Plotly visualizations, and report synthesis—grounded strictly in your real dataset.
              </p>
            </div>

            <div className="welcome-stagger w-full max-w-2xl grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-2">
              {SAMPLE_QUESTIONS.map((sq, i) => (
                <motion.button
                  key={i}
                  type="button"
                  whileHover={{ scale: 1.015, y: -1 }}
                  whileTap={{ scale: 0.985 }}
                  onClick={() => handleSubmit(undefined, sq)}
                  className="group flex items-center justify-between gap-2 px-4 py-3 rounded-xl border border-indigo-500/20 bg-slate-950/60 hover:bg-indigo-500/10 hover:border-indigo-400/40 text-left text-xs sm:text-[13px] font-medium text-slate-200 transition-colors cursor-pointer"
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <Sparkles className="w-3.5 h-3.5 text-cyan-400 shrink-0" aria-hidden="true" />
                    <span className="truncate">{sq}</span>
                  </span>
                  <ChevronRight className="w-3.5 h-3.5 text-slate-500 group-hover:text-cyan-300 group-hover:translate-x-0.5 transition-all shrink-0" aria-hidden="true" />
                </motion.button>
              ))}
            </div>
          </div>
        ) : (
          <AnimatePresence initial={false}>
            {history.map((item, idx) => {
              if (item.isUser) {
                return (
                  <motion.div
                    key={item.id || idx}
                    initial={{ opacity: 0, y: 10, scale: 0.98 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    transition={{ type: "spring", stiffness: 380, damping: 28 }}
                    className="self-end max-w-[82%]"
                  >
                    <div className="px-4 py-3 rounded-2xl rounded-br-sm bg-gradient-to-br from-indigo-500 via-blue-500 to-cyan-500 text-white text-sm font-medium shadow-[0_8px_24px_rgba(99,102,241,0.3)]">
                      {item.question}
                    </div>
                  </motion.div>
                );
              }

              if (item.error) {
                return (
                  <motion.div
                    key={item.id || idx}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="self-start max-w-[85%] rounded-2xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 flex items-start justify-between gap-3 text-rose-200 text-sm"
                  >
                    <div className="flex items-start gap-2.5 min-w-0">
                      <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>{item.error}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDeleteMessage(undefined, item.id)}
                      aria-label="Dismiss error message"
                      className="p-1 rounded-md text-rose-300/80 hover:text-white hover:bg-rose-500/20 transition-colors cursor-pointer shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </motion.div>
                );
              }

              const qInfo = item.query || {};
              const rInfo = item.report || {};
              const chartBaseUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
              const chartPaths = (rInfo.chart_paths || []).filter((path: string) => /\.(png|jpe?g|svg)$/i.test(path));
              const isChat = item.mode === "CHAT" || qInfo.intent === "CHAT" || rInfo.response_type === "CHAT" || rInfo.data_used?.response_type === "CHAT";

              return (
                <motion.div
                  key={qInfo.id || idx}
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.32, ease: [0.16, 1, 0.3, 1] }}
                  className="flex flex-col gap-3"
                >
                  <div className="self-end max-w-[82%]">
                    <div className="px-4 py-3 rounded-2xl rounded-br-sm bg-gradient-to-br from-indigo-500 via-blue-500 to-cyan-500 text-white text-sm font-medium shadow-[0_8px_24px_rgba(99,102,241,0.28)]">
                      {qInfo.question}
                    </div>
                  </div>

                  {isChat ? (
                    <div className="self-start max-w-[84%] flex items-start gap-2">
                      <div className="px-5 py-3.5 rounded-2xl rounded-bl-sm glass-card text-sm text-slate-100 leading-relaxed">
                        {rInfo.answer || "Hi! How can I help you explore this dataset today?"}
                      </div>
                      {qInfo.id && (
                        <button
                          type="button"
                          onClick={() => handleDeleteMessage(qInfo.id)}
                          disabled={deletingId === qInfo.id}
                          aria-label="Delete message"
                          title="Delete message"
                          className="p-1.5 rounded-lg text-slate-500 hover:text-rose-300 hover:bg-rose-500/10 transition-colors cursor-pointer shrink-0 mt-1"
                        >
                          {deletingId === qInfo.id ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />}
                        </button>
                      )}
                    </div>
                  ) : (
                    <div className="glass-card self-start w-full max-w-[96%] p-5 sm:p-6 flex flex-col gap-4">
                      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/5">
                        <AgentStatusBadge agents={rInfo.agents_used || []} />
                        <div className="flex items-center gap-1">
                          {rInfo.answer && <CopyButton text={String(rInfo.answer)} label="Copy answer" />}
                          {qInfo.id && (
                            <button
                              type="button"
                              onClick={() => handleDeleteMessage(qInfo.id)}
                              disabled={deletingId === qInfo.id}
                              aria-label="Delete this analysis"
                              title="Delete"
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium text-slate-400 hover:text-rose-300 hover:bg-rose-500/15 transition-colors cursor-pointer disabled:opacity-50"
                            >
                              {deletingId === qInfo.id ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />}
                              <span>Delete</span>
                            </button>
                          )}
                        </div>
                      </div>

                      {(() => {
                        const msgKey = String(qInfo.id || idx);
                        const isUnrelated = rInfo.response_type === "UNRELATED" || rInfo.answer?.toLowerCase().includes("not related to the currently loaded dataset");
                        const hasChart = Boolean(
                          chartPaths.length > 0 &&
                          rInfo.visualization_result?.visualization_available !== false
                        );
                        const isVisualization =
                          hasChart ||
                          (rInfo.response_type === "VISUALIZATION" &&
                            Boolean(rInfo.visualization_result?.visualization_available));
                        const isScalar =
                          !isVisualization &&
                          (rInfo.response_type === "SCALAR" ||
                            Boolean(rInfo.kpi) ||
                            (rInfo.data_used?.rows?.length === 1 &&
                              rInfo.data_used?.columns?.length === 1));
                        const hasTableData = Boolean(
                          rInfo.data_used?.rows && rInfo.data_used.rows.length > 0
                        );
                        const showChartTab = isVisualization;
                        const currentView = activeViews[msgKey] || (showChartTab ? "chart" : "table");
                        const supportingParams: string[] = Array.isArray(rInfo.explanation?.parameters_used)
                          ? rInfo.explanation.parameters_used
                          : [];

                        if (isUnrelated) {
                          return (
                            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 flex items-start gap-3">
                              <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
                              <div className="space-y-1">
                                <div className="text-sm font-bold text-amber-200">Question Not Related to Dataset</div>
                                <p className="text-sm text-amber-100/90 leading-relaxed">{rInfo.answer}</p>
                                <p className="text-xs text-amber-200/70">Try asking about the columns and records inside &quot;{datasetName}&quot;.</p>
                              </div>
                            </div>
                          );
                        }

                        if (isScalar) {
                          return (
                            <KpiCard
                              label={rInfo.kpi?.label || rInfo.data_used?.columns?.[0] || "Result"}
                              value={rInfo.kpi?.value ?? rInfo.data_used?.rows?.[0]?.[rInfo.data_used?.columns?.[0]] ?? rInfo.answer}
                              explanation={rInfo.explanation}
                              insights={rInfo.insights || []}
                            />
                          );
                        }

                        return (
                          <div className="flex flex-col gap-4">
                            <div className="text-[15px] leading-relaxed text-slate-100 font-medium">
                              {rInfo.answer || "Analysis complete."}
                            </div>

                            {supportingParams.length > 0 && !showChartTab && (
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-slate-400 mr-1">
                                  <SlidersHorizontal className="w-3 h-3 text-indigo-300" aria-hidden="true" />
                                  Attributes:
                                </span>
                                {supportingParams.map((p: string, pi: number) => (
                                  <span
                                    key={pi}
                                    className="px-2.5 py-0.5 rounded-md bg-indigo-500/10 border border-indigo-500/25 text-indigo-200 text-[11px] font-medium"
                                  >
                                    {p}
                                  </span>
                                ))}
                              </div>
                            )}

                            {showChartTab && hasTableData && (
                              <div className="inline-flex self-start p-1 rounded-xl bg-slate-950/80 border border-indigo-500/20">
                                {(["chart", "table"] as const).map((tab) => {
                                  const active = currentView === tab;
                                  return (
                                    <button
                                      key={tab}
                                      type="button"
                                      onClick={() => setActiveViews((prev) => ({ ...prev, [msgKey]: tab }))}
                                      className={`relative flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                                        active ? "text-white" : "text-slate-400 hover:text-slate-200"
                                      }`}
                                    >
                                      {active && (
                                        <motion.span
                                          layoutId={`view-pill-${msgKey}`}
                                          transition={{ type: "spring", stiffness: 460, damping: 32 }}
                                          className="absolute inset-0 rounded-lg bg-indigo-500/30 border border-indigo-400/40"
                                        />
                                      )}
                                      {tab === "chart" ? <BarChart3 className="w-3.5 h-3.5 relative z-10" aria-hidden="true" /> : <Table2 className="w-3.5 h-3.5 relative z-10" aria-hidden="true" />}
                                      <span className="relative z-10 capitalize">{tab} View</span>
                                    </button>
                                  );
                                })}
                              </div>
                            )}

                            {showChartTab && currentView === "chart" && (
                              <div className="flex flex-col gap-4">
                                {(hasChart ? chartPaths : [""]).map((path: string, chartIndex: number) => {
                                  const vizResult = rInfo.visualization_result || rInfo.data_used?.visualization;
                                  const params = rInfo.parameters || rInfo.data_used?.parameters || vizResult?.parameters;
                                  const explanation = vizResult?.explanation || rInfo.explanation;
                                  const chartJson = path ? rInfo.chart_json || rInfo.data_used?.chart_json : null;

                                  return (
                                    <PlotlyChart
                                      key={path || `dynamic-${msgKey}`}
                                      chartPath={path}
                                      chartIndex={chartIndex}
                                      chartJson={chartJson}
                                      parameters={params}
                                      explanation={explanation}
                                      baseUrl={chartBaseUrl}
                                      rows={rInfo.data_used?.rows || []}
                                      columns={rInfo.data_used?.columns || []}
                                      initialChartType={vizResult?.chart_type || rInfo.visualization?.chart_type || params?.chart_type}
                                    />
                                  );
                                })}
                              </div>
                            )}

                            {hasTableData && (currentView === "table" || !hasChart) && (
                              <InteractiveTable
                                columns={rInfo.data_used.columns || []}
                                rows={rInfo.data_used.rows || []}
                                totalRowCount={rInfo.data_used.row_count}
                                explanation={rInfo.explanation}
                                isChartViewAvailable={showChartTab}
                                isChartViewActive={currentView === "chart"}
                                onToggleView={() => setActiveViews((prev) => ({ ...prev, [msgKey]: "chart" }))}
                              />
                            )}

                            {rInfo.insights && rInfo.insights.length > 0 && !hasChart && (
                              <div className="rounded-xl border border-cyan-500/20 bg-cyan-500/5 px-4 py-3.5">
                                <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-cyan-300 mb-2">
                                  <Lightbulb className="w-3.5 h-3.5" aria-hidden="true" />
                                  <span>Key Insights</span>
                                </div>
                                <ul className="space-y-1.5 text-sm text-slate-200 list-disc pl-5 leading-relaxed">
                                  {rInfo.insights.map((ins: string, i: number) => <li key={i}>{ins}</li>)}
                                </ul>
                              </div>
                            )}
                          </div>
                        );
                      })()}

                      <div className="flex flex-col gap-2 pt-2 border-t border-white/5">
                        <AgentWorkflow state={item.workflow || getHistoricalWorkflowState(qInfo, rInfo)} defaultExpanded={false} />
                        {rInfo.data_used?.query && (
                          <details className="group rounded-xl border border-slate-800/80 bg-slate-950/60 overflow-hidden text-xs">
                            <summary className="flex items-center justify-between px-3.5 py-2 cursor-pointer text-slate-400 hover:text-slate-200 font-medium select-none">
                              <span className="flex items-center gap-2">
                                <Database className="w-3.5 h-3.5 text-cyan-400" aria-hidden="true" />
                                View Executed SQL Query
                              </span>
                              <ChevronRight className="w-3.5 h-3.5 transition-transform group-open:rotate-90" aria-hidden="true" />
                            </summary>
                            <div className="border-t border-slate-800/80 px-3.5 py-3 flex flex-col gap-2">
                              <div className="flex justify-end">
                                <CopyButton text={String(rInfo.data_used.query)} label="Copy SQL" />
                              </div>
                              <pre className="text-[12px] text-cyan-300 overflow-x-auto leading-relaxed">
                                {rInfo.data_used.query}
                              </pre>
                            </div>
                          </details>
                        )}
                      </div>
                    </div>
                  )}
                </motion.div>
              );
            })}
          </AnimatePresence>
        )}

        <AnimatePresence>
          {loading && workflowState && (
            <motion.div
              key="live-workflow"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              className="self-start w-full max-w-[96%]"
            >
              <AgentWorkflow state={workflowState} defaultExpanded={true} />
            </motion.div>
          )}
        </AnimatePresence>

        <div ref={messagesEndRef} />
      </div>

      <form onSubmit={(e) => handleSubmit(e)} className="mt-3 p-2 rounded-2xl glass-card flex items-center gap-2">
        <input
          type="text"
          className="flex-1 bg-transparent border-0 outline-none px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500"
          placeholder={`Ask Gemini anything about ${datasetName}…`}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={loading}
        />
        <motion.button
          type="submit"
          whileHover={{ scale: 1.02 }}
          whileTap={{ scale: 0.96 }}
          className="btn-primary !py-2.5 !px-5 !rounded-xl shrink-0"
          disabled={!question.trim() || loading}
        >
          {loading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
              <span>Analyzing</span>
            </>
          ) : (
            <>
              <Send className="w-4 h-4" aria-hidden="true" />
              <span>Ask AI</span>
            </>
          )}
        </motion.button>
      </form>
    </div>
  );
}
