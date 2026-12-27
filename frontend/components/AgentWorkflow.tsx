"use client";

import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  BrainCircuit,
  Database,
  TrendingUp,
  Cpu,
  BarChart3,
  ShieldCheck,
  Palette,
  BookOpen,
  FileText,
  CheckCircle2,
  XCircle,
  Loader2,
  Clock,
  ChevronDown,
  Workflow,
  MinusCircle,
} from "lucide-react";

export interface AgentState {
  status: "waiting" | "running" | "completed" | "failed" | "skipped";
  message: string;
}

export interface WorkflowState {
  intent: string;
  executionPlan: string[];
  agents: Record<string, AgentState>;
}

interface AgentWorkflowProps {
  state: WorkflowState;
  defaultExpanded?: boolean;
}

const AGENT_META: Record<string, { name: string; Icon: any; accent: string }> = {
  supervisor_agent: { name: "Supervisor", Icon: BrainCircuit, accent: "text-indigo-400" },
  sql_agent: { name: "SQL Engine", Icon: Database, accent: "text-cyan-400" },
  data_analyst_agent: { name: "Data Analyst", Icon: TrendingUp, accent: "text-emerald-400" },
  ml_agent: { name: "ML Agent", Icon: Cpu, accent: "text-pink-400" },
  visualization_agent: { name: "Visualizer", Icon: BarChart3, accent: "text-amber-400" },
  visualization_validator: { name: "Validator", Icon: ShieldCheck, accent: "text-emerald-400" },
  chart_renderer: { name: "Chart Renderer", Icon: Palette, accent: "text-violet-400" },
  rag_agent: { name: "RAG Context", Icon: BookOpen, accent: "text-fuchsia-400" },
  report_agent: { name: "Report Synthesis", Icon: FileText, accent: "text-sky-400" },
};

function StatusIcon({ status }: { status: AgentState["status"] }) {
  if (status === "running") return <Loader2 className="w-3.5 h-3.5 text-indigo-400 animate-spin" aria-hidden="true" />;
  if (status === "completed") return <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />;
  if (status === "failed") return <XCircle className="w-3.5 h-3.5 text-rose-400" aria-hidden="true" />;
  if (status === "skipped") return <MinusCircle className="w-3.5 h-3.5 text-slate-500" aria-hidden="true" />;
  return <Clock className="w-3.5 h-3.5 text-slate-500" aria-hidden="true" />;
}

export default function AgentWorkflow({ state, defaultExpanded = false }: AgentWorkflowProps) {
  const { intent, executionPlan, agents } = state;
  const [expanded, setExpanded] = useState(defaultExpanded);

  const activeSteps = ["supervisor_agent", ...executionPlan.filter((a) => a !== "supervisor_agent")];
  const uniqueSteps = Array.from(new Set(activeSteps)).filter((id) => AGENT_META[id]);
  const isRunning = uniqueSteps.some((id) => agents[id]?.status === "running");
  const completedCount = uniqueSteps.filter((id) => agents[id]?.status === "completed").length;

  return (
    <div className="rounded-xl border border-indigo-500/20 bg-slate-950/60 overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-center justify-between gap-3 px-3.5 py-2.5 text-left hover:bg-indigo-500/5 transition-colors cursor-pointer"
        aria-expanded={expanded}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          {isRunning ? (
            <Loader2 className="w-4 h-4 text-cyan-400 animate-spin shrink-0" aria-hidden="true" />
          ) : (
            <Workflow className="w-4 h-4 text-indigo-400 shrink-0" aria-hidden="true" />
          )}
          <span className="text-xs font-semibold text-slate-200 truncate">
            {isRunning ? "Running Multi-Agent Pipeline…" : `Pipeline Trace (${completedCount}/${uniqueSteps.length} steps)`}
          </span>
          {intent && (
            <span className="hidden sm:inline-flex px-2 py-0.5 rounded-md bg-indigo-500/15 border border-indigo-500/25 text-[10px] font-bold uppercase tracking-wider text-indigo-300">
              {intent}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <div className="hidden md:flex items-center gap-1">
            {uniqueSteps.map((id) => {
              const st = agents[id]?.status || "waiting";
              const dotColor =
                st === "completed"
                  ? "bg-emerald-400"
                  : st === "running"
                  ? "bg-cyan-400 animate-pulse"
                  : st === "failed"
                  ? "bg-rose-400"
                  : "bg-slate-600";
              return <span key={id} className={`w-1.5 h-1.5 rounded-full ${dotColor}`} title={AGENT_META[id]?.name} />;
            })}
          </div>
          <ChevronDown
            className={`w-4 h-4 text-slate-400 transition-transform duration-200 ${expanded ? "rotate-180" : ""}`}
            aria-hidden="true"
          />
        </div>
      </button>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            key="workflow-details"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.25, ease: [0.16, 1, 0.3, 1] }}
            className="overflow-hidden border-t border-indigo-500/15"
          >
            <div className="p-3 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
              {uniqueSteps.map((agentId, index) => {
                const meta = AGENT_META[agentId];
                const Icon = meta.Icon;
                const agentState = agents[agentId] || { status: "waiting", message: "Waiting" };
                const statusStyles =
                  agentState.status === "running"
                    ? "border-cyan-500/40 bg-cyan-500/5"
                    : agentState.status === "completed"
                    ? "border-emerald-500/25 bg-emerald-500/5"
                    : agentState.status === "failed"
                    ? "border-rose-500/40 bg-rose-500/5"
                    : "border-slate-800/80 bg-slate-900/40 opacity-75";

                return (
                  <motion.div
                    key={agentId}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: index * 0.04, duration: 0.2 }}
                    className={`rounded-lg border p-2.5 flex flex-col gap-1 ${statusStyles}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <Icon className={`w-3.5 h-3.5 ${meta.accent} shrink-0`} strokeWidth={1.8} aria-hidden="true" />
                        <span className="text-xs font-semibold text-slate-200 truncate">{meta.name}</span>
                      </div>
                      <StatusIcon status={agentState.status} />
                    </div>
                    <p className="text-[11px] text-slate-400 leading-snug line-clamp-2">
                      {agentState.message}
                    </p>
                  </motion.div>
                );
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
