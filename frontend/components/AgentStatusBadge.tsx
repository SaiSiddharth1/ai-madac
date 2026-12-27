"use client";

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
} from "lucide-react";

interface AgentStatusBadgeProps {
  agents: string[];
}

const AGENT_CONFIG: Record<string, { label: string; Icon: any; color: string; bg: string; border: string }> = {
  supervisor_agent: { label: "Supervisor", Icon: BrainCircuit, color: "#a5b4fc", bg: "rgba(99,102,241,0.12)", border: "rgba(99,102,241,0.3)" },
  sql_agent: { label: "SQL Engine", Icon: Database, color: "#67e8f9", bg: "rgba(6,182,212,0.12)", border: "rgba(6,182,212,0.3)" },
  data_analyst_agent: { label: "Analyst", Icon: TrendingUp, color: "#6ee7b7", bg: "rgba(16,185,129,0.12)", border: "rgba(16,185,129,0.3)" },
  ml_agent: { label: "ML Agent", Icon: Cpu, color: "#f9a8d4", bg: "rgba(236,72,153,0.12)", border: "rgba(236,72,153,0.3)" },
  visualization_agent: { label: "Visualizer", Icon: BarChart3, color: "#fcd34d", bg: "rgba(245,158,11,0.12)", border: "rgba(245,158,11,0.3)" },
  visualization_validator: { label: "Validator", Icon: ShieldCheck, color: "#86efac", bg: "rgba(34,197,94,0.1)", border: "rgba(34,197,94,0.28)" },
  chart_renderer: { label: "Plotly", Icon: Palette, color: "#c4b5fd", bg: "rgba(139,92,246,0.12)", border: "rgba(139,92,246,0.3)" },
  rag_agent: { label: "RAG", Icon: BookOpen, color: "#f0abfc", bg: "rgba(217,70,239,0.12)", border: "rgba(217,70,239,0.3)" },
  report_agent: { label: "Gemini Report", Icon: FileText, color: "#93c5fd", bg: "rgba(59,130,246,0.12)", border: "rgba(59,130,246,0.3)" },
};

export default function AgentStatusBadge({ agents }: AgentStatusBadgeProps) {
  if (!agents || agents.length === 0) return null;

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {agents.map((agentKey) => {
        const cfg = AGENT_CONFIG[agentKey] || {
          label: agentKey.replace(/_/g, " "),
          Icon: Cpu,
          color: "#cbd5e1",
          bg: "rgba(148,163,184,0.1)",
          border: "rgba(148,163,184,0.25)",
        };
        const Icon = cfg.Icon;

        return (
          <span
            key={agentKey}
            style={{ color: cfg.color, background: cfg.bg, borderColor: cfg.border }}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[11px] font-medium tracking-wide"
          >
            <Icon className="w-3 h-3" strokeWidth={1.9} aria-hidden="true" />
            <span>{cfg.label}</span>
          </span>
        );
      })}
    </div>
  );
}
