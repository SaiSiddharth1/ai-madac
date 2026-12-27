"use client";

import { motion } from "framer-motion";
import { Target, Lightbulb, SlidersHorizontal, Sparkles } from "lucide-react";

interface KpiCardProps {
  label: string;
  value: string | number;
  explanation?: {
    what_this_shows?: string;
    parameters_used?: string[];
    key_insights?: string[];
  } | null;
  insights?: string[];
}

export default function KpiCard({
  label,
  value,
  explanation,
  insights = [],
}: KpiCardProps) {
  const whatThisShows = explanation?.what_this_shows;
  const params = explanation?.parameters_used || [];
  const allInsights =
    explanation?.key_insights && explanation.key_insights.length > 0
      ? explanation.key_insights
      : insights;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10, scale: 0.99 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ type: "spring", stiffness: 360, damping: 28 }}
      className="rounded-2xl border border-indigo-500/30 bg-gradient-to-br from-indigo-950/60 via-slate-950/90 to-cyan-950/35 shadow-[0_12px_40px_rgba(0,0,0,0.4)] overflow-hidden"
    >
      <div className="px-6 py-5 border-b border-white/5 flex flex-col gap-2">
        <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-[0.1em] text-indigo-300">
          <Target className="w-4 h-4 text-cyan-400" strokeWidth={2} aria-hidden="true" />
          <span>{label}</span>
        </div>
        <div className="text-4xl sm:text-5xl font-extrabold tracking-tight gradient-text leading-tight">
          {String(value)}
        </div>
      </div>

      <div className="px-6 py-4 flex flex-col gap-4">
        {whatThisShows && (
          <div className="flex items-start gap-2.5">
            <Lightbulb className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" strokeWidth={1.8} aria-hidden="true" />
            <p className="text-sm text-slate-200 leading-relaxed">{whatThisShows}</p>
          </div>
        )}

        {params.length > 0 && (
          <div className="flex flex-col gap-2">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Parameters Used</span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {params.map((p, idx) => (
                <span
                  key={idx}
                  className="px-2.5 py-1 rounded-lg bg-indigo-500/10 border border-indigo-500/25 text-indigo-200 text-xs font-medium"
                >
                  {p}
                </span>
              ))}
            </div>
          </div>
        )}

        {allInsights.length > 0 && (
          <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 px-4 py-3">
            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-emerald-300 mb-2">
              <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Key Insights</span>
            </div>
            <ul className="space-y-1.5 text-xs sm:text-sm text-emerald-100/90 leading-relaxed list-disc pl-4">
              {allInsights.map((ins, idx) => (
                <li key={idx}>{ins}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </motion.div>
  );
}
