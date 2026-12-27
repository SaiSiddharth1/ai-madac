"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import {
  FolderKanban,
  MessageSquareText,
  Cpu,
  FileBarChart2,
  UploadCloud,
  ArrowUpRight,
  Sparkles,
  Rows3,
  Columns3,
  Calendar,
} from "lucide-react";
import { apiGetDatasets } from "@/lib/api";
import type { Dataset } from "@/types";

export default function DashboardPage() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadDatasets();
  }, []);

  const loadDatasets = async () => {
    try {
      const data = await apiGetDatasets();
      setDatasets(data.datasets);
    } catch (err) {
      console.error("Failed to load datasets:", err);
    } finally {
      setLoading(false);
    }
  };

  const stats = [
    { label: "Datasets", value: datasets.length, Icon: FolderKanban, tint: "text-indigo-300", bg: "bg-indigo-500/15", border: "border-indigo-500/25" },
    { label: "Queries Ready", value: "Live", Icon: MessageSquareText, tint: "text-cyan-300", bg: "bg-cyan-500/15", border: "border-cyan-500/25" },
    { label: "AI Engine", value: "Gemini 2.5", Icon: Cpu, tint: "text-emerald-300", bg: "bg-emerald-500/15", border: "border-emerald-500/25" },
    { label: "Visualizations", value: "13 Types", Icon: FileBarChart2, tint: "text-amber-300", bg: "bg-amber-500/15", border: "border-amber-500/25" },
  ];

  return (
    <div className="max-w-6xl mx-auto flex flex-col gap-8">
      <div className="dash-hero flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-indigo-500/25 bg-indigo-500/10 text-[11px] font-semibold text-indigo-300 uppercase tracking-wider">
            <Sparkles className="w-3 h-3 text-cyan-300" aria-hidden="true" />
            Multi-Agent Workspace
          </div>
          <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white">
            Analytics <span className="gradient-text">Command Center</span>
          </h1>
          <p className="text-sm text-slate-400 max-w-xl">
            Upload CSV or Excel datasets and explore them using natural language backed by SQL validation, 13 interactive Plotly visualizations, and Gemini insights.
          </p>
        </div>

        <Link href="/dashboard/datasets/upload" className="btn-primary">
          <UploadCloud className="w-4 h-4" aria-hidden="true" />
          Upload Dataset
        </Link>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {stats.map((s) => {
          const Icon = s.Icon;
          return (
            <motion.div
              key={s.label}
              whileHover={{ y: -2 }}
              className="dash-stat glass-card p-5 flex items-center gap-4"
            >
              <div className={`w-12 h-12 rounded-xl border ${s.bg} ${s.border} flex items-center justify-center shrink-0`}>
                <Icon className={`w-5 h-5 ${s.tint}`} strokeWidth={1.8} aria-hidden="true" />
              </div>
              <div>
                <div className="text-2xl font-extrabold text-white tracking-tight leading-tight">
                  {s.value}
                </div>
                <div className="text-xs font-medium text-slate-400 mt-0.5">{s.label}</div>
              </div>
            </motion.div>
          );
        })}
      </div>

      <section className="dash-section flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-white">Your Datasets</h2>
          <Link href="/dashboard/datasets" className="text-xs font-semibold text-indigo-300 hover:text-cyan-300 inline-flex items-center gap-1 transition-colors">
            View all
            <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
          </Link>
        </div>

        {loading ? (
          <div className="flex justify-center py-16">
            <div className="spinner" />
          </div>
        ) : datasets.length === 0 ? (
          <div className="glass-card py-16 px-6 text-center flex flex-col items-center gap-4">
            <div className="w-16 h-16 rounded-2xl bg-indigo-500/15 border border-indigo-500/25 flex items-center justify-center">
              <UploadCloud className="w-8 h-8 text-cyan-300" strokeWidth={1.6} aria-hidden="true" />
            </div>
            <div className="space-y-1">
              <h3 className="text-lg font-bold text-white">No datasets yet</h3>
              <p className="text-sm text-slate-400">
                Upload your first CSV or Excel file to start asking questions
              </p>
            </div>
            <Link href="/dashboard/datasets/upload" className="btn-primary mt-1">
              <UploadCloud className="w-4 h-4" aria-hidden="true" />
              Upload Dataset
            </Link>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {datasets.map((ds) => (
              <motion.div
                key={ds.id}
                whileHover={{ y: -3, scale: 1.01 }}
                whileTap={{ scale: 0.99 }}
                transition={{ type: "spring", stiffness: 400, damping: 26 }}
                className="glass-card p-5 flex flex-col gap-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="px-2.5 py-1 rounded-md bg-indigo-500/15 border border-indigo-500/25 text-[10px] font-bold uppercase tracking-wider text-indigo-300">
                    {ds.file_type}
                  </span>
                  <span className="text-[11px] text-slate-400 inline-flex items-center gap-1">
                    <Calendar className="w-3 h-3" aria-hidden="true" />
                    {new Date(ds.created_at).toLocaleDateString()}
                  </span>
                </div>

                <div className="space-y-1.5">
                  <h3 className="text-base font-bold text-white truncate">{ds.name}</h3>
                  <div className="flex items-center gap-3 text-xs text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <Rows3 className="w-3.5 h-3.5 text-cyan-400" aria-hidden="true" />
                      {ds.row_count.toLocaleString()} rows
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Columns3 className="w-3.5 h-3.5 text-indigo-400" aria-hidden="true" />
                      {ds.column_count} cols
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-2 pt-2 border-t border-white/5">
                  <Link
                    href={`/dashboard/datasets/${ds.id}/chat`}
                    className="btn-primary flex-1 !py-2 !text-xs !rounded-lg"
                  >
                    <MessageSquareText className="w-3.5 h-3.5" aria-hidden="true" />
                    Ask AI
                  </Link>
                  <Link
                    href={`/dashboard/datasets/${ds.id}`}
                    className="btn-ghost !py-2 !text-xs !rounded-lg"
                  >
                    Inspect
                    <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </Link>
                </div>
              </motion.div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
