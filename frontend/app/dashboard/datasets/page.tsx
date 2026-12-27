"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import {
  FileSpreadsheet,
  FileText,
  UploadCloud,
  Trash2,
  MessageSquareText,
  ArrowUpRight,
  Rows3,
  Columns3,
  Calendar,
} from "lucide-react";
import { apiGetDatasets, apiDeleteDataset } from "@/lib/api";
import type { Dataset } from "@/types";

export default function DatasetsPage() {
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

  const handleDelete = async (id: string, name: string) => {
    if (!confirm(`Delete dataset "${name}"? This cannot be undone.`)) return;
    try {
      await apiDeleteDataset(id);
      setDatasets((prev) => prev.filter((d) => d.id !== id));
    } catch (err: any) {
      alert(err.message);
    }
  };

  return (
    <div className="max-w-5xl mx-auto animate-fade-in flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold text-white tracking-tight">Datasets</h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Manage and analyze your uploaded CSV and Excel files
          </p>
        </div>
        <Link href="/dashboard/datasets/upload" className="btn-primary !text-sm">
          <UploadCloud className="w-4 h-4" aria-hidden="true" />
          Upload New
        </Link>
      </div>

      {loading ? (
        <div className="flex justify-center py-20">
          <div className="spinner" />
        </div>
      ) : datasets.length === 0 ? (
        <div className="glass-card py-16 px-6 text-center flex flex-col items-center gap-4">
          <div className="w-16 h-16 rounded-2xl bg-indigo-500/15 border border-indigo-500/25 flex items-center justify-center">
            <UploadCloud className="w-8 h-8 text-cyan-300" aria-hidden="true" />
          </div>
          <div className="space-y-1">
            <h3 className="text-lg font-bold text-white">No datasets uploaded</h3>
            <p className="text-sm text-slate-400">Upload a CSV or XLSX file to get started</p>
          </div>
          <Link href="/dashboard/datasets/upload" className="btn-primary">
            <UploadCloud className="w-4 h-4" aria-hidden="true" />
            Upload Dataset
          </Link>
        </div>
      ) : (
        <div className="flex flex-col gap-3">
          {datasets.map((ds, i) => {
            const Icon = ds.file_type === "csv" ? FileText : FileSpreadsheet;
            return (
              <motion.div
                key={ds.id}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.05, duration: 0.25 }}
                className="glass-card p-5 flex flex-wrap items-center justify-between gap-4"
              >
                <Link
                  href={`/dashboard/datasets/${ds.id}`}
                  className="flex items-center gap-4 flex-1 min-w-0 group"
                >
                  <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-indigo-500/20 to-cyan-500/15 border border-indigo-500/25 flex items-center justify-center shrink-0">
                    <Icon className="w-5 h-5 text-cyan-300" strokeWidth={1.8} aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <div className="font-bold text-white group-hover:text-cyan-300 transition-colors truncate">
                      {ds.name}
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400 mt-1">
                      <span className="inline-flex items-center gap-1">
                        <Rows3 className="w-3.5 h-3.5 text-cyan-400" aria-hidden="true" />
                        {ds.row_count.toLocaleString()} rows
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Columns3 className="w-3.5 h-3.5 text-indigo-400" aria-hidden="true" />
                        {ds.column_count} columns
                      </span>
                      <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-semibold uppercase text-[10px]">
                        {ds.file_type}
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Calendar className="w-3 h-3" aria-hidden="true" />
                        {new Date(ds.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  </div>
                </Link>

                <div className="flex items-center gap-2 shrink-0">
                  <Link
                    href={`/dashboard/datasets/${ds.id}/chat`}
                    className="btn-primary !py-2 !px-3.5 !text-xs !rounded-lg"
                  >
                    <MessageSquareText className="w-3.5 h-3.5" aria-hidden="true" />
                    Ask AI
                  </Link>
                  <Link
                    href={`/dashboard/datasets/${ds.id}`}
                    className="btn-ghost !py-2 !px-3 !text-xs !rounded-lg"
                  >
                    View
                    <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </Link>
                  <button
                    type="button"
                    onClick={() => handleDelete(ds.id, ds.name)}
                    aria-label={`Delete ${ds.name}`}
                    className="p-2 rounded-lg border border-rose-500/25 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20 transition-colors cursor-pointer"
                  >
                    <Trash2 className="w-4 h-4" aria-hidden="true" />
                  </button>
                </div>
              </motion.div>
            );
          })}
        </div>
      )}
    </div>
  );
}
