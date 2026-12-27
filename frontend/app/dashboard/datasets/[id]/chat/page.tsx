"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, MessageSquareText, Database, Rows3, Columns3 } from "lucide-react";
import { apiGetDataset } from "@/lib/api";
import ChatInterface from "@/components/ChatInterface";
import type { Dataset } from "@/types";

export default function ChatPage() {
  const params = useParams();
  const datasetId = params.id as string;
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadDataset();
  }, [datasetId]);

  const loadDataset = async () => {
    try {
      const data = await apiGetDataset(datasetId);
      setDataset(data);
    } catch (err) {
      console.error("Failed to load dataset:", err);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex justify-center items-center py-24">
        <div className="spinner" />
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto animate-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
        <div className="flex items-center gap-3 min-w-0">
          <Link
            href={`/dashboard/datasets/${datasetId}`}
            aria-label="Back to dataset details"
            className="btn-ghost !p-2 shrink-0"
          >
            <ArrowLeft className="w-4 h-4" aria-hidden="true" />
          </Link>
          <div className="min-w-0">
            <h1 className="text-xl font-bold text-white flex items-center gap-2 tracking-tight">
              <MessageSquareText className="w-5 h-5 text-cyan-400 shrink-0" strokeWidth={1.9} aria-hidden="true" />
              <span>AI Analyst Copilot</span>
            </h1>
            <div className="flex flex-wrap items-center gap-2 mt-1 text-xs text-slate-400">
              <span className="inline-flex items-center gap-1 text-indigo-300 font-medium">
                <Database className="w-3.5 h-3.5" aria-hidden="true" />
                {dataset?.name || "Dataset"}
              </span>
              {dataset && (
                <>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-white/5 border border-white/10">
                    <Rows3 className="w-3 h-3 text-cyan-400" aria-hidden="true" />
                    {dataset.row_count.toLocaleString()} rows
                  </span>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-white/5 border border-white/10">
                    <Columns3 className="w-3 h-3 text-indigo-400" aria-hidden="true" />
                    {dataset.column_count} cols
                  </span>
                </>
              )}
            </div>
          </div>
        </div>
      </div>

      <ChatInterface datasetId={datasetId} datasetName={dataset?.name || "Dataset"} />
    </div>
  );
}
