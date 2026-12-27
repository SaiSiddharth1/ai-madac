"use client";

import { useState, useRef } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { UploadCloud, CheckCircle2, AlertCircle, Loader2, Sparkles } from "lucide-react";
import { apiUploadDataset } from "@/lib/api";

export default function UploadDatasetPage() {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") setDragActive(true);
    if (e.type === "dragleave") setDragActive(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) validateAndSetFile(dropped);
  };

  const validateAndSetFile = (f: File) => {
    const ext = f.name.split(".").pop()?.toLowerCase();
    if (ext !== "csv" && ext !== "xlsx") {
      setError("Only CSV and XLSX files are supported");
      return;
    }
    if (f.size > 50 * 1024 * 1024) {
      setError("File exceeds 50MB limit");
      return;
    }
    setError("");
    setFile(f);
    if (!name) setName(f.name.replace(/\.[^/.]+$/, ""));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;

    setLoading(true);
    setError("");

    try {
      const result = await apiUploadDataset(file, name);
      router.push(`/dashboard/datasets/${result.dataset.id}`);
    } catch (err: any) {
      setError(err.message || "Upload failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-2xl mx-auto animate-fade-in flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-extrabold text-white tracking-tight">Upload Dataset</h1>
        <p className="text-sm text-slate-400 mt-1">
          Upload a CSV or Excel file to profile and chat with your data using Gemini
        </p>
      </div>

      <form onSubmit={handleSubmit} className="glass-card p-6 sm:p-8 flex flex-col gap-5">
        {error && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 flex items-center gap-2 text-rose-200 text-sm">
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" aria-hidden="true" />
            <span>{error}</span>
          </div>
        )}

        <motion.div
          animate={{ scale: dragActive ? 1.015 : 1 }}
          transition={{ type: "spring", stiffness: 400, damping: 25 }}
          onDragEnter={handleDrag}
          onDragOver={handleDrag}
          onDragLeave={handleDrag}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`rounded-2xl border-2 border-dashed p-12 text-center cursor-pointer transition-colors ${
            file
              ? "border-emerald-500/50 bg-emerald-500/5"
              : dragActive
              ? "border-cyan-400 bg-cyan-500/10"
              : "border-indigo-500/30 bg-slate-950/50 hover:border-indigo-400/60 hover:bg-indigo-500/5"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.xlsx"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) validateAndSetFile(f);
            }}
          />

          {file ? (
            <div className="flex flex-col items-center gap-2">
              <CheckCircle2 className="w-11 h-11 text-emerald-400" strokeWidth={1.75} aria-hidden="true" />
              <div className="font-bold text-white text-base">{file.name}</div>
              <div className="text-xs text-slate-400">
                {(file.size / 1024).toFixed(1)} KB • Click to replace
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center gap-2">
              <div className="w-14 h-14 rounded-2xl bg-indigo-500/15 border border-indigo-500/25 flex items-center justify-center mb-1">
                <UploadCloud className="w-7 h-7 text-cyan-300" strokeWidth={1.75} aria-hidden="true" />
              </div>
              <div className="font-semibold text-white">
                Drop your file here or click to browse
              </div>
              <div className="text-xs text-slate-400">
                Supports CSV and XLSX • Max 50MB
              </div>
            </div>
          )}
        </motion.div>

        <div className="flex flex-col gap-1.5">
          <label htmlFor="dataset-name" className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Dataset Name
          </label>
          <input
            id="dataset-name"
            type="text"
            className="input-field"
            placeholder="e.g., Customer Insights Q4 2026"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </div>

        <motion.button
          type="submit"
          whileTap={{ scale: 0.98 }}
          className="btn-primary w-full !py-3"
          disabled={!file || loading}
        >
          {loading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
              <span>Uploading & Profiling…</span>
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4" aria-hidden="true" />
              <span>Upload & Analyze</span>
            </>
          )}
        </motion.button>
      </form>
    </div>
  );
}
