"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  BarChart3,
  BarChartHorizontal,
  Layers,
  TrendingUp,
  AreaChart,
  PieChart,
  CircleDot,
  BarChart2,
  ScatterChart,
  BoxSelect,
  Grid3X3,
  Gauge,
  Zap,
  Image as ImageIcon,
  SlidersHorizontal,
  Lightbulb,
} from "lucide-react";

declare global {
  interface Window {
    Plotly?: any;
  }
}

let plotlyLoadPromise: Promise<void> | null = null;
function ensurePlotlyLoaded(): Promise<void> {
  if (typeof window === "undefined") return Promise.resolve();
  if (window.Plotly) return Promise.resolve();
  if (plotlyLoadPromise) return plotlyLoadPromise;

  plotlyLoadPromise = new Promise((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>('script[data-plotly-cdn="true"]');
    if (existing) {
      existing.addEventListener("load", () => resolve());
      existing.addEventListener("error", () => reject(new Error("Plotly load failed")));
      return;
    }
    const script = document.createElement("script");
    script.src = "https://cdn.plot.ly/plotly-2.35.2.min.js";
    script.async = true;
    script.dataset.plotlyCdn = "true";
    script.onload = () => resolve();
    script.onerror = () => {
      plotlyLoadPromise = null;
      reject(new Error("Plotly load failed"));
    };
    document.head.appendChild(script);
  });
  return plotlyLoadPromise;
}

export type ChartKind =
  | "clustered_column"
  | "clustered_bar"
  | "stacked_column"
  | "stacked_bar"
  | "line"
  | "area"
  | "pie"
  | "donut"
  | "histogram"
  | "scatter"
  | "box"
  | "heatmap"
  | "kpi_card";

export const ALL_CHART_TYPES: { id: ChartKind; label: string; Icon: any }[] = [
  { id: "clustered_column", label: "Clustered Column", Icon: BarChart3 },
  { id: "clustered_bar", label: "Clustered Bar", Icon: BarChartHorizontal },
  { id: "stacked_column", label: "Stacked Column", Icon: Layers },
  { id: "stacked_bar", label: "Stacked Bar", Icon: Layers },
  { id: "line", label: "Line", Icon: TrendingUp },
  { id: "area", label: "Area", Icon: AreaChart },
  { id: "pie", label: "Pie", Icon: PieChart },
  { id: "donut", label: "Donut", Icon: CircleDot },
  { id: "histogram", label: "Histogram", Icon: BarChart2 },
  { id: "scatter", label: "Scatter", Icon: ScatterChart },
  { id: "box", label: "Box Plot", Icon: BoxSelect },
  { id: "heatmap", label: "Heatmap", Icon: Grid3X3 },
  { id: "kpi_card", label: "KPI Card", Icon: Gauge },
];

const PALETTE = [
  "#6366F1", "#06B6D4", "#8B5CF6", "#10B981", "#F59E0B",
  "#EC4899", "#3B82F6", "#14B8A6", "#EF4444", "#84CC16",
];

interface PlotlyChartProps {
  chartPath: string;
  chartIndex?: number;
  chartJson?: Record<string, any> | null;
  parameters?: Record<string, any> | null;
  explanation?: any;
  baseUrl: string;
  rows?: Record<string, any>[];
  columns?: string[];
  initialChartType?: string | null;
}

function decodeBdata(obj: any): any {
  if (Array.isArray(obj)) return obj.map(decodeBdata);
  if (obj && typeof obj === "object") {
    if (typeof obj.bdata === "string" && typeof obj.dtype === "string") {
      try {
        const binary = atob(obj.bdata);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
        const dv = new DataView(bytes.buffer);
        const out: number[] = [];
        const dt = obj.dtype;
        if (dt === "i1") { for (let i = 0; i < bytes.length; i++) out.push(dv.getInt8(i)); return out; }
        if (dt === "u1") { for (let i = 0; i < bytes.length; i++) out.push(dv.getUint8(i)); return out; }
        if (dt === "i2") { for (let i = 0; i < bytes.length; i += 2) out.push(dv.getInt16(i, true)); return out; }
        if (dt === "i4") { for (let i = 0; i < bytes.length; i += 4) out.push(dv.getInt32(i, true)); return out; }
        if (dt === "f4") { for (let i = 0; i < bytes.length; i += 4) out.push(dv.getFloat32(i, true)); return out; }
        if (dt === "f8") { for (let i = 0; i < bytes.length; i += 8) out.push(dv.getFloat64(i, true)); return out; }
      } catch {
        return [];
      }
    }
    const copy: Record<string, any> = {};
    for (const [k, v] of Object.entries(obj)) copy[k] = decodeBdata(v);
    return copy;
  }
  return obj;
}

function normalizeInitialType(raw?: string | null, parameters?: Record<string, any> | null): ChartKind {
  const s = String(raw || parameters?.chart_type || "").toLowerCase().replace(/\s+/g, "_");
  if (s.includes("stacked") && s.includes("column")) return "stacked_column";
  if (s.includes("stacked") && s.includes("bar")) return "stacked_bar";
  if (s.includes("clustered") && s.includes("bar")) return "clustered_bar";
  if (s.includes("horizontal")) return "clustered_bar";
  if (s.includes("clustered") && s.includes("column")) return "clustered_column";
  if (s.includes("donut") || s.includes("doughnut")) return "donut";
  if (s.includes("pie")) return "pie";
  if (s.includes("area")) return "area";
  if (s.includes("line")) return "line";
  if (s.includes("histogram")) return "histogram";
  if (s.includes("scatter")) return "scatter";
  if (s.includes("box")) return "box";
  if (s.includes("heatmap") || s.includes("heat_map")) return "heatmap";
  if (s.includes("kpi") || s.includes("card")) return "kpi_card";
  return "clustered_column";
}

function buildDynamicFigure(
  kind: ChartKind,
  rows: Record<string, any>[],
  columns: string[],
  title: string
): { data: any[]; layout: Record<string, any> } {
  const numericCols = columns.filter((c) => {
    const sample = rows.map((r) => r[c]).filter((v) => v !== null && v !== undefined && v !== "");
    return sample.length > 0 && sample.every((v) => !isNaN(Number(v)));
  });
  const catCols = columns.filter((c) => !numericCols.includes(c));
  const xCol = catCols[0] || columns[0];
  const yCols = numericCols.length > 0 ? numericCols : columns.filter((c) => c !== xCol);
  const yCol = yCols[0] || columns[1] || columns[0];

  const xVals = rows.map((r) => r[xCol]);
  const yVals = rows.map((r) => Number(r[yCol] ?? 0));

  const baseLayout: Record<string, any> = {
    title: { text: title, font: { size: 15, color: "#f8fafc", family: "Inter, sans-serif" } },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, sans-serif", color: "#e2e8f0", size: 12 },
    margin: { l: 24, r: 32, t: 58, b: 28 },
    hovermode: "closest",
    xaxis: { automargin: true, gridcolor: "rgba(99,102,241,0.12)", zerolinecolor: "rgba(148,163,184,0.2)", tickfont: { color: "#94a3b8" } },
    yaxis: { automargin: true, gridcolor: "rgba(99,102,241,0.12)", zerolinecolor: "rgba(148,163,184,0.2)", tickfont: { color: "#94a3b8" } },
  };

  const makeSeriesTraces = (orientation: "v" | "h", barmode: "group" | "stack") => {
    const traces = (yCols.length >= 2 ? yCols : [yCol]).map((mc, i) => {
      const vals = rows.map((r) => Number(r[mc] ?? 0));
      return {
        type: "bar",
        name: mc.replace(/_/g, " "),
        orientation,
        x: orientation === "h" ? vals : xVals,
        y: orientation === "h" ? xVals : vals,
        marker: {
          color: yCols.length >= 2 ? PALETTE[i % PALETTE.length] : xVals.map((_, idx) => PALETTE[idx % PALETTE.length]),
        },
      };
    });
    return {
      data: traces,
      layout: {
        ...baseLayout,
        barmode,
        showlegend: yCols.length >= 2,
        yaxis: orientation === "h" ? { ...baseLayout.yaxis, autorange: "reversed" } : baseLayout.yaxis,
      },
    };
  };

  switch (kind) {
    case "clustered_column": return makeSeriesTraces("v", "group");
    case "clustered_bar": return makeSeriesTraces("h", "group");
    case "stacked_column": return makeSeriesTraces("v", "stack");
    case "stacked_bar": return makeSeriesTraces("h", "stack");
    case "line":
      return {
        data: (yCols.length >= 2 ? yCols : [yCol]).map((mc, i) => ({
          type: "scatter",
          mode: "lines+markers",
          name: mc.replace(/_/g, " "),
          x: xVals,
          y: rows.map((r) => Number(r[mc] ?? 0)),
          line: { width: 2.8, color: PALETTE[i % PALETTE.length], shape: "spline" },
          marker: { size: 7, color: PALETTE[i % PALETTE.length] },
        })),
        layout: { ...baseLayout, showlegend: yCols.length >= 2 },
      };
    case "area":
      return {
        data: (yCols.length >= 2 ? yCols : [yCol]).map((mc, i) => ({
          type: "scatter",
          mode: "lines+markers",
          fill: i === 0 ? "tozeroy" : "tonexty",
          name: mc.replace(/_/g, " "),
          x: xVals,
          y: rows.map((r) => Number(r[mc] ?? 0)),
          line: { width: 2.5, color: PALETTE[i % PALETTE.length], shape: "spline" },
          marker: { size: 5, color: PALETTE[i % PALETTE.length] },
        })),
        layout: { ...baseLayout, showlegend: yCols.length >= 2 },
      };
    case "pie":
    case "donut":
      return {
        data: [{
          type: "pie",
          labels: xVals,
          values: yVals,
          hole: kind === "donut" ? 0.48 : 0,
          textinfo: "percent+label",
          textposition: "inside",
          marker: { colors: PALETTE, line: { color: "#090c1c", width: 2 } },
        }],
        layout: { ...baseLayout, showlegend: true },
      };
    case "histogram":
      return {
        data: [{
          type: "histogram",
          x: yVals,
          name: yCol,
          marker: { color: "#6366F1", line: { color: "#090c1c", width: 1 } },
        }],
        layout: { ...baseLayout, bargap: 0.08, xaxis: { ...baseLayout.xaxis, title: yCol.replace(/_/g, " ") }, yaxis: { ...baseLayout.yaxis, title: "Count" } },
      };
    case "scatter": {
      const sx = numericCols.length >= 2 ? numericCols[0] : xCol;
      const sy = numericCols.length >= 2 ? numericCols[1] : yCol;
      return {
        data: [{
          type: "scatter",
          mode: "markers",
          x: rows.map((r) => r[sx]),
          y: rows.map((r) => Number(r[sy] ?? 0)),
          marker: { size: 10, color: "#06B6D4", opacity: 0.85, line: { color: "#0f172a", width: 1 } },
          name: sy,
        }],
        layout: { ...baseLayout, xaxis: { ...baseLayout.xaxis, title: sx.replace(/_/g, " ") }, yaxis: { ...baseLayout.yaxis, title: sy.replace(/_/g, " ") } },
      };
    }
    case "box":
      return {
        data: (yCols.length >= 1 ? yCols : [yCol]).map((mc, i) => ({
          type: "box",
          name: mc.replace(/_/g, " "),
          y: rows.map((r) => Number(r[mc] ?? 0)),
          marker: { color: PALETTE[i % PALETTE.length] },
          boxmean: true,
        })),
        layout: { ...baseLayout, showlegend: yCols.length >= 2 },
      };
    case "heatmap": {
      const zMatrix = rows.map((r) => (yCols.length >= 1 ? yCols : [yCol]).map((mc) => Number(r[mc] ?? 0)));
      return {
        data: [{
          type: "heatmap",
          z: zMatrix,
          x: (yCols.length >= 1 ? yCols : [yCol]).map((c) => c.replace(/_/g, " ")),
          y: xVals.map(String),
          colorscale: "Viridis",
          hoverongaps: false,
        }],
        layout: { ...baseLayout },
      };
    }
    case "kpi_card": {
      const total = yVals.reduce((acc, v) => acc + (isNaN(v) ? 0 : v), 0);
      const val = rows.length === 1 ? yVals[0] : total;
      return {
        data: [{
          type: "indicator",
          mode: "number",
          value: val,
          title: { text: `<span style="font-size:14px;color:#94a3b8">${yCol.replace(/_/g, " ").toUpperCase()} (${rows.length === 1 ? "Value" : "Total"})</span>` },
          number: { font: { size: 62, color: "#22d3ee", family: "Inter, sans-serif" }, valueformat: Number.isInteger(val) ? ",.0f" : ",.2f" },
        }],
        layout: { ...baseLayout, height: 280 },
      };
    }
  }
}

export default function PlotlyChart({
  chartPath,
  chartIndex = 0,
  chartJson,
  parameters,
  explanation,
  baseUrl,
  rows,
  columns,
  initialChartType,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [viewMode, setViewMode] = useState<"interactive" | "static">("interactive");
  const [loading, setLoading] = useState<boolean>(true);
  const [figureData, setFigureData] = useState<any>(chartJson || null);

  const detectedType = useMemo(
    () => normalizeInitialType(initialChartType, parameters),
    [initialChartType, parameters]
  );
  const [selectedType, setSelectedType] = useState<ChartKind>(detectedType);
  const [userSwitched, setUserSwitched] = useState(false);

  const imageSrc = chartPath ? `${baseUrl}${chartPath}` : "";
  const jsonSrc = chartPath ? `${baseUrl}${chartPath.replace(/\.png$/i, ".json")}` : "";
  const hasRows = Boolean(rows && rows.length > 0 && columns && columns.length > 0);
  const hasStaticArtifact = Boolean(chartPath);
  const titleText =
    figureData?.layout?.title?.text ||
    explanation?.what_this_shows ||
    `Visualization ${chartIndex + 1}`;

  useEffect(() => {
    let isMounted = true;
    if (chartJson) {
      setFigureData(chartJson);
      setLoading(false);
      return;
    }
    if (!jsonSrc) {
      setUserSwitched(true);
      setLoading(false);
      return;
    }
    const fetchJson = async () => {
      try {
        setLoading(true);
        const res = await fetch(jsonSrc);
        if (!res.ok) throw new Error(`Failed to load chart JSON: ${res.statusText}`);
        const data = await res.json();
        if (isMounted) setFigureData(data);
      } catch {
        if (isMounted) setViewMode("static");
      } finally {
        if (isMounted) setLoading(false);
      }
    };
    fetchJson();
    return () => { isMounted = false; };
  }, [jsonSrc, chartJson]);

  const activeFigure = useMemo(() => {
    if (userSwitched && hasRows && rows && columns) {
      return buildDynamicFigure(selectedType, rows, columns, titleText);
    }
    return figureData;
  }, [userSwitched, selectedType, hasRows, rows, columns, titleText, figureData]);

  useEffect(() => {
    if (viewMode !== "interactive" || !containerRef.current || !activeFigure) return;
    let cancelled = false;

    const renderChart = async () => {
      try {
        await ensurePlotlyLoaded();
        if (cancelled || !window.Plotly || !containerRef.current) return;
        const layout = {
          ...activeFigure.layout,
          autosize: true,
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(0,0,0,0)",
          font: { family: "Inter, sans-serif", color: "#e2e8f0" },
          margin: { l: 42, r: 28, t: 62, b: 68 },
          legend: {
            ...(activeFigure.layout?.legend || {}),
            orientation: "h",
            y: -0.24,
            x: 0.5,
            xanchor: "center",
            yanchor: "top",
          },
          xaxis: { ...(activeFigure.layout?.xaxis || {}), automargin: true },
          yaxis: { ...(activeFigure.layout?.yaxis || {}), automargin: true },
        };
        const config = {
          responsive: true,
          displayModeBar: true,
          displaylogo: false,
          modeBarButtonsToRemove: ["sendDataToCloud"],
          toImageButtonOptions: {
            format: "png",
            filename: `ai_madac_${selectedType}_${chartIndex + 1}`,
            height: 600,
            width: 960,
            scale: 2,
          },
        };
        const decodedData = decodeBdata(activeFigure.data || []);
        window.Plotly.newPlot(containerRef.current, decodedData, layout, config);
      } catch (e) {
        console.error("Plotly render error:", e);
        if (!cancelled) setViewMode("static");
      }
    };

    renderChart();
    const handleResize = () => {
      if (window.Plotly && containerRef.current) window.Plotly.Plots.resize(containerRef.current);
    };
    window.addEventListener("resize", handleResize);
    return () => {
      cancelled = true;
      window.removeEventListener("resize", handleResize);
      if (window.Plotly && containerRef.current) {
        try { window.Plotly.purge(containerRef.current); } catch {}
      }
    };
  }, [viewMode, activeFigure, selectedType, chartIndex]);

  const whatThisShows = typeof explanation === "object" && explanation !== null ? explanation.what_this_shows : null;
  const parametersUsed = typeof explanation === "object" && explanation !== null ? explanation.parameters_used : [];
  const keyInsights = typeof explanation === "object" && explanation !== null ? explanation.key_insights : [];

  return (
    <div className="rounded-2xl border border-indigo-500/25 bg-[#090d20]/90 overflow-hidden shadow-[0_12px_36px_rgba(0,0,0,0.35)]">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-white/5 bg-slate-950/60">
        <div className="flex items-center gap-2 text-xs sm:text-sm font-bold text-cyan-300 min-w-0">
          <BarChart3 className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span className="truncate">{titleText}</span>
        </div>

        <div className="flex items-center gap-1.5">
          {(hasStaticArtifact ? (["interactive", "static"] as const) : (["interactive"] as const)).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setViewMode(m)}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition-colors cursor-pointer ${
                viewMode === m
                  ? "bg-indigo-500/30 border border-indigo-400/40 text-white"
                  : "bg-white/5 border border-transparent text-slate-400 hover:text-slate-200"
              }`}
            >
              {m === "interactive" ? <Zap className="w-3 h-3 text-cyan-300" aria-hidden="true" /> : <ImageIcon className="w-3 h-3" aria-hidden="true" />}
              <span className="capitalize">{m}</span>
            </button>
          ))}
        </div>
      </div>

      {hasRows && (
        <div className="px-3 py-2 border-b border-white/5 bg-slate-950/40 flex items-center gap-1.5 overflow-x-auto">
          {ALL_CHART_TYPES.map((ct) => {
            const Icon = ct.Icon;
            const active = selectedType === ct.id;
            return (
              <button
                key={ct.id}
                type="button"
                onClick={() => {
                  setSelectedType(ct.id);
                  setUserSwitched(true);
                  setViewMode("interactive");
                }}
                className={`relative inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  active ? "text-white" : "text-slate-400 hover:text-slate-200 hover:bg-white/5"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId={`chart-kind-pill-${chartIndex}-${chartPath}`}
                    transition={{ type: "spring", stiffness: 450, damping: 32 }}
                    className="absolute inset-0 rounded-lg bg-gradient-to-r from-indigo-500/35 to-cyan-500/25 border border-indigo-400/40"
                  />
                )}
                <Icon className={`w-3.5 h-3.5 relative z-10 ${active ? "text-cyan-300" : ""}`} aria-hidden="true" />
                <span className="relative z-10">{ct.label}</span>
              </button>
            );
          })}
        </div>
      )}

      <div className="relative min-h-[360px] flex items-center justify-center p-2 bg-[#0b1024]">
        {loading && !activeFigure ? (
          <div className="spinner" />
        ) : viewMode === "interactive" ? (
          <div ref={containerRef} className="w-full min-h-[350px]" />
        ) : (
          <img src={imageSrc} alt={titleText} className="max-w-full rounded-xl object-contain" />
        )}
      </div>

      {(whatThisShows || (Array.isArray(parametersUsed) && parametersUsed.length > 0) || (Array.isArray(keyInsights) && keyInsights.length > 0)) && (
        <div className="px-4 py-3 border-t border-white/5 bg-slate-950/50 flex flex-col gap-2.5 text-xs">
          {Array.isArray(parametersUsed) && parametersUsed.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="inline-flex items-center gap-1 text-slate-400 font-semibold mr-1">
                <SlidersHorizontal className="w-3 h-3" aria-hidden="true" />
                Parameters:
              </span>
              {parametersUsed.map((p: string, idx: number) => (
                <span key={idx} className="px-2 py-0.5 rounded-md bg-indigo-500/10 border border-indigo-500/20 text-indigo-200 text-[11px]">
                  {p}
                </span>
              ))}
            </div>
          )}

          {Array.isArray(keyInsights) && keyInsights.length > 0 && (
            <div className="flex items-start gap-2 text-slate-300">
              <Lightbulb className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
              <ul className="space-y-0.5 list-disc pl-4">
                {keyInsights.map((ins: string, i: number) => (
                  <li key={i}>{ins}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
