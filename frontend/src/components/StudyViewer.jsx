import React, { useState } from "react";
import { Eye, Flame, ScanLine, SlidersHorizontal } from "lucide-react";

const VIEW_MODES = [
  { id: "original", label: "Original Study", icon: Eye },
  { id: "gradcam", label: "Grad-CAM Heatmap", icon: Flame },
  { id: "segmentation", label: "Mask R-CNN ROI", icon: ScanLine },
];

export default function StudyViewer({ analysis }) {
  const [viewMode, setViewMode] = useState("gradcam");
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);

  if (!analysis) {
    return (
      <div className="flex h-96 items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-900/60 text-slate-400">
        Select a sample study or upload a DICOM / PNG / JPEG scan to begin diagnostic analysis.
      </div>
    );
  }

  const activeB64 =
    viewMode === "original"
      ? analysis.preview_png_b64
      : viewMode === "gradcam"
        ? analysis.gradcam_overlay_png_b64
        : analysis.segmentation_overlay_png_b64;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          {VIEW_MODES.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setViewMode(id)}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                viewMode === id
                  ? "bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/50"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </div>
        <span className="rounded-md bg-slate-800 px-2.5 py-1 font-mono text-xs text-slate-300">
          Token: {analysis.study_token}
        </span>
      </div>

      <div className="relative flex items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-black p-3">
        <img
          src={`data:image/png;base64,${activeB64}`}
          alt={`${analysis.modality} ${viewMode}`}
          className="max-h-[420px] w-auto rounded object-contain transition"
          style={{ filter: `brightness(${brightness}%) contrast(${contrast}%)` }}
        />
        {viewMode === "gradcam" && analysis.peak_activation_xy && (
          <div className="absolute bottom-3 left-3 rounded bg-slate-950/85 px-2.5 py-1 text-xs text-amber-300 ring-1 ring-amber-500/30">
            Grad-CAM Peak Activation: ({analysis.peak_activation_xy[0]},{" "}
            {analysis.peak_activation_xy[1]})
          </div>
        )}
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3 border-t border-slate-800 pt-3 sm:grid-cols-2">
        <label className="flex items-center gap-2 text-xs text-slate-400">
          <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
          Window Level ({brightness}%)
          <input
            type="range"
            min="60"
            max="160"
            value={brightness}
            onChange={(e) => setBrightness(Number(e.target.value))}
            className="w-full accent-cyan-400"
          />
        </label>
        <label className="flex items-center gap-2 text-xs text-slate-400">
          <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
          Contrast ({contrast}%)
          <input
            type="range"
            min="60"
            max="180"
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
            className="w-full accent-cyan-400"
          />
        </label>
      </div>

      {analysis.segmentation_findings?.length > 0 && (
        <div className="mt-3 rounded-lg bg-slate-950/70 p-3">
          <p className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-cyan-400">
            Mask R-CNN Localized Abnormal Regions
          </p>
          <div className="space-y-1.5">
            {analysis.segmentation_findings.map((f, idx) => (
              <div
                key={idx}
                className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300"
              >
                <span className="font-medium text-white">{f.label}</span>
                <span>Confidence: {(f.confidence * 100).toFixed(1)}%</span>
                <span>Area: {f.area_percent}% FOV</span>
                <span className="font-mono text-slate-400">
                  BBox: [{f.bbox_norm.join(", ")}]
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
