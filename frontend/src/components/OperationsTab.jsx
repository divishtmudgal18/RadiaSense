import React, { useEffect, useState } from "react";
import { Activity, Award, RefreshCw, ShieldCheck } from "lucide-react";
import { fetchAuditLogs, fetchBatchTriage, fetchBenchmarks } from "../api/client.js";

const PRIORITY_BADGE = {
  STAT: "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40",
  URGENT: "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40",
  ROUTINE: "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40",
};

export default function OperationsTab({ backbone }) {
  const [triage, setTriage] = useState(null);
  const [audit, setAudit] = useState(null);
  const [benchmarks, setBenchmarks] = useState(null);
  const [loading, setLoading] = useState(false);

  const loadAll = async () => {
    setLoading(true);
    try {
      const [triageRes, auditRes, benchRes] = await Promise.all([
        fetchBatchTriage(backbone),
        fetchAuditLogs(25),
        fetchBenchmarks(),
      ]);
      setTriage(triageRes);
      setAudit(auditRes);
      setBenchmarks(benchRes);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, [backbone]);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-white">
            Hospital Network Operations, Benchmarks & HIPAA Audit Trail
          </h2>
          <p className="text-xs text-slate-400">
            15 Imaging Centers · 2,000+ Chest X-Rays & 500+ MRIs Daily Workflow Simulation
          </p>
        </div>
        <button
          onClick={loadAll}
          disabled={loading}
          className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {benchmarks && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="mb-3 flex items-center gap-2">
            <Award className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">
              Performance Target Compliance Scorecard
            </h3>
          </div>
          <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="rounded-lg bg-slate-950 p-3">
              <p className="text-xs text-slate-400">Report Generation BLEU-4</p>
              <p className="text-xl font-bold text-emerald-400">
                {benchmarks.scorecard.bleu4_score}{" "}
                <span className="text-xs font-normal text-slate-400">
                  (Target &gt; {benchmarks.scorecard.bleu4_target})
                </span>
              </p>
            </div>
            <div className="rounded-lg bg-slate-950 p-3">
              <p className="text-xs text-slate-400">Mask R-CNN Dice Coefficient</p>
              <p className="text-xl font-bold text-emerald-400">
                {(benchmarks.scorecard.dice_score * 100).toFixed(1)}%{" "}
                <span className="text-xs font-normal text-slate-400">
                  (Target &gt; 95%)
                </span>
              </p>
            </div>
            <div className="rounded-lg bg-slate-950 p-3">
              <p className="text-xs text-slate-400">CNN/ViT Validation Accuracy</p>
              <p className="text-xl font-bold text-cyan-400">
                {(benchmarks.scorecard.classification_val_accuracy * 100).toFixed(1)}%{" "}
                <span className="text-xs font-normal text-slate-400">(Target 85–90%+)</span>
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3">Stage</th>
                  <th className="py-2 pr-3">Architecture</th>
                  <th className="py-2 pr-3">Capability</th>
                  <th className="py-2">Target</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.models.map((m, idx) => (
                  <tr key={idx} className="border-b border-slate-800/50">
                    <td className="py-2 pr-3 font-medium text-white">{m.stage}</td>
                    <td className="py-2 pr-3">{m.architecture}</td>
                    <td className="py-2 pr-3">{m.task}</td>
                    <td className="py-2 text-cyan-300">{m.target}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {triage && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-rose-400" />
              <h3 className="text-sm font-semibold text-white">
                Automated Radiology Triage Worklist
              </h3>
            </div>
            <div className="flex gap-2 text-xs">
              <span className="rounded bg-rose-500/15 px-2 py-0.5 text-rose-300">
                STAT: {triage.stat_count}
              </span>
              <span className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-300">
                URGENT: {triage.urgent_count}
              </span>
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                ROUTINE: {triage.routine_count}
              </span>
            </div>
          </div>
          <div className="space-y-2">
            {triage.worklist.map((item) => (
              <div
                key={item.study_token}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-950/70 p-2.5 text-xs"
              >
                <div>
                  <span className="font-semibold text-white">{item.title}</span>
                  <p className="text-slate-400">
                    {item.imaging_center} · {item.modality} · {item.impression}
                  </p>
                </div>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-semibold ${
                    PRIORITY_BADGE[item.triage_priority] || ""
                  }`}
                >
                  {item.triage_priority} ({(item.abnormality_score * 100).toFixed(0)}%)
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {audit && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-white">
                HIPAA Tamper-Evident Audit Chain
              </h3>
            </div>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${
                audit.chain_valid
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "bg-rose-500/20 text-rose-300"
              }`}
            >
              {audit.chain_valid ? "SHA-256 Chain Verified" : "Integrity Alert"} ({audit.total_records})
            </span>
          </div>
          <div className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
            {audit.events.map((evt) => (
              <div
                key={evt.event_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-300"
              >
                <span>
                  [{evt.timestamp_utc.slice(0, 19)}] {evt.modality} · {evt.study_token}
                </span>
                <span className="text-cyan-400">{evt.findings_summary}</span>
                <span className="text-slate-500">hash:{evt.entry_hash.slice(0, 12)}…</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
