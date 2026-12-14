import React from "react";
import { Bot, CheckCircle2, Sparkles } from "lucide-react";

export default function AgentTracePanel({ analysis }) {
  if (!analysis) return null;

  const vlm = analysis.vlm_assessment || {};

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-violet-400" />
            <h3 className="text-sm font-semibold text-white">
              Zero-Shot VLM Correlation ({vlm.model_name || "gemini-2.5-flash"})
            </h3>
          </div>
          <span className="rounded-full bg-violet-500/15 px-2.5 py-0.5 text-xs text-violet-300">
            {vlm.mode}
          </span>
        </div>
        <p className="text-xs leading-relaxed text-slate-300">{vlm.clinical_rationale}</p>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div className="mb-3 flex items-center gap-2">
          <Bot className="h-4 w-4 text-cyan-400" />
          <h3 className="text-sm font-semibold text-white">
            MedXpert-CAD Multi-Agent Execution Trace
          </h3>
        </div>
        <div className="space-y-2">
          {(analysis.agent_trace || []).map((step, i) => (
            <div
              key={i}
              className="flex items-start justify-between gap-3 rounded-lg border border-slate-800/80 bg-slate-950/70 p-2.5"
            >
              <div className="flex items-start gap-2">
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                <div>
                  <p className="text-xs font-semibold text-slate-200">{step.agent_name}</p>
                  <p className="text-xs text-slate-400">{step.summary}</p>
                </div>
              </div>
              <span className="shrink-0 font-mono text-[11px] text-slate-500">
                {step.duration_ms} ms
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
