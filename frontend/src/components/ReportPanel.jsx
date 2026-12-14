import React, { useEffect, useState } from "react";
import { Check, Copy, Download, FileText, ShieldAlert } from "lucide-react";

export default function ReportPanel({ analysis }) {
  const [editedText, setEditedText] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (analysis?.report?.full_text) {
      setEditedText(analysis.report.full_text);
    }
  }, [analysis]);

  if (!analysis) return null;

  const copyReport = async () => {
    await navigator.clipboard.writeText(editedText);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const downloadMarkdown = () => {
    const content = `# RadiaSense Clinical Decision Support Report\n\n- **Study Token:** ${analysis.study_token}\n- **Modality:** ${analysis.modality}\n- **Triage Priority:** ${analysis.triage_priority}\n- **Backbone:** ${analysis.backbone}\n- **Audit Event ID:** ${analysis.audit_event_id}\n\n\`\`\`text\n${editedText}\n\`\`\`\n\n> ${analysis.report.disclaimer}\n`;
    const blob = new Blob([content], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${analysis.study_token}_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileText className="h-4 w-4 text-cyan-400" />
          <h3 className="text-sm font-semibold text-white">
            Structured Radiology Report (AIMR-MediTell + BioWordVec)
          </h3>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={copyReport}
            className="flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "Copied" : "Copy"}
          </button>
          <button
            onClick={downloadMarkdown}
            className="flex items-center gap-1 rounded-lg bg-cyan-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-cyan-500"
          >
            <Download className="h-3.5 w-3.5" />
            Export .md
          </button>
        </div>
      </div>

      <textarea
        value={editedText}
        onChange={(e) => setEditedText(e.target.value)}
        rows={9}
        className="w-full rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs leading-relaxed text-slate-200 focus:border-cyan-500 focus:outline-none"
      />

      {analysis.observed_bleu4 !== undefined && (
        <div className="mt-2 flex items-center justify-between text-xs text-slate-400">
          <span>Generator: {analysis.report.generator_architecture}</span>
          <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
            Sample BLEU-4 Alignment: {analysis.observed_bleu4}
          </span>
        </div>
      )}

      <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-200">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
        <span>{analysis.report.disclaimer}</span>
      </div>
    </div>
  );
}
