import React, { useEffect, useState } from "react";
import { Brain, Cpu, LayoutDashboard, Stethoscope, Upload } from "lucide-react";
import { analyzeSample, analyzeUpload, fetchHealth, fetchSamples } from "./api/client.js";
import AgentTracePanel from "./components/AgentTracePanel.jsx";
import OperationsTab from "./components/OperationsTab.jsx";
import ReportPanel from "./components/ReportPanel.jsx";
import StudyViewer from "./components/StudyViewer.jsx";

export default function App() {
  const [activeTab, setActiveTab] = useState("workstation");
  const [samples, setSamples] = useState([]);
  const [selectedSampleId, setSelectedSampleId] = useState("");
  const [backbone, setBackbone] = useState("resnet50");
  const [modalityHint, setModalityHint] = useState("AUTO");
  const [enableVlm, setEnableVlm] = useState(true);
  const [analysis, setAnalysis] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => {});
    fetchSamples()
      .then((res) => {
        const list = res.samples || [];
        setSamples(list);
        if (list.length > 0) {
          setSelectedSampleId(list[0].sample_id);
          runSample(list[0].sample_id, "resnet50", true);
        }
      })
      .catch((err) => setError(`Backend unreachable: ${err.message}`));
  }, []);

  const runSample = async (sampleId, chosenBackbone = backbone, vlmFlag = enableVlm) => {
    setLoading(true);
    setError("");
    setSelectedSampleId(sampleId);
    try {
      const res = await analyzeSample(sampleId, {
        backbone: chosenBackbone,
        enableVlm: vlmFlag,
      });
      setAnalysis(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError("");
    setSelectedSampleId("");
    try {
      const res = await analyzeUpload({
        file,
        backbone,
        modalityHint,
        enableVlm,
      });
      setAnalysis(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const sortedProbs = analysis
    ? Object.entries(analysis.probabilities || {}).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Navigation */}
      <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-cyan-500/20 text-cyan-400 ring-1 ring-cyan-500/40">
              <Brain className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">
                RadiaSense <span className="font-normal text-cyan-400">MedXpert-CAD</span>
              </h1>
              <p className="text-xs text-slate-400">
                Explainable Diagnostic Assistant · Chest X-Ray & Brain MRI
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setActiveTab("workstation")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                activeTab === "workstation"
                  ? "bg-cyan-600 text-white"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              <Stethoscope className="h-3.5 w-3.5" />
              Diagnostic Workstation
            </button>
            <button
              onClick={() => setActiveTab("operations")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                activeTab === "operations"
                  ? "bg-cyan-600 text-white"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              <LayoutDashboard className="h-3.5 w-3.5" />
              Triage & Compliance
            </button>
            {health && (
              <span className="hidden rounded-full bg-emerald-500/15 px-2.5 py-1 text-[11px] text-emerald-300 sm:inline-block">
                API Online · PHI Scrubbing ON
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-5">
        {error && (
          <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            {error}
          </div>
        )}

        {activeTab === "operations" ? (
          <OperationsTab backbone={backbone} />
        ) : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left Sidebar: Upload, Controls & Sample Studies */}
            <aside className="space-y-4 lg:col-span-3">
              <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-400">
                  <Cpu className="h-3.5 w-3.5" />
                  Model & Inference Controls
                </h2>

                <div className="space-y-3 text-xs">
                  <div>
                    <label className="mb-1 block text-slate-400">Vision Backbone</label>
                    <select
                      value={backbone}
                      onChange={(e) => {
                        const next = e.target.value;
                        setBackbone(next);
                        if (selectedSampleId) runSample(selectedSampleId, next, enableVlm);
                      }}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
                    >
                      <option value="resnet50">ResNet-50 (Transfer Learning)</option>
                      <option value="vgg16">VGG-16 (CNN Baseline)</option>
                      <option value="vit">Vision Transformer (ViT-B/16)</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-slate-400">Modality Override</label>
                    <select
                      value={modalityHint}
                      onChange={(e) => setModalityHint(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
                    >
                      <option value="AUTO">Auto-Detect (DICOM / Filename)</option>
                      <option value="XRAY">Chest X-Ray</option>
                      <option value="MRI">Brain MRI</option>
                    </select>
                  </div>

                  <label className="flex items-center justify-between rounded-lg bg-slate-950 p-2.5">
                    <span className="text-slate-300">Gemini 2.5 Flash VLM</span>
                    <input
                      type="checkbox"
                      checked={enableVlm}
                      onChange={(e) => setEnableVlm(e.target.checked)}
                      className="h-4 w-4 accent-cyan-500"
                    />
                  </label>

                  <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-cyan-500/50 bg-cyan-500/10 px-3 py-2.5 font-medium text-cyan-300 transition hover:bg-cyan-500/20">
                    <Upload className="h-4 w-4" />
                    Upload DICOM / PNG / JPG
                    <input
                      type="file"
                      accept=".dcm,.png,.jpg,.jpeg"
                      onChange={handleFileUpload}
                      className="hidden"
                    />
                  </label>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                <h2 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Built-In Clinical Phantoms
                </h2>
                <div className="space-y-2">
                  {samples.map((s) => (
                    <button
                      key={s.sample_id}
                      onClick={() => runSample(s.sample_id)}
                      className={`flex w-full items-center gap-2.5 rounded-lg border p-2 text-left transition ${
                        selectedSampleId === s.sample_id
                          ? "border-cyan-500/60 bg-cyan-500/10"
                          : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                      }`}
                    >
                      <img
                        src={`data:image/png;base64,${s.preview_png_b64}`}
                        alt={s.title}
                        className="h-10 w-10 rounded object-cover"
                      />
                      <div className="min-w-0">
                        <p className="truncate text-xs font-medium text-white">
                          {s.primary_pathology}
                        </p>
                        <p className="truncate text-[11px] text-slate-400">{s.modality}</p>
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            </aside>

            {/* Center & Right Diagnostic Area */}
            <section className="space-y-5 lg:col-span-9">
              {loading && (
                <div className="rounded-lg bg-cyan-500/10 px-3 py-2 text-xs text-cyan-300">
                  Running MedXpert-CAD 6-agent diagnostic pipeline…
                </div>
              )}

              <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
                <div className="xl:col-span-7">
                  <StudyViewer analysis={analysis} />
                </div>

                {/* Multi-label Probabilities */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 xl:col-span-5">
                  {analysis ? (
                    <>
                      <div className="mb-3 flex items-center justify-between">
                        <h3 className="text-sm font-semibold text-white">
                          Multi-Label Pathology Scores
                        </h3>
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                            analysis.triage_priority === "STAT"
                              ? "bg-rose-500/20 text-rose-300"
                              : analysis.triage_priority === "URGENT"
                                ? "bg-amber-500/20 text-amber-300"
                                : "bg-emerald-500/20 text-emerald-300"
                          }`}
                        >
                          {analysis.triage_priority}
                        </span>
                      </div>
                      <div className="space-y-2">
                        {sortedProbs.slice(0, 8).map(([label, prob]) => {
                          const pct = Math.round(prob * 100);
                          const isFlagged = analysis.flagged_pathologies.includes(label);
                          return (
                            <div key={label} className="text-xs">
                              <div className="mb-0.5 flex justify-between">
                                <span
                                  className={
                                    isFlagged ? "font-semibold text-rose-300" : "text-slate-300"
                                  }
                                >
                                  {label}
                                </span>
                                <span className="font-mono text-slate-400">{pct}%</span>
                              </div>
                              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                                <div
                                  className={`h-full rounded-full ${
                                    isFlagged ? "bg-rose-500" : "bg-cyan-500"
                                  }`}
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </>
                  ) : (
                    <p className="text-xs text-slate-400">Awaiting study analysis…</p>
                  )}
                </div>
              </div>

              <ReportPanel analysis={analysis} />
              <AgentTracePanel analysis={analysis} />
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
