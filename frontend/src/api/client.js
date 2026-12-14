const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function parseJsonOrThrow(res) {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return parseJsonOrThrow(res);
}

export async function fetchSamples() {
  const res = await fetch(`${API_BASE}/api/v1/samples`);
  return parseJsonOrThrow(res);
}

export async function analyzeSample(sampleId, { backbone, enableVlm }) {
  const params = new URLSearchParams({
    backbone,
    enable_vlm: String(enableVlm),
  });
  const res = await fetch(`${API_BASE}/api/v1/analyze-sample/${sampleId}?${params}`, {
    method: "POST",
  });
  return parseJsonOrThrow(res);
}

export async function analyzeUpload({ file, backbone, modalityHint, enableVlm }) {
  const form = new FormData();
  form.append("file", file);
  form.append("backbone", backbone);
  if (modalityHint && modalityHint !== "AUTO") {
    form.append("modality_hint", modalityHint);
  }
  form.append("enable_vlm", String(enableVlm));
  const res = await fetch(`${API_BASE}/api/v1/analyze`, {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow(res);
}

export async function fetchBatchTriage(backbone = "resnet50") {
  const res = await fetch(`${API_BASE}/api/v1/batch-triage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ backbone }),
  });
  return parseJsonOrThrow(res);
}

export async function fetchAuditLogs(limit = 30) {
  const res = await fetch(`${API_BASE}/api/v1/audit-logs?limit=${limit}`);
  return parseJsonOrThrow(res);
}

export async function fetchBenchmarks() {
  const res = await fetch(`${API_BASE}/api/v1/metrics/benchmarks`);
  return parseJsonOrThrow(res);
}
