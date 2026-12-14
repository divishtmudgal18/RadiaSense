"""FastAPI application exposing RadiaSense diagnostic imaging endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from radiasense.api.service import RadiaSenseService

app = FastAPI(
    title="RadiaSense API",
    description=(
        "Explainable Diagnostic Imaging Assistant for Chest X-Ray & Brain MRI "
        "(ResNet50 / VGG16 / ViT, Grad-CAM, Mask R-CNN, AIMR-MediTell, MedXpert-CAD)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = RadiaSenseService()


class DeidentifyRequest(BaseModel):
    metadata: dict[str, Any]


class BatchTriageRequest(BaseModel):
    sample_ids: list[str] | None = None
    backbone: str = "resnet50"


@app.get("/health")
def health() -> dict[str, Any]:
    return service.health()


@app.get("/api/v1/samples")
def list_samples() -> dict[str, Any]:
    return {"samples": service.list_samples()}


@app.post("/api/v1/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    backbone: str = Form("resnet50"),
    modality_hint: str | None = Form(None),
    enable_vlm: bool = Form(True),
    actor_id: str = Form("radiologist-workstation"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return service.analyze_upload(
            raw_bytes=raw_bytes,
            filename=file.filename or "uploaded_study.png",
            modality_hint=modality_hint,
            backbone=backbone,
            enable_vlm=enable_vlm,
            actor_id=actor_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/analyze-sample/{sample_id}")
def analyze_sample(
    sample_id: str,
    backbone: str = "resnet50",
    enable_vlm: bool = True,
    actor_id: str = "radiologist-workstation",
) -> dict[str, Any]:
    try:
        return service.analyze_sample(
            sample_id=sample_id,
            backbone=backbone,
            enable_vlm=enable_vlm,
            actor_id=actor_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/batch-triage")
def batch_triage(payload: BatchTriageRequest) -> dict[str, Any]:
    try:
        return service.batch_triage(
            sample_ids=payload.sample_ids,
            backbone=payload.backbone,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/dicom/deidentify")
def deidentify_dicom_metadata(payload: DeidentifyRequest) -> dict[str, Any]:
    return service.deidentify_metadata(payload.metadata)


@app.get("/api/v1/audit-logs")
def get_audit_logs(limit: int = 50) -> dict[str, Any]:
    return service.get_audit_logs(limit=limit)


@app.get("/api/v1/metrics/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    return service.get_benchmarks()
