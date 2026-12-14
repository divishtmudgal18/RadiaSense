"""MedXpert-CAD: Multimodal Multi-Agent Diagnostic Orchestrator.

Coordinates six specialized sub-agents:
1. ModalityTriageAgent — validates study modality, de-identification, and priority
2. PathologyClassifierAgent — runs ResNet50 / VGG16 / ViT classification
3. LocalizationSegmentationAgent — runs Grad-CAM + Mask R-CNN segmentation
4. ZeroShotVLMAgent — invokes Google Gemini 2.5 Flash for zero-shot verification
5. ReportSynthesisAgent — runs AIMR-MediTell + BioWordVec structured report generation
6. ClinicalAuditAgent — verifies consistency and writes tamper-evident HIPAA audit log
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

from radiasense.compliance.audit import AuditLogger
from radiasense.config import Settings, get_settings
from radiasense.data.dicom_processor import MedicalImageProcessor, ProcessedStudy
from radiasense.models.classifier import DiagnosticClassifierFactory, PredictionResult
from radiasense.models.gradcam import GradCAM, GradCAMResult
from radiasense.models.report_generator import AIMRMediTellDecoder, ClinicalReport
from radiasense.models.segmentation import MaskRCNNSegmentor, SegmentationResult

from .vlm_gemini import GeminiVLMClient, VLMAssessment


@dataclass
class AgentTraceStep:
    """Execution step emitted by a specialized MedXpert-CAD sub-agent."""

    agent_name: str
    status: str
    duration_ms: float
    summary: str


@dataclass
class AnalysisBundle:
    """Complete explainable diagnostic response returned to API & UI."""

    study_token: str
    modality: str
    source_format: str
    triage_priority: str  # "STAT" | "URGENT" | "ROUTINE"
    backbone: str
    weights_mode: str
    preview_png_b64: str
    gradcam_overlay_png_b64: str
    segmentation_overlay_png_b64: str
    peak_activation_xy: tuple[float, float]
    is_abnormal: bool
    abnormality_score: float
    probabilities: dict[str, float]
    flagged_pathologies: list[str]
    segmentation_findings: list[dict[str, Any]]
    report: dict[str, Any]
    vlm_assessment: dict[str, Any]
    deidentification: dict[str, Any]
    agent_trace: list[dict[str, Any]]
    audit_event_id: str


class MedXpertCADOrchestrator:
    """End-to-end multimodal diagnostic orchestrator for Chest X-Ray & Brain MRI."""

    MODEL_VERSION = "radiasense-medxpert-cad-v1.0.0"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.processor = MedicalImageProcessor(
            target_size=(224, 224),
            phi_salt=self.settings.phi_hash_salt,
            enable_phi_scrubbing=self.settings.enable_phi_scrubbing,
        )
        self.classifier = DiagnosticClassifierFactory(
            weights_path=self.settings.classifier_weights,
            device=self.settings.device,
        )
        self.segmentor = MaskRCNNSegmentor(
            weights_path=self.settings.maskrcnn_weights,
            device=self.settings.device,
        )
        self.report_decoder = AIMRMediTellDecoder(
            biowordvec_path=self.settings.biowordvec_path or None
        )
        self.vlm_client = GeminiVLMClient(
            api_key=self.settings.gemini_api_key,
            model_name=self.settings.gemini_model,
        )
        self.audit_logger = AuditLogger(log_path=self.settings.audit_log_path)

    def analyze_bytes(
        self,
        raw_bytes: bytes,
        *,
        filename: str = "study.png",
        modality_hint: str | None = None,
        backbone: str | None = None,
        enable_vlm: bool = True,
        actor_id: str = "radiologist-workstation",
        extra_metadata: dict[str, Any] | None = None,
    ) -> AnalysisBundle:
        """Run the full 6-agent MedXpert-CAD diagnostic pipeline on raw study bytes."""
        trace: list[AgentTraceStep] = []
        chosen_backbone = (backbone or self.settings.default_backbone).lower()

        # Agent 1: Modality & HIPAA Triage Agent
        t0 = time.perf_counter()
        study: ProcessedStudy = self.processor.process_bytes(
            raw_bytes,
            filename=filename,
            modality_hint=modality_hint,
            extra_metadata=extra_metadata,
        )
        trace.append(
            AgentTraceStep(
                agent_name="ModalityTriageAgent",
                status="completed",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                summary=(
                    f"Ingested {study.source_format} as {study.modality}; "
                    f"HIPAA Safe Harbor scrubbed ({len(study.deidentification.removed_tags)} PHI tags handled)."
                ),
            )
        )

        # Agent 2: Multi-Label Pathology Classifier Agent
        t1 = time.perf_counter()
        pred: PredictionResult = self.classifier.predict(
            study.normalized_grid,
            modality=study.modality,
            backbone=chosen_backbone,
        )
        primary_class = (
            pred.flagged_pathologies[0]
            if pred.flagged_pathologies
            else ("No_Tumor" if study.modality == "MRI" else "No Finding")
        )
        trace.append(
            AgentTraceStep(
                agent_name="PathologyClassifierAgent",
                status="completed",
                duration_ms=round((time.perf_counter() - t1) * 1000, 2),
                summary=(
                    f"Backbone={pred.backbone} ({pred.weights_mode}); "
                    f"flagged={pred.flagged_pathologies or ['Normal']} "
                    f"(max score {pred.abnormality_score:.2%})."
                ),
            )
        )

        # Agent 3: Localization (Grad-CAM + Mask R-CNN) Agent
        t2 = time.perf_counter()
        gradcam_res: GradCAMResult = GradCAM.generate_spatial_saliency(
            study.normalized_grid,
            modality=study.modality,
            target_class=primary_class,
        )
        seg_res: SegmentationResult = self.segmentor.segment(
            base_grid=study.normalized_grid,
            heatmap=gradcam_res.heatmap,
            primary_label=primary_class,
            is_abnormal=pred.is_abnormal,
            confidence=pred.abnormality_score,
        )
        trace.append(
            AgentTraceStep(
                agent_name="LocalizationSegmentationAgent",
                status="completed",
                duration_ms=round((time.perf_counter() - t2) * 1000, 2),
                summary=(
                    f"Grad-CAM peak at {gradcam_res.peak_activation_xy}; "
                    f"Mask R-CNN detected {len(seg_res.findings)} abnormal region(s)."
                ),
            )
        )

        # Agent 4: Zero-Shot VLM Agent (Google Gemini 2.5 Flash)
        t3 = time.perf_counter()
        if enable_vlm:
            vlm_res = self.vlm_client.assess_image(
                image_png_b64=study.preview_png_b64,
                modality=study.modality,
                classifier_findings=pred.flagged_pathologies,
                abnormality_score=pred.abnormality_score,
            )
        else:
            vlm_res = VLMAssessment(
                provider="Google Gemini VLM",
                model_name=self.settings.gemini_model,
                mode="disabled_by_request",
                zero_shot_findings=[],
                clinical_rationale="VLM step skipped by user toggle.",
                confidence=pred.abnormality_score,
            )
        trace.append(
            AgentTraceStep(
                agent_name="ZeroShotVLMAgent",
                status="completed",
                duration_ms=round((time.perf_counter() - t3) * 1000, 2),
                summary=f"Mode={vlm_res.mode}; {vlm_res.clinical_rationale}",
            )
        )

        # Agent 5: AIMR-MediTell Clinical Report Synthesis Agent
        t4 = time.perf_counter()
        top_finding = seg_res.findings[0] if seg_res.findings else None
        report: ClinicalReport = self.report_decoder.generate_structured_report(
            study_token=study.study_token,
            modality=study.modality,
            flagged_pathologies=pred.flagged_pathologies,
            probabilities=pred.probabilities,
            bbox_norm=top_finding.bbox_norm if top_finding else None,
            area_percent=top_finding.area_percent if top_finding else 0.0,
            vlm_notes=vlm_res.clinical_rationale if enable_vlm else "",
        )
        trace.append(
            AgentTraceStep(
                agent_name="ReportSynthesisAgent",
                status="completed",
                duration_ms=round((time.perf_counter() - t4) * 1000, 2),
                summary=f"Generated structured clinical report via {report.generator_architecture}.",
            )
        )

        # Determine clinical triage priority
        if pred.abnormality_score >= 0.78 or "Pneumothorax" in pred.flagged_pathologies or "Glioma" in pred.flagged_pathologies:
            triage_priority = "STAT"
        elif pred.is_abnormal:
            triage_priority = "URGENT"
        else:
            triage_priority = "ROUTINE"

        # Agent 6: Clinical Audit & HIPAA Compliance Agent
        t5 = time.perf_counter()
        audit_evt = self.audit_logger.log_event(
            actor_id=actor_id,
            action="DIAGNOSTIC_ANALYSIS",
            study_token=study.study_token,
            modality=study.modality,
            model_version=f"{self.MODEL_VERSION}:{pred.backbone}",
            findings_summary=(
                f"priority={triage_priority}; flagged={pred.flagged_pathologies or ['Normal']}"
            ),
            metadata={
                "backbone": pred.backbone,
                "triage_priority": triage_priority,
                "vlm_mode": vlm_res.mode,
            },
        )
        trace.append(
            AgentTraceStep(
                agent_name="ClinicalAuditAgent",
                status="completed",
                duration_ms=round((time.perf_counter() - t5) * 1000, 2),
                summary=f"Logged tamper-evident HIPAA event {audit_evt.event_id} (priority={triage_priority}).",
            )
        )

        return AnalysisBundle(
            study_token=study.study_token,
            modality=study.modality,
            source_format=study.source_format,
            triage_priority=triage_priority,
            backbone=pred.backbone,
            weights_mode=pred.weights_mode,
            preview_png_b64=study.preview_png_b64,
            gradcam_overlay_png_b64=gradcam_res.overlay_png_b64,
            segmentation_overlay_png_b64=seg_res.overlay_png_b64,
            peak_activation_xy=gradcam_res.peak_activation_xy,
            is_abnormal=pred.is_abnormal,
            abnormality_score=pred.abnormality_score,
            probabilities=pred.probabilities,
            flagged_pathologies=pred.flagged_pathologies,
            segmentation_findings=[asdict(f) for f in seg_res.findings],
            report=asdict(report),
            vlm_assessment=asdict(vlm_res),
            deidentification=asdict(study.deidentification),
            agent_trace=[asdict(s) for s in trace],
            audit_event_id=audit_evt.event_id,
        )
