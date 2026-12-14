"""Deterministic synthetic Chest X-ray and Brain MRI phantom studies.

Allows immediate end-to-end testing, Grad-CAM visualization, Mask R-CNN contour
overlays, and report generation benchmarking without downloading external multi-GB datasets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .dicom_processor import _encode_png_rgb_pure


@dataclass(frozen=True)
class SyntheticStudy:
    """In-memory phantom study with ground-truth abnormal region and reference report."""

    sample_id: str
    title: str
    modality: str  # "XRAY" | "MRI"
    primary_pathology: str
    expected_pathologies: list[str]
    lesion_center: tuple[float, float] | None  # normalized (x, y) in [0, 1]
    lesion_radius: float
    reference_report: str
    png_bytes: bytes


def _build_cxr_phantom(
    lesion_center: tuple[float, float] | None,
    lesion_radius: float,
    cardiomegaly: bool = False,
    effusion: bool = False,
    size: int = 224,
) -> bytes:
    """Render an anatomically inspired 2D thoracic radiograph phantom."""
    rows: list[list[tuple[int, int, int]]] = []
    heart_rx = 0.21 if cardiomegaly else 0.14
    for y in range(size):
        ny = y / size
        row: list[tuple[int, int, int]] = []
        for x in range(size):
            nx = x / size
            # Base thoracic attenuation
            dx_thorax = (nx - 0.5) / 0.42
            dy_thorax = (ny - 0.52) / 0.46
            in_thorax = (dx_thorax * dx_thorax + dy_thorax * dy_thorax) < 1.0
            intensity = 0.08 if not in_thorax else 0.28

            # Left and right lung fields (darker radiolucent regions)
            left_lung = ((nx - 0.34) / 0.15) ** 2 + ((ny - 0.48) / 0.28) ** 2 < 1.0
            right_lung = ((nx - 0.66) / 0.15) ** 2 + ((ny - 0.48) / 0.28) ** 2 < 1.0
            if left_lung or right_lung:
                intensity = 0.14 + 0.03 * math.sin(ny * 40.0)  # subtle rib cage shading

            # Spine & mediastinum
            if abs(nx - 0.5) < 0.055 and 0.14 < ny < 0.86:
                intensity = max(intensity, 0.68)

            # Cardiac silhouette
            if ((nx - 0.54) / heart_rx) ** 2 + ((ny - 0.61) / 0.17) ** 2 < 1.0:
                intensity = max(intensity, 0.74)

            # Pleural effusion meniscus at right lung base
            if effusion and 0.52 < nx < 0.82 and ny > 0.66:
                eff_w = max(0.0, min(1.0, (ny - 0.66) / 0.14))
                intensity = max(intensity, 0.32 + 0.45 * eff_w)

            # Focal focal opacity / nodule / consolidation
            if lesion_center is not None:
                lx, ly = lesion_center
                dist = math.hypot(nx - lx, ny - ly)
                if dist < lesion_radius * 1.8:
                    gauss = math.exp(-(dist * dist) / (2 * (lesion_radius * 0.65) ** 2))
                    intensity = min(0.95, intensity + 0.55 * gauss)

            val = max(0, min(255, int(intensity * 255)))
            row.append((val, val, val))
        rows.append(row)
    return _encode_png_rgb_pure(rows)


def _build_brain_mri_phantom(
    lesion_center: tuple[float, float] | None,
    lesion_radius: float,
    size: int = 224,
) -> bytes:
    """Render an axial FLAIR/T1-contrast Brain MRI phantom with optional hyperintense tumor."""
    rows: list[list[tuple[int, int, int]]] = []
    for y in range(size):
        ny = y / size
        row: list[tuple[int, int, int]] = []
        for x in range(size):
            nx = x / size
            cranium = ((nx - 0.5) / 0.36) ** 2 + ((ny - 0.5) / 0.42) ** 2
            intensity = 0.04
            if cranium < 1.0:
                if cranium > 0.88:
                    intensity = 0.72  # Skull rim
                else:
                    # Brain parenchyma with subtle gyral texture
                    gyri = 0.05 * math.sin(nx * 36.0) * math.cos(ny * 36.0)
                    intensity = 0.38 + gyri
                    # Ventricles (dark CSF)
                    vent_l = ((nx - 0.44) / 0.045) ** 2 + ((ny - 0.48) / 0.10) ** 2 < 1.0
                    vent_r = ((nx - 0.56) / 0.045) ** 2 + ((ny - 0.48) / 0.10) ** 2 < 1.0
                    if vent_l or vent_r:
                        intensity = 0.12

                    # Hyperintense enhancing tumor + edema halo
                    if lesion_center is not None:
                        lx, ly = lesion_center
                        dist = math.hypot(nx - lx, ny - ly)
                        if dist < lesion_radius * 2.1:
                            edema = math.exp(-(dist * dist) / (2 * (lesion_radius * 0.9) ** 2))
                            core = math.exp(-(dist * dist) / (2 * (lesion_radius * 0.45) ** 2))
                            intensity = min(0.98, intensity + 0.25 * edema + 0.42 * core)

            val = max(0, min(255, int(intensity * 255)))
            row.append((val, val, val))
        rows.append(row)
    return _encode_png_rgb_pure(rows)


def _build_catalog() -> dict[str, SyntheticStudy]:
    return {
        "cxr_pneumonia_effusion": SyntheticStudy(
            sample_id="cxr_pneumonia_effusion",
            title="Chest X-Ray: Right Lower Zone Consolidation & Pleural Effusion",
            modality="XRAY",
            primary_pathology="Pneumonia",
            expected_pathologies=["Pneumonia", "Consolidation", "Effusion"],
            lesion_center=(0.66, 0.62),
            lesion_radius=0.11,
            reference_report=(
                "FINDINGS: Focal airspace opacity and consolidation identified in the right lower lung zone "
                "with blunting of the right costophrenic angle consistent with small pleural effusion. "
                "Cardiomediastinal silhouette is within normal limits. No pneumothorax is seen. "
                "IMPRESSION: Right lower lobe pneumonia with associated small right pleural effusion."
            ),
            png_bytes=_build_cxr_phantom(lesion_center=(0.66, 0.62), lesion_radius=0.11, effusion=True),
        ),
        "cxr_cardiomegaly_edema": SyntheticStudy(
            sample_id="cxr_cardiomegaly_edema",
            title="Chest X-Ray: Cardiomegaly with Perihilar Infiltration",
            modality="XRAY",
            primary_pathology="Cardiomegaly",
            expected_pathologies=["Cardiomegaly", "Edema", "Infiltration"],
            lesion_center=(0.43, 0.56),
            lesion_radius=0.10,
            reference_report=(
                "FINDINGS: Enlarged cardiac silhouette with cardiothoracic ratio exceeding 0.55. "
                "Mild bilateral perihilar haziness and interstitial prominence suggestive of pulmonary edema. "
                "IMPRESSION: Cardiomegaly with mild pulmonary vascular congestion."
            ),
            png_bytes=_build_cxr_phantom(
                lesion_center=(0.43, 0.56), lesion_radius=0.10, cardiomegaly=True
            ),
        ),
        "cxr_normal": SyntheticStudy(
            sample_id="cxr_normal",
            title="Chest X-Ray: Normal Thoracic Study",
            modality="XRAY",
            primary_pathology="No Finding",
            expected_pathologies=[],
            lesion_center=None,
            lesion_radius=0.0,
            reference_report=(
                "FINDINGS: Lungs are clear bilaterally without focal consolidation, pleural effusion, "
                "or pneumothorax. Heart size and mediastinal contours are normal. "
                "IMPRESSION: No acute cardiopulmonary abnormality."
            ),
            png_bytes=_build_cxr_phantom(lesion_center=None, lesion_radius=0.0),
        ),
        "mri_glioma_right_frontal": SyntheticStudy(
            sample_id="mri_glioma_right_frontal",
            title="Brain MRI (Axial FLAIR/T1+C): Right Frontal Hyperintense Glioma",
            modality="MRI",
            primary_pathology="Glioma",
            expected_pathologies=["Glioma"],
            lesion_center=(0.64, 0.38),
            lesion_radius=0.09,
            reference_report=(
                "FINDINGS: Well-demarcated hyperintense intra-axial mass lesion in the right frontal lobe "
                "measuring approximately 2.8 cm with surrounding perilesional FLAIR hyperintensity and mild mass effect. "
                "Ventricles remain midline without herniation. "
                "IMPRESSION: Right frontal lobe intra-axial mass suspicious for high-grade glioma."
            ),
            png_bytes=_build_brain_mri_phantom(lesion_center=(0.64, 0.38), lesion_radius=0.09),
        ),
        "mri_normal_brain": SyntheticStudy(
            sample_id="mri_normal_brain",
            title="Brain MRI (Axial): Normal Intracranial Parenchyma",
            modality="MRI",
            primary_pathology="No_Tumor",
            expected_pathologies=[],
            lesion_center=None,
            lesion_radius=0.0,
            reference_report=(
                "FINDINGS: Normal gray-white matter differentiation. No abnormal parenchymal enhancement, "
                "mass lesion, acute infarction, or midline shift. Ventricular system is normal in caliber. "
                "IMPRESSION: Unremarkable MRI of the brain."
            ),
            png_bytes=_build_brain_mri_phantom(lesion_center=None, lesion_radius=0.0),
        ),
    }


_CATALOG: dict[str, SyntheticStudy] | None = None


def list_synthetic_studies() -> list[SyntheticStudy]:
    """Return all built-in synthetic demo studies."""
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = _build_catalog()
    return list(_CATALOG.values())


def get_synthetic_study(sample_id: str) -> SyntheticStudy:
    """Fetch a built-in synthetic demo study by ID."""
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = _build_catalog()
    if sample_id not in _CATALOG:
        raise KeyError(f"Unknown sample_id '{sample_id}'. Available: {list(_CATALOG.keys())}")
    return _CATALOG[sample_id]
