"""PyTorch Dataset adapters for the benchmark datasets specified in RadiaSense.

Supported datasets:
1. NIH ChestX-ray14 (112,000 images, 14 pathologies)
2. Brain Tumor MRI Dataset (Kaggle: Glioma, Meningioma, Pituitary, No Tumor)
3. COVID-19 Radiography Database (Kaggle: COVID, Lung_Opacity, Viral Pneumonia, Normal)
4. Open-I Chest X-ray Dataset (images + corresponding radiology reports for BLEU-4 training)
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    Dataset = object  # type: ignore

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore

CHEST_XRAY_14_CLASSES: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)

BRAIN_TUMOR_CLASSES: tuple[str, ...] = (
    "Glioma",
    "Meningioma",
    "Pituitary",
    "No_Tumor",
)

COVID_RADIOGRAPHY_CLASSES: tuple[str, ...] = (
    "Normal",
    "COVID",
    "Lung_Opacity",
    "Viral_Pneumonia",
)


@dataclass
class StudyRecord:
    """Normalized metadata record across supported medical imaging datasets."""

    image_path: Path
    modality: str
    labels: list[float]
    class_names: tuple[str, ...]
    report_text: str = ""
    mask_path: Path | None = None


class ChestXray14Dataset(Dataset):  # type: ignore[misc]
    """NIH ChestX-ray14 multi-label (14 pathologies) or binary (normal vs abnormal) dataset."""

    def __init__(
        self,
        root_dir: str | Path,
        csv_path: str | Path,
        binary_mode: bool = False,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.binary_mode = binary_mode
        self.transform = transform
        self.class_to_idx = {name: i for i, name in enumerate(CHEST_XRAY_14_CLASSES)}
        self.records: list[StudyRecord] = []

        with Path(csv_path).open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                img_name = row.get("Image Index") or row.get("image_id") or ""
                finding_str = row.get("Finding Labels") or row.get("labels") or "No Finding"
                findings = [f.strip() for f in finding_str.split("|") if f.strip()]
                if binary_mode:
                    is_abnormal = 0.0 if findings == ["No Finding"] else 1.0
                    vec = [is_abnormal]
                    names: tuple[str, ...] = ("Abnormal",)
                else:
                    vec = [0.0] * len(CHEST_XRAY_14_CLASSES)
                    for f in findings:
                        if f in self.class_to_idx:
                            vec[self.class_to_idx[f]] = 1.0
                    names = CHEST_XRAY_14_CLASSES
                self.records.append(
                    StudyRecord(
                        image_path=self.root_dir / img_name,
                        modality="XRAY",
                        labels=vec,
                        class_names=names,
                    )
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if Image is None or torch is None:
            return {"image_path": str(rec.image_path), "labels": rec.labels}
        image = Image.open(rec.image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "labels": torch.tensor(rec.labels, dtype=torch.float32),
            "modality": rec.modality,
        }


class BrainTumorMRIDataset(Dataset):  # type: ignore[misc]
    """Kaggle Brain Tumor MRI dataset loader with optional binary segmentation masks."""

    def __init__(
        self,
        root_dir: str | Path,
        masks_dir: str | Path | None = None,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.masks_dir = Path(masks_dir) if masks_dir else None
        self.transform = transform
        self.records: list[StudyRecord] = []

        for idx, cls_name in enumerate(BRAIN_TUMOR_CLASSES):
            cls_dir = self.root_dir / cls_name.lower()
            if not cls_dir.exists():
                cls_dir = self.root_dir / cls_name
            if not cls_dir.exists():
                continue
            for img_path in sorted(cls_dir.glob("*")):
                if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".dcm"}:
                    continue
                vec = [0.0] * len(BRAIN_TUMOR_CLASSES)
                vec[idx] = 1.0
                mask_candidate = (
                    self.masks_dir / cls_name / img_path.name if self.masks_dir else None
                )
                self.records.append(
                    StudyRecord(
                        image_path=img_path,
                        modality="MRI",
                        labels=vec,
                        class_names=BRAIN_TUMOR_CLASSES,
                        mask_path=mask_candidate if mask_candidate and mask_candidate.exists() else None,
                    )
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if Image is None or torch is None:
            return {"image_path": str(rec.image_path), "labels": rec.labels}
        image = Image.open(rec.image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        item: dict[str, Any] = {
            "image": image,
            "labels": torch.tensor(rec.labels, dtype=torch.float32),
            "modality": rec.modality,
        }
        if rec.mask_path:
            item["mask_path"] = str(rec.mask_path)
        return item


class CovidRadiographyDataset(Dataset):  # type: ignore[misc]
    """Kaggle COVID-19 Radiography Database loader."""

    def __init__(
        self,
        root_dir: str | Path,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.records: list[StudyRecord] = []
        for idx, cls_name in enumerate(COVID_RADIOGRAPHY_CLASSES):
            img_dir = self.root_dir / cls_name / "images"
            if not img_dir.exists():
                img_dir = self.root_dir / cls_name
            if not img_dir.exists():
                continue
            for img_path in sorted(img_dir.glob("*.png")):
                vec = [0.0] * len(COVID_RADIOGRAPHY_CLASSES)
                vec[idx] = 1.0
                self.records.append(
                    StudyRecord(
                        image_path=img_path,
                        modality="XRAY",
                        labels=vec,
                        class_names=COVID_RADIOGRAPHY_CLASSES,
                    )
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if Image is None or torch is None:
            return {"image_path": str(rec.image_path), "labels": rec.labels}
        image = Image.open(rec.image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {"image": image, "labels": torch.tensor(rec.labels, dtype=torch.float32)}


class OpenIReportDataset(Dataset):  # type: ignore[misc]
    """Open-I Chest X-ray dataset pairing radiographic images with structured clinical reports."""

    def __init__(
        self,
        manifest_json: str | Path,
        root_dir: str | Path | None = None,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir else Path(manifest_json).parent
        self.transform = transform
        entries = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
        self.records: list[StudyRecord] = []
        for entry in entries:
            findings = entry.get("findings", "")
            impression = entry.get("impression", "")
            report_text = f"FINDINGS: {findings} IMPRESSION: {impression}".strip()
            self.records.append(
                StudyRecord(
                    image_path=self.root_dir / entry["image_path"],
                    modality="XRAY",
                    labels=entry.get("labels", [0.0] * len(CHEST_XRAY_14_CLASSES)),
                    class_names=CHEST_XRAY_14_CLASSES,
                    report_text=report_text,
                )
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if Image is None or torch is None:
            return {
                "image_path": str(rec.image_path),
                "report_text": rec.report_text,
                "labels": rec.labels,
            }
        image = Image.open(rec.image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "report_text": rec.report_text,
            "labels": torch.tensor(rec.labels, dtype=torch.float32),
        }
