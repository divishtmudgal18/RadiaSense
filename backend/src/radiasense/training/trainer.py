"""PyTorch training harness covering Basic (binary CNN), Intermediate (multi-label ViT),
and Advanced (Mask R-CNN + AIMR-MediTell report generation) stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from radiasense.models.classifier import DiagnosticClassifierFactory

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    DataLoader = Any  # type: ignore


@dataclass
class TrainingConfig:
    """Hyperparameters for RadiaSense model training."""

    backbone: str = "resnet50"  # resnet50 | vgg16 | vit
    num_classes: int = 14
    epochs: int = 15
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    checkpoint_dir: Path = Path("./weights")
    device: str = "cuda"
    pretrained_imagenet: bool = True


def train_classifier_epoch(
    model: Any,
    dataloader: Any,
    optimizer: Any,
    criterion: Any,
    device: str = "cpu",
) -> float:
    """Run one supervised training epoch and return mean loss."""
    if torch is None:
        raise RuntimeError("PyTorch is required to run training epochs.")
    model.train()
    total_loss = 0.0
    steps = 0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(steps, 1)


def build_training_components(config: TrainingConfig) -> tuple[Any, Any, Any]:
    """Instantiate model, BCEWithLogitsLoss, and AdamW optimizer from TrainingConfig."""
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required to build training components.")
    resolved_device = (
        "cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    factory = DiagnosticClassifierFactory(device=resolved_device)
    model = factory.build_pytorch_model(
        backbone=config.backbone,
        num_classes=config.num_classes,
        pretrained=config.pretrained_imagenet,
    ).to(resolved_device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    return model, criterion, optimizer
