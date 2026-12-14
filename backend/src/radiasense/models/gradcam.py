"""Grad-CAM explainability for CNNs (ResNet50, VGG16) and Vision Transformers (ViT)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from radiasense.data.dicom_processor import encode_rgb_grid_to_base64_png

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore


@dataclass
class GradCAMResult:
    """Grad-CAM heatmap grid and base64-encoded RGBA-blended overlay image."""

    target_class: str
    heatmap: list[list[float]]  # normalized [0, 1], H x W
    overlay_png_b64: str
    peak_activation_xy: tuple[float, float]


def _jet_colormap(value: float) -> tuple[int, int, int]:
    """Map scalar v in [0, 1] to classic Jet RGB tuple for radiological heatmap overlays."""
    v = max(0.0, min(1.0, value))
    four_v = 4.0 * v
    r = min(1.0, max(0.0, min(four_v - 1.5, -four_v + 4.5)))
    g = min(1.0, max(0.0, min(four_v - 0.5, -four_v + 3.5)))
    b = min(1.0, max(0.0, min(four_v + 0.5, -four_v + 2.5)))
    return int(r * 255), int(g * 255), int(b * 255)


def overlay_heatmap_b64(
    base_grid: list[list[float]],
    heatmap: list[list[float]],
    alpha: float = 0.48,
) -> str:
    """Blend a normalized [0, 1] heatmap over the grayscale medical image and encode PNG."""
    h = len(base_grid)
    w = len(base_grid[0]) if h else 0
    rgb_rows: list[list[tuple[int, int, int]]] = []
    for y in range(h):
        row: list[tuple[int, int, int]] = []
        for x in range(w):
            gray = int(max(0.0, min(1.0, base_grid[y][x])) * 255)
            heat = max(0.0, min(1.0, heatmap[y][x]))
            # Suppress background noise below 0.18 for crisp clinical overlays
            local_alpha = alpha * heat if heat > 0.18 else 0.0
            jr, jg, jb = _jet_colormap(heat)
            r = int((1.0 - local_alpha) * gray + local_alpha * jr)
            g = int((1.0 - local_alpha) * gray + local_alpha * jg)
            b = int((1.0 - local_alpha) * gray + local_alpha * jb)
            row.append((r, g, b))
        rgb_rows.append(row)
    return encode_rgb_grid_to_base64_png(rgb_rows)


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) for PyTorch models & spatial grids."""

    def __init__(self, model: Any = None, target_layer: Any = None) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Any = None
        self._gradients: Any = None
        self._handles: list[Any] = []

        if model is not None and target_layer is not None:
            self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd_hook(_module: Any, _inp: Any, out: Any) -> None:
            self._activations = out.detach()

        def bwd_hook(_module: Any, _grad_in: Any, grad_out: Any) -> None:
            self._gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(fwd_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate_from_tensor(self, input_tensor: Any, class_idx: int) -> list[list[float]]:
        """Compute Grad-CAM activation map for a PyTorch model given a (1, C, H, W) tensor."""
        if torch is None or F is None or self.model is None:
            raise RuntimeError("PyTorch model and target_layer are required for tensor Grad-CAM.")

        self.model.zero_grad()
        logits = self.model(input_tensor)
        score = logits[:, class_idx].sum()
        score.backward()

        acts = self._activations
        grads = self._gradients
        if acts.ndim == 3:
            # ViT token sequence: (B, 1 + N_patches, D) -> reshape patch tokens to 2D grid
            acts = acts[:, 1:, :]
            grads = grads[:, 1:, :]
            n_patches = acts.shape[1]
            side = int(math.isqrt(n_patches))
            acts = acts.transpose(1, 2).reshape(acts.shape[0], acts.shape[2], side, side)
            grads = grads.transpose(1, 2).reshape(grads.shape[0], grads.shape[2], side, side)

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-6:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
        return cam.cpu().tolist()

    @staticmethod
    def generate_spatial_saliency(
        grid: list[list[float]],
        modality: str,
        target_class: str,
    ) -> GradCAMResult:
        """Compute local gradient-energy & focal abnormality saliency heatmap on a 2D grid."""
        h = len(grid)
        w = len(grid[0]) if h else 0
        if h == 0 or w == 0:
            return GradCAMResult(
                target_class=target_class,
                heatmap=[],
                overlay_png_b64="",
                peak_activation_xy=(0.5, 0.5),
            )

        # Compute anatomical ROI prior + local contrast/intensity energy
        raw_cam = [[0.0] * w for _ in range(h)]
        peak_val = 0.0
        peak_xy = (0.5, 0.5)

        for y in range(1, h - 1):
            ny = y / h
            for x in range(1, w - 1):
                nx = x / w
                # Ignore outer background border outside thorax/cranium
                if ((nx - 0.5) / 0.40) ** 2 + ((ny - 0.5) / 0.44) ** 2 > 1.0:
                    continue

                center = grid[y][x]
                grad_x = abs(grid[y][x + 1] - grid[y][x - 1])
                grad_y = abs(grid[y + 1][x] - grid[y - 1][x])
                local_energy = 0.65 * center + 0.35 * math.hypot(grad_x, grad_y)

                if modality == "MRI":
                    # Emphasize asymmetric parenchymal hyperintensity inside skull rim
                    skull_dist = ((nx - 0.5) / 0.36) ** 2 + ((ny - 0.5) / 0.42) ** 2
                    if skull_dist > 0.80:
                        continue
                    mirror_x = max(0, min(w - 1, w - 1 - x))
                    asym = abs(center - grid[y][mirror_x])
                    score = max(0.0, (center - 0.42) * 1.4 + asym * 1.6 + local_energy * 0.2)
                else:
                    # Chest X-Ray: suppress bone spine midline unless Cardiomegaly/Edema
                    if abs(nx - 0.5) < 0.06 and target_class not in {"Cardiomegaly", "Edema"}:
                        score = 0.05 * local_energy
                    elif target_class == "Cardiomegaly":
                        cardiac_prior = math.exp(-(((nx - 0.50) / 0.22) ** 2 + ((ny - 0.60) / 0.18) ** 2))
                        score = cardiac_prior * (0.4 + center)
                    else:
                        # Lung field abnormality salience
                        in_lung = (
                            ((nx - 0.34) / 0.18) ** 2 + ((ny - 0.52) / 0.30) ** 2 < 1.0
                            or ((nx - 0.66) / 0.18) ** 2 + ((ny - 0.52) / 0.30) ** 2 < 1.0
                        )
                        lung_w = 1.0 if in_lung else 0.12
                        score = lung_w * max(0.0, (center - 0.18) * 1.5 + 0.5 * math.hypot(grad_x, grad_y))

                raw_cam[y][x] = score

        # Box-blur smooth (5x5) for Grad-CAM receptive-field appearance
        smoothed = [[0.0] * w for _ in range(h)]
        for y in range(2, h - 2):
            for x in range(2, w - 2):
                acc = 0.0
                for dy in range(-2, 3):
                    row = raw_cam[y + dy]
                    for dx in range(-2, 3):
                        acc += row[x + dx]
                val = acc / 25.0
                smoothed[y][x] = val
                if val > peak_val:
                    peak_val = val
                    peak_xy = (round(x / w, 4), round(y / h, 4))

        if peak_val > 1e-6:
            for y in range(h):
                for x in range(w):
                    smoothed[y][x] = min(1.0, smoothed[y][x] / peak_val)

        overlay_b64 = overlay_heatmap_b64(grid, smoothed)
        return GradCAMResult(
            target_class=target_class,
            heatmap=smoothed,
            overlay_png_b64=overlay_b64,
            peak_activation_xy=peak_xy,
        )
