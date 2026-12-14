"""DICOM & standard medical image preprocessing with HIPAA PHI de-identification.

Uses pydicom + Pillow + NumPy when available, with a pure-Python PNG encoder/decoder
fallback so lightweight environments and unit tests remain fully functional.
"""

from __future__ import annotations

import base64
import io
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any

from radiasense.compliance.hipaa import DeidentificationReport, HIPAADeidentifier

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - fallback when numpy is absent
    np = None  # type: ignore

try:
    from PIL import Image  # type: ignore
except ImportError:  # pragma: no cover
    Image = None  # type: ignore

try:
    import pydicom  # type: ignore
except ImportError:  # pragma: no cover
    pydicom = None  # type: ignore


def _encode_png_rgb_pure(pixels_rgb: list[list[tuple[int, int, int]]]) -> bytes:
    """Encode a 2D list of (R, G, B) uint8 tuples into valid PNG bytes using stdlib."""
    height = len(pixels_rgb)
    width = len(pixels_rgb[0]) if height else 0

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw_rows = bytearray()
    for row in pixels_rgb:
        raw_rows.append(0)  # filter type 0 (None)
        for r, g, b in row:
            raw_rows.extend((r & 0xFF, g & 0xFF, b & 0xFF))

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def _decode_png_gray_pure(data: bytes) -> list[list[float]]:
    """Minimal pure-Python PNG reader for uncompressed/filtered 8-bit grayscale/RGB PNGs."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Unsupported image format in pure-Python fallback; install Pillow.")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []
    while pos < len(data):
        length = struct.unpack("!I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack("!IIBBBBB", chunk_data)
        elif ctype == b"IDAT":
            idat_chunks.append(chunk_data)
        elif ctype == b"IEND":
            break

    if bit_depth != 8:
        raise ValueError("Pure-Python PNG fallback supports 8-bit PNGs; install Pillow for others.")
    channels = {0: 1, 2: 3, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError(f"Unsupported PNG color type {color_type} without Pillow.")

    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * channels
    grid: list[list[float]] = []
    prev_row = bytearray(stride)
    idx = 0
    for _ in range(height):
        flt = raw[idx]
        idx += 1
        row = bytearray(raw[idx : idx + stride])
        idx += stride
        if flt == 1:  # Sub
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif flt == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev_row[i]) & 0xFF
        elif flt == 3:  # Average
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif flt == 4:  # Paeth
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                b = prev_row[i]
                c = prev_row[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        prev_row = row

        gray_row: list[float] = []
        for x in range(0, stride, channels):
            if channels == 1:
                gray_row.append(row[x] / 255.0)
            else:
                lum = (0.299 * row[x] + 0.587 * row[x + 1] + 0.114 * row[x + 2]) / 255.0
                gray_row.append(lum)
        grid.append(gray_row)
    return grid


def encode_rgb_grid_to_base64_png(rgb_grid: list[list[tuple[int, int, int]]]) -> str:
    """Encode an RGB grid to a base64 PNG data string (without data URI prefix)."""
    if Image is not None and np is not None:
        arr = np.asarray(rgb_grid, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    return base64.b64encode(_encode_png_rgb_pure(rgb_grid)).decode("ascii")


@dataclass
class ProcessedStudy:
    """Normalized medical study ready for inference and explainability."""

    study_token: str
    modality: str  # "XRAY" | "MRI"
    width: int
    height: int
    normalized_grid: list[list[float]]  # values in [0.0, 1.0], resized to target_size
    preview_png_b64: str
    source_format: str
    deidentification: DeidentificationReport
    metadata: dict[str, Any] = field(default_factory=dict)


class MedicalImageProcessor:
    """Loads DICOM / PNG / JPEG medical images, scrubs PHI, and normalizes intensity."""

    def __init__(
        self,
        target_size: tuple[int, int] = (224, 224),
        phi_salt: str = "radiasense-default-salt",
        enable_phi_scrubbing: bool = True,
    ) -> None:
        self.target_size = target_size
        self.enable_phi_scrubbing = enable_phi_scrubbing
        self.deidentifier = HIPAADeidentifier(salt=phi_salt)

    @staticmethod
    def _is_dicom(raw_bytes: bytes, filename: str) -> bool:
        if filename.lower().endswith(".dcm"):
            return True
        return len(raw_bytes) > 132 and raw_bytes[128:132] == b"DICM"

    @staticmethod
    def _resize_grid(grid: list[list[float]], target_w: int, target_h: int) -> list[list[float]]:
        src_h = len(grid)
        src_w = len(grid[0]) if src_h else 0
        if src_h == target_h and src_w == target_w:
            return grid
        if src_h == 0 or src_w == 0:
            return [[0.0] * target_w for _ in range(target_h)]

        resized: list[list[float]] = []
        for y in range(target_h):
            sy = min(src_h - 1, int(y * src_h / target_h))
            src_row = grid[sy]
            row = [src_row[min(src_w - 1, int(x * src_w / target_w))] for x in range(target_w)]
            resized.append(row)
        return resized

    @staticmethod
    def _infer_modality(filename: str, explicit_modality: str | None, dicom_mod: str = "") -> str:
        if explicit_modality and explicit_modality.upper() in {"XRAY", "CXR", "CR", "DX", "MRI", "MR"}:
            m = explicit_modality.upper()
            return "MRI" if m in {"MRI", "MR"} else "XRAY"
        joined = f"{filename} {dicom_mod}".upper()
        if "MR" in joined or "BRAIN" in joined or "TUMOR" in joined or "FLAIR" in joined:
            return "MRI"
        return "XRAY"

    @staticmethod
    def _grid_to_base64_png(grid: list[list[float]]) -> str:
        rgb_grid = [
            [(int(max(0.0, min(1.0, v)) * 255),) * 3 for v in row]
            for row in grid
        ]
        return encode_rgb_grid_to_base64_png(rgb_grid)

    def process_bytes(
        self,
        raw_bytes: bytes,
        filename: str = "study.png",
        modality_hint: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> ProcessedStudy:
        """Load, de-identify, window-normalize, and resize a medical image."""
        target_w, target_h = self.target_size
        metadata: dict[str, Any] = dict(extra_metadata or {})
        metadata.setdefault("OriginalFilename", filename)

        if self._is_dicom(raw_bytes, filename):
            if pydicom is None:
                raise RuntimeError(
                    "pydicom is required to parse binary DICOM (.dcm) files. "
                    "Install requirements.txt or upload a PNG/JPEG export."
                )
            ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
            deid = (
                self.deidentifier.scrub_pydicom_dataset(ds)
                if self.enable_phi_scrubbing
                else DeidentificationReport(
                    study_token=self.deidentifier.pseudonymize(filename),
                    removed_tags=[],
                    retained_clinical_tags={"Modality": str(getattr(ds, "Modality", "CR"))},
                    hipaa_safe_harbor_compliant=False,
                )
            )
            arr = ds.pixel_array.astype("float32")
            if arr.ndim == 3:
                arr = arr.mean(axis=-1)
            # Apply RescaleSlope / RescaleIntercept if present
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept
            vmin, vmax = float(arr.min()), float(arr.max())
            norm = (arr - vmin) / max(vmax - vmin, 1e-6)
            if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
                norm = 1.0 - norm
            grid = norm.tolist()
            resized = self._resize_grid(grid, target_w, target_h)
            modality = self._infer_modality(filename, modality_hint, str(getattr(ds, "Modality", "")))
            return ProcessedStudy(
                study_token=deid.study_token,
                modality=modality,
                width=target_w,
                height=target_h,
                normalized_grid=resized,
                preview_png_b64=self._grid_to_base64_png(resized),
                source_format="DICOM",
                deidentification=deid,
                metadata=deid.retained_clinical_tags,
            )

        # Standard raster image (PNG / JPEG)
        deid = self.deidentifier.scrub_metadata(metadata)
        if Image is not None and np is not None:
            img = Image.open(io.BytesIO(raw_bytes)).convert("L").resize((target_w, target_h))
            arr = np.asarray(img, dtype=np.float32) / 255.0
            resized = arr.tolist()
        else:
            grid = _decode_png_gray_pure(raw_bytes)
            resized = self._resize_grid(grid, target_w, target_h)

        modality = self._infer_modality(filename, modality_hint)
        return ProcessedStudy(
            study_token=deid.study_token,
            modality=modality,
            width=target_w,
            height=target_h,
            normalized_grid=resized,
            preview_png_b64=self._grid_to_base64_png(resized),
            source_format=filename.rsplit(".", 1)[-1].upper() if "." in filename else "PNG",
            deidentification=deid,
            metadata=deid.retained_clinical_tags,
        )
