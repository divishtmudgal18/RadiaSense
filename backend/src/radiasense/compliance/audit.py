"""Tamper-evident SHA-256 hash-chained HIPAA audit logger."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class AuditEvent:
    """Single immutable audit entry (never stores raw PHI)."""

    event_id: str
    timestamp_utc: str
    actor_id: str
    action: str
    study_token: str
    modality: str
    model_version: str
    findings_summary: str
    prev_hash: str
    entry_hash: str
    metadata: dict[str, Any]


class AuditLogger:
    """Appends SHA-256 hash-chained JSONL audit records and verifies chain integrity."""

    GENESIS_HASH = "0" * 64

    def __init__(self, log_path: str | Path = "./logs/hipaa_audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.log_path.exists():
            return self.GENESIS_HASH
        lines = [
            line.strip()
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            return self.GENESIS_HASH
        last_entry = json.loads(lines[-1])
        return str(last_entry.get("entry_hash", self.GENESIS_HASH))

    @staticmethod
    def _compute_hash(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def log_event(
        self,
        *,
        actor_id: str,
        action: str,
        study_token: str,
        modality: str,
        model_version: str,
        findings_summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Record a new audit event chained to the previous entry's SHA-256 hash."""
        prev_hash = self._last_hash()
        core_payload = {
            "event_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "actor_id": actor_id,
            "action": action,
            "study_token": study_token,
            "modality": modality,
            "model_version": model_version,
            "findings_summary": findings_summary,
            "prev_hash": prev_hash,
            "metadata": metadata or {},
        }
        entry_hash = self._compute_hash(core_payload)
        event = AuditEvent(entry_hash=entry_hash, **core_payload)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(event)) + "\n")
        return event

    def read_events(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the most recent audit entries (newest first)."""
        if not self.log_path.exists():
            return []
        lines = [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return list(reversed(lines[-limit:]))

    def verify_integrity(self) -> tuple[bool, int, str]:
        """Verify the entire hash chain from genesis to the latest entry."""
        if not self.log_path.exists():
            return True, 0, "No audit events recorded yet."

        lines = [
            line.strip()
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        expected_prev = self.GENESIS_HASH
        for idx, raw_line in enumerate(lines, start=1):
            record = json.loads(raw_line)
            if record.get("prev_hash") != expected_prev:
                return False, idx - 1, f"Chain break at entry {idx}: prev_hash mismatch."
            recorded_hash = record.pop("entry_hash", "")
            computed_hash = self._compute_hash(record)
            if recorded_hash != computed_hash:
                return False, idx - 1, f"Tampering detected at entry {idx}: hash mismatch."
            expected_prev = recorded_hash

        return True, len(lines), f"Verified {len(lines)} chained audit records."
