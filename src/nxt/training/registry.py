"""Local model & LoRA adapter version registry with promotion and rollback."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class AdapterRecord:
    version: str
    base_model: str
    adapter_path: str
    created_at_ns: int
    metrics: dict[str, Any]
    status: str = "staging"  # staging | active | archived | rejected
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdapterRecord:
        return cls(
            version=str(data["version"]),
            base_model=str(data["base_model"]),
            adapter_path=str(data["adapter_path"]),
            created_at_ns=int(data["created_at_ns"]),
            metrics=dict(data.get("metrics", {})),
            status=str(data.get("status", "staging")),
            notes=str(data.get("notes", "")),
        )


class ModelRegistry:
    """Tracks LoRA adapter versions and manages safe active-adapter promotion."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.adapters_dir = models_dir / "adapters"
        self.manifest_path = models_dir / "registry.json"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.adapters_dir.mkdir(parents=True, exist_ok=True)

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"active_version": None, "versions": {}}
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _save_manifest(self, data: dict[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        tmp.replace(self.manifest_path)

    def next_version(self) -> str:
        manifest = self._load_manifest()
        existing = manifest.get("versions", {})
        idx = len(existing) + 1
        while f"v{idx:04d}" in existing:
            idx += 1
        return f"v{idx:04d}"

    def register_adapter(
        self,
        *,
        version: str,
        base_model: str,
        source_dir: Path,
        metrics: dict[str, Any] | None = None,
        notes: str = "",
    ) -> AdapterRecord:
        """Copy an adapter directory into the registry under `version`."""
        target_dir = self.adapters_dir / version
        if source_dir.resolve() != target_dir.resolve():
            if target_dir.exists():
                shutil.rmtree(target_dir)
            shutil.copytree(source_dir, target_dir)

        record = AdapterRecord(
            version=version,
            base_model=base_model,
            adapter_path=str(target_dir),
            created_at_ns=time.time_ns(),
            metrics=metrics or {},
            status="staging",
            notes=notes,
        )
        manifest = self._load_manifest()
        manifest.setdefault("versions", {})[version] = record.to_dict()
        self._save_manifest(manifest)
        return record

    def promote(self, version: str) -> AdapterRecord:
        manifest = self._load_manifest()
        versions = manifest.get("versions", {})
        if version not in versions:
            raise KeyError(f"Unknown adapter version: {version}")

        prev = manifest.get("active_version")
        if prev and prev in versions and prev != version:
            versions[prev]["status"] = "archived"

        versions[version]["status"] = "active"
        manifest["active_version"] = version
        self._save_manifest(manifest)
        return AdapterRecord.from_dict(versions[version])

    def mark_rejected(self, version: str, reason: str = "") -> AdapterRecord:
        manifest = self._load_manifest()
        versions = manifest.get("versions", {})
        if version not in versions:
            raise KeyError(f"Unknown adapter version: {version}")
        versions[version]["status"] = "rejected"
        if reason:
            versions[version]["notes"] = reason
        self._save_manifest(manifest)
        return AdapterRecord.from_dict(versions[version])

    def get_active(self) -> AdapterRecord | None:
        manifest = self._load_manifest()
        active_ver = manifest.get("active_version")
        if not active_ver:
            return None
        raw = manifest.get("versions", {}).get(active_ver)
        return AdapterRecord.from_dict(raw) if raw else None

    def list_versions(self) -> list[AdapterRecord]:
        manifest = self._load_manifest()
        records = [AdapterRecord.from_dict(v) for v in manifest.get("versions", {}).values()]
        records.sort(key=lambda r: r.created_at_ns)
        return records
