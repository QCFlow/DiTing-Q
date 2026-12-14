# SPDX-License-Identifier: GPL-3.0-only
"""Portable manifest plus append-only JSONL result storage."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

from .schema import AnalysisResultRecord, AnalysisSpec, ExperimentManifest, ResultRecord, RunSpec


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class ExperimentStore:
    """A single-writer experiment directory with immutable design metadata."""

    MANIFEST_NAME = "manifest.json"
    RESULTS_NAME = "results.jsonl"
    ANALYSIS_RESULTS_NAME = "analysis_results.jsonl"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.manifest_path = self.root / self.MANIFEST_NAME
        self.results_path = self.root / self.RESULTS_NAME
        self.analysis_results_path = self.root / self.ANALYSIS_RESULTS_NAME
        self.artifact_root = self.root / "artifacts"

    @classmethod
    def create(
        cls,
        root: str | Path,
        manifest: ExperimentManifest,
        *,
        exist_ok: bool = False,
    ) -> "ExperimentStore":
        store = cls(root)
        store.root.mkdir(parents=True, exist_ok=True)
        store.artifact_root.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
        if store.manifest_path.exists():
            existing = store.manifest_path.read_text(encoding="utf-8")
            if existing != encoded:
                raise FileExistsError(f"different manifest already exists at {store.manifest_path}")
            if not exist_ok:
                raise FileExistsError(store.manifest_path)
        else:
            store._atomic_write_text(store.manifest_path, encoded)
        store.results_path.touch(exist_ok=True)
        store.analysis_results_path.touch(exist_ok=True)
        return store

    @classmethod
    def open(cls, root: str | Path) -> "ExperimentStore":
        store = cls(root)
        if not store.manifest_path.is_file():
            raise FileNotFoundError(store.manifest_path)
        return store

    @property
    def manifest(self) -> ExperimentManifest:
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            return ExperimentManifest.from_dict(json.load(handle))

    def append_result(self, record: ResultRecord) -> None:
        known = {run.run_id for run in self.manifest.runs}
        if record.run_id not in known:
            raise KeyError(f"unknown run_id: {record.run_id}")
        key = (record.run_id, record.attempt)
        if any((item.run_id, item.attempt) == key for item in self.iter_results()):
            raise ValueError(f"result already exists for run={record.run_id}, attempt={record.attempt}")
        with self.results_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(_compact_json(record.to_dict()) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def iter_results(self) -> Iterator[ResultRecord]:
        if not self.results_path.exists():
            return
        with self.results_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    yield ResultRecord.from_dict(json.loads(line))
                except Exception as exc:  # noqa: BLE001 - report corrupt line location.
                    raise ValueError(
                        f"invalid result record at {self.results_path}:{line_number}"
                    ) from exc

    def latest_results(self) -> dict[str, ResultRecord]:
        latest: dict[str, ResultRecord] = {}
        for record in self.iter_results():
            previous = latest.get(record.run_id)
            if previous is None or record.attempt > previous.attempt:
                latest[record.run_id] = record
        return latest

    def append_analysis_result(self, record: AnalysisResultRecord) -> None:
        known = {analysis.analysis_id for analysis in self.manifest.analyses}
        if record.analysis_id not in known:
            raise KeyError(f"unknown analysis_id: {record.analysis_id}")
        key = (record.analysis_id, record.attempt)
        if any(
            (item.analysis_id, item.attempt) == key for item in self.iter_analysis_results()
        ):
            raise ValueError(
                f"analysis result already exists for analysis={record.analysis_id}, "
                f"attempt={record.attempt}"
            )
        with self.analysis_results_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(_compact_json(record.to_dict()) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def iter_analysis_results(self) -> Iterator[AnalysisResultRecord]:
        if not self.analysis_results_path.exists():
            return
        with self.analysis_results_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    yield AnalysisResultRecord.from_dict(json.loads(line))
                except Exception as exc:  # noqa: BLE001 - report corrupt line location.
                    raise ValueError(
                        f"invalid analysis result at {self.analysis_results_path}:{line_number}"
                    ) from exc

    def latest_analysis_results(self) -> dict[str, AnalysisResultRecord]:
        latest: dict[str, AnalysisResultRecord] = {}
        for record in self.iter_analysis_results():
            previous = latest.get(record.analysis_id)
            if previous is None or record.attempt > previous.attempt:
                latest[record.analysis_id] = record
        return latest

    def pending_runs(self, *, executor_kind: str | None = None) -> list[RunSpec]:
        terminal = {
            run_id
            for run_id, result in self.latest_results().items()
            if result.status in {"succeeded", "skipped"}
        }
        return [
            run
            for run in sorted(self.manifest.runs, key=lambda item: (item.block_id, item.run_order))
            if run.run_id not in terminal
            and (executor_kind is None or run.executor_kind == executor_kind)
        ]

    def pending_analyses(self, *, ready_only: bool = True) -> list[AnalysisSpec]:
        completed = {
            analysis_id
            for analysis_id, result in self.latest_analysis_results().items()
            if result.status in {"succeeded", "skipped"}
        }
        successful_runs = {
            run_id
            for run_id, result in self.latest_results().items()
            if result.status == "succeeded"
        }
        pending: list[AnalysisSpec] = []
        for analysis in self.manifest.analyses:
            if analysis.analysis_id in completed:
                continue
            required = set(analysis.input_run_ids) | set(analysis.calibration_run_ids)
            if ready_only and not required.issubset(successful_runs):
                continue
            pending.append(analysis)
        return pending

    def write_artifact(self, run_id: str, name: str, data: str | bytes) -> str:
        known = {run.run_id for run in self.manifest.runs}
        if run_id not in known:
            raise KeyError(f"unknown run_id: {run_id}")
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("artifact name must be a single safe file name")
        destination_dir = self.artifact_root / run_id
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / name
        if isinstance(data, bytes):
            self._atomic_write_bytes(destination, data)
        else:
            self._atomic_write_text(destination, data)
        return destination.relative_to(self.root).as_posix()

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)
