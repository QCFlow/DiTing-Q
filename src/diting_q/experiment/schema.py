# SPDX-License-Identifier: GPL-3.0-only
"""Versioned, JSON-serializable records for reproducible QEM experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Mapping
import math
from numbers import Integral
from diting_q.distributions import canonical_counts

SCHEMA_VERSION = "diting-q-experiment/1.0"
Stage = Literal["noise_characterization", "strategy_screening"]
ExecutorKind = Literal["tianyan", "local"]
ResultStatus = Literal["succeeded", "failed", "skipped"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _plain(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value


def _validate_estimate(record):
    if record.status not in {'succeeded', 'failed', 'skipped'}:
        raise ValueError('Unknown result status.')
    for name in ('expectation', 'standard_error'):
        value = getattr(record, name)
        if value is not None and (not math.isfinite(value) or (name == 'standard_error' and value < 0)):
            raise ValueError(f'{name} must be finite; standard_error must be nonnegative.')


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return int(value)


@dataclass(frozen=True)
class RunSpec:
    """One independently schedulable hardware or local execution task."""

    run_id: str
    stage: Stage
    block_id: str
    run_order: int = 0
    executor_kind: ExecutorKind = "tianyan"
    job_kind: str = "circuit"
    circuit_instance_id: str | None = None
    circuit_family: str | None = None
    num_qubits: int | None = None
    depth_level: str | None = None
    mapping_quality: str | None = None
    strategy_component: str | None = None
    shots: int = 0
    seed: int | None = None
    dependencies: tuple[str, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.run_id or not self.block_id:
            raise ValueError("run_id and block_id must not be empty")
        object.__setattr__(self, 'run_order', _integer(self.run_order, 'run_order'))
        object.__setattr__(self, 'shots', _integer(self.shots, 'shots'))
        if self.executor_kind == "tianyan" and self.job_kind == "circuit" and self.shots < 1:
            raise ValueError("Tianyan circuit runs require at least one shot")

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RunSpec":
        data = dict(value)
        data["dependencies"] = tuple(data.get("dependencies", ()))
        data["tags"] = tuple(data.get("tags", ()))
        return cls(**data)


@dataclass(frozen=True)
class AnalysisSpec:
    """A derived mitigation result and the executions it consumes."""

    analysis_id: str
    block_id: str
    circuit_instance_id: str
    strategy: str
    input_run_ids: tuple[str, ...]
    calibration_run_ids: tuple[str, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnalysisSpec":
        data = dict(value)
        data["input_run_ids"] = tuple(data.get("input_run_ids", ()))
        data["calibration_run_ids"] = tuple(data.get("calibration_run_ids", ()))
        return cls(**data)


@dataclass(frozen=True)
class ExperimentManifest:
    """Immutable experimental design, including execution and analysis plans."""

    experiment_id: str
    created_at: str
    random_seed: int
    runs: tuple[RunSpec, ...]
    analyses: tuple[AnalysisSpec, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        run_ids = [run.run_id for run in self.runs]
        analysis_ids = [analysis.analysis_id for analysis in self.analyses]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("manifest contains duplicate run_id values")
        if len(analysis_ids) != len(set(analysis_ids)):
            raise ValueError("manifest contains duplicate analysis_id values")
        known = set(run_ids)
        for run in self.runs:
            missing = set(run.dependencies) - known
            if missing:
                raise ValueError(f"run {run.run_id} has unknown dependencies: {sorted(missing)}")
        for analysis in self.analyses:
            referenced = set(analysis.input_run_ids) | set(analysis.calibration_run_ids)
            missing = referenced - known
            if missing:
                raise ValueError(
                    f"analysis {analysis.analysis_id} references unknown runs: {sorted(missing)}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "created_at": self.created_at,
            "random_seed": self.random_seed,
            "metadata": _plain(dict(self.metadata)),
            "runs": [run.to_dict() for run in self.runs],
            "analyses": [analysis.to_dict() for analysis in self.analyses],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExperimentManifest":
        return cls(
            schema_version=str(value["schema_version"]),
            experiment_id=str(value["experiment_id"]),
            created_at=str(value["created_at"]),
            random_seed=int(value["random_seed"]),
            metadata=dict(value.get("metadata", {})),
            runs=tuple(RunSpec.from_dict(run) for run in value.get("runs", [])),
            analyses=tuple(
                AnalysisSpec.from_dict(analysis) for analysis in value.get("analyses", [])
            ),
        )


@dataclass(frozen=True)
class ResultRecord:
    """One append-only terminal result for a run attempt."""

    run_id: str
    status: ResultStatus
    attempt: int = 1
    recorded_at: str = field(default_factory=utc_now)
    backend_job_id: str | None = None
    shots_completed: int | None = None
    counts: Mapping[str, float] | None = None
    expectation: float | None = None
    standard_error: float | None = None
    physical_qubits: tuple[int, ...] = ()
    calibration_snapshot_id: str | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    artifacts: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_estimate(self)
        object.__setattr__(self, 'attempt', _integer(self.attempt, 'attempt', 1))
        if self.shots_completed is not None:
            object.__setattr__(self, 'shots_completed', _integer(self.shots_completed, 'shots_completed'))
        if self.counts is not None:
            object.__setattr__(self, 'counts', canonical_counts(self.counts))
        if self.status == "failed" and not self.error:
            raise ValueError("failed records require an error message")

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ResultRecord":
        data = dict(value)
        data["physical_qubits"] = tuple(data.get("physical_qubits", ()))
        return cls(**data)


@dataclass(frozen=True)
class AnalysisResultRecord:
    """One append-only terminal result from a mitigation analysis."""

    analysis_id: str
    status: ResultStatus
    attempt: int = 1
    recorded_at: str = field(default_factory=utc_now)
    expectation: float | None = None
    standard_error: float | None = None
    distribution: Mapping[str, float] | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    artifacts: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_estimate(self)
        object.__setattr__(self, 'attempt', _integer(self.attempt, 'attempt', 1))
        if self.distribution is not None:
            probabilities = canonical_counts(self.distribution)
            if not math.isclose(math.fsum(probabilities.values()), 1.0, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError('Analysis distribution must be normalized to one; counts are a different result type.')
            object.__setattr__(self, 'distribution', probabilities)
        if self.status == "failed" and not self.error:
            raise ValueError("failed records require an error message")

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnalysisResultRecord":
        return cls(**dict(value))
