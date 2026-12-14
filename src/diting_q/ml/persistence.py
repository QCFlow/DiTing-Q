# SPDX-License-Identifier: GPL-3.0-only
"""Explicit, version-checked persistence for locally trained sklearn models.

Dataset interchange uses JSON (dataset.py). Estimator persistence uses pickle
and must only be loaded from trusted files in a matching sklearn environment.
See https://scikit-learn.org/stable/model_persistence.html .
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import pickle
import platform

from .features import ERROR_GATES_2666, feature_names

MODEL_FORMAT = "diting-q-ml-model/1.0"
_LEGACY_MODEL_FORMAT = "myqem-ml-model/1.0"
_PREVIOUS_PACKAGE = __package__.split(".")[0] + "em"
_MODEL_FORMATS = {MODEL_FORMAT, _LEGACY_MODEL_FORMAT,
                  MODEL_FORMAT.replace("-q-", "-qem-")}


class _TrustedModelUnpickler(pickle.Unpickler):
    """Resolve pre-rename class paths only after the explicit trust check."""

    def find_class(self, module, name):
        if module == "myQEM" or module.startswith("myQEM."):
            module = "diting_q" + module[len("myQEM"):]
        elif module == _PREVIOUS_PACKAGE or module.startswith(_PREVIOUS_PACKAGE + "."):
            module = "diting_q" + module[len(_PREVIOUS_PACKAGE):]
        return super().find_class(module, name)


def _migrate_model_attributes(model):
    """Rename old estimator metadata in memory; never rewrite the source file."""
    for name in list(vars(model)):
        for prefix in ("myqem_", _PREVIOUS_PACKAGE + "_"):
            if name.startswith(prefix):
                renamed = "diting_q_" + name[len(prefix):]
                if not hasattr(model, renamed):
                    setattr(model, renamed, getattr(model, name))
                delattr(model, name)
                break


def _versions():
    result = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "qiskit"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def save_model(model, path: str | Path) -> Path:
    """Save a model bundle and human-readable ``<path>.json`` schema metadata."""
    if not callable(getattr(model, "predict", None)) or not hasattr(model, "diting_q_feature_set_"):
        raise TypeError("Expected a model trained by DiTing-Q (with feature metadata).")
    metadata = {"format": MODEL_FORMAT, "versions": _versions(),
                "feature_set": model.diting_q_feature_set_, "error_gates": list(model.diting_q_error_gates_),
                "feature_names": list(model.diting_q_feature_names_),
                "training_fingerprints": list(model.diting_q_training_fingerprints_),
                "training_groups": list(getattr(model, "diting_q_training_groups_", ())),
                "training_target": getattr(model, "diting_q_training_target_", "ideal_probability"),
                "probability_constraint": getattr(model, "diting_q_probability_constraint_", "normalize"),
                "num_training_rows": getattr(model, "diting_q_num_training_rows_", None)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"metadata": metadata, "model": model}, protocol=5))
    Path(str(path) + ".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_model(path: str | Path, *, trusted: bool = False):
    """Load an explicitly trusted DiTing-Q bundle; reject mismatching sklearn.

    Setting trusted=True is required at the call site, never a runtime prompt.
    This is an API boundary, not a claim that pickle validation makes it safe.
    """
    if not trusted:
        raise ValueError("Pickle models require trusted=True; load only your own/trusted files.")
    with Path(path).open("rb") as handle:
        bundle = _TrustedModelUnpickler(handle).load()
    if not isinstance(bundle, dict) or bundle.get("metadata", {}).get("format") not in _MODEL_FORMATS:
        raise ValueError("Unsupported model bundle; use load_legacy_model for a bare estimator.")
    metadata, model = bundle["metadata"], bundle["model"]
    if metadata["versions"].get("scikit-learn") != _versions().get("scikit-learn"):
        raise ValueError("scikit-learn version differs from the saved model; use the original environment or retrain.")
    names = feature_names(metadata["feature_set"], metadata["error_gates"])
    if tuple(metadata["feature_names"]) != names or getattr(model, "n_features_in_", len(names)) != len(names):
        raise ValueError("Model feature schema is inconsistent.")
    _migrate_model_attributes(model)
    model.diting_q_feature_set_ = metadata["feature_set"]
    model.diting_q_error_gates_ = tuple(metadata["error_gates"])
    model.diting_q_feature_names_ = names
    model.diting_q_training_fingerprints_ = tuple(metadata["training_fingerprints"])
    model.diting_q_training_groups_ = tuple(metadata.get("training_groups", ()))
    model.diting_q_training_target_ = metadata.get("training_target", "ideal_probability")
    model.diting_q_probability_constraint_ = metadata.get("probability_constraint", "normalize")
    model.diting_q_num_training_rows_ = metadata.get("num_training_rows")
    if model.diting_q_training_target_ not in {"ideal_probability", "residual"}:
        raise ValueError("Unknown model training target.")
    if model.diting_q_probability_constraint_ not in {"normalize", "simplex"}:
        raise ValueError("Unknown model probability constraint.")
    return model


def load_legacy_model(path: str | Path, *, feature_set: str, error_gates=ERROR_GATES_2666, trusted=False):
    """Import a trusted bare .pk estimator with an explicitly declared schema.

    Use the sklearn version that created the file. Five error channels must be
    supplied in the original properties['gates_set'] order. Models trained with
    synthetic calibration or fabricated fallback errors are best retrained with
    matching real snapshots. Training-circuit provenance is unknown here.
    """
    if not trusted:
        raise ValueError("Legacy pickle models require trusted=True.")
    names = feature_names(feature_set, error_gates)
    with Path(path).open("rb") as handle:
        model = _TrustedModelUnpickler(handle).load()
    if not callable(getattr(model, "predict", None)) or getattr(model, "n_features_in_", None) != len(names):
        raise ValueError("Legacy model does not match the declared feature schema.")
    _migrate_model_attributes(model)
    model.diting_q_feature_set_ = feature_set
    model.diting_q_error_gates_ = tuple(error_gates)
    model.diting_q_feature_names_ = names
    model.diting_q_training_fingerprints_ = ()
    return model
