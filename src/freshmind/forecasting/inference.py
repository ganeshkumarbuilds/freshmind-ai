"""Checksum-verified local model bundles and strict batch inference."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from freshmind.data.acquisition import sha256
from freshmind.preprocessing.loading import REVISION

MODEL_BUNDLE_VERSION = "1"


def feature_fingerprint(feature_names):
    encoded = json.dumps(list(feature_names), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ModelBundle:
    estimator: object
    metadata: dict


def save_bundle(estimator, artifact_path, metadata):
    artifact_path = Path(artifact_path)
    metadata_path = artifact_path.with_suffix(".json")
    joblib.dump(estimator, artifact_path, compress=3)
    record = dict(metadata)
    record.update(
        bundle_version=MODEL_BUNDLE_VERSION,
        artifact_name=artifact_path.name,
        artifact_sha256=sha256(artifact_path),
        feature_fingerprint=feature_fingerprint(record["feature_names"]),
    )
    metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return metadata_path


def load_bundle(artifact_path, expected_feature_names, expected_scope=None):
    artifact_path = Path(artifact_path)
    metadata_path = artifact_path.with_suffix(".json")
    if artifact_path.is_symlink() or metadata_path.is_symlink():
        raise ValueError("Model bundle paths must not be symbolic links")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_names = tuple(expected_feature_names)
    if expected_scope is not None and metadata.get("scope") != expected_scope:
        raise ValueError("Model scope mismatch")
    if (
        metadata.get("bundle_version") != MODEL_BUNDLE_VERSION
        or metadata.get("artifact_name") != artifact_path.name
        or metadata.get("dataset_revision") != REVISION
        or metadata.get("feature_schema_version") != "1.0"
        or metadata.get("feature_names") != list(expected_names)
        or metadata.get("feature_fingerprint") != feature_fingerprint(expected_names)
        or sha256(artifact_path) != metadata.get("artifact_sha256")
    ):
        raise ValueError("Incompatible or corrupted model artifact")
    estimator = joblib.load(artifact_path)
    if not callable(getattr(estimator, "predict", None)):
        raise ValueError("Model artifact does not implement prediction")
    return ModelBundle(estimator, metadata)


def predict_batch(bundle, features, *, batch_size=8192):
    expected = tuple(bundle.metadata["feature_names"])
    if tuple(features.columns) != expected or not features.columns.is_unique:
        raise ValueError("Inference feature names or order do not match the model")
    if batch_size < 1:
        raise ValueError("Prediction batch size must be positive")
    raw = np.empty(len(features), dtype=float)
    for start in range(0, len(features), batch_size):
        stop = min(start + batch_size, len(features))
        try:
            matrix = features.iloc[start:stop].to_numpy(
                dtype=np.float32, na_value=np.nan
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Inference predictors must be numeric") from exc
        if np.isinf(matrix).any():
            raise ValueError("Inference predictors contain infinite values")
        block = np.asarray(bundle.estimator.predict(matrix), dtype=float)
        if block.shape != (stop - start,) or not np.isfinite(block).all():
            raise ValueError("Model returned invalid predictions")
        raw[start:stop] = block
    clipped = raw < 0
    return np.maximum(raw, 0), clipped
