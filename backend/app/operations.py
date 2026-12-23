"""Bounded operational counters and verification of the existing release registry."""

import json
from collections import Counter
from threading import Lock

from sqlalchemy import func, select, text, update

from freshmind.data.acquisition import sha256
from freshmind.optimization.calibration import LSTM, RIDGE
from freshmind.reconstruction.loading import verify_artifact

from .models import (
    ExplanationSummary,
    Forecast,
    ModelVersion,
    Publication,
    RecommendationSummary,
)


class Metrics:
    def __init__(self):
        self.lock = Lock()
        self.counts = Counter()
        self.duration = Counter()

    def record(self, category, milliseconds=0):
        if category not in {
            "api_ok",
            "api_client_error",
            "api_server_error",
            "auth_failure",
            "copilot",
            "retrieval",
            "provider_error",
            "tool_error",
        }:
            raise ValueError("Unknown operational metric")
        with self.lock:
            self.counts[category] += 1
            self.duration[category] += round(milliseconds, 3)

    def snapshot(self):
        with self.lock:
            return {
                key: {"count": count, "total_ms": self.duration[key]}
                for key, count in self.counts.items()
            }


def validate_membership(counts, recommendations, explanations):
    if (
        dict(counts) != {"A": 50000, "DL-B": 50000}
        or recommendations != 100000
        or explanations != 100000
    ):
        raise ValueError("Incomplete forecast release membership")


def verify_release(session, artifacts, activate=False):
    identity = artifacts.explanation_manifest["identity"]
    models = {}
    for code, path, key in (
        ("A", RIDGE, "ridge_sha256"),
        ("DL-B", LSTM, "lstm_sha256"),
    ):
        folder = artifacts.root / path
        manifest = verify_artifact(folder)
        checksum = sha256(folder / "manifest.json")
        if checksum != identity[key]:
            raise ValueError("Model bundle version mismatch")
        models[code] = dict(
            manifest_sha256=checksum,
            artifact_checksums=manifest["physical"],
            configuration=(
                json.loads((folder / "model.json").read_text())["hyperparameters"]
                if code == "A"
                else manifest["identity"]["config"]
            ),
            model_family="Ridge regression" if code == "A" else "LSTM",
            training_rows=manifest["training_rows"],
            training_policy=manifest["training_policy"],
            evaluation_scope="Historical chronological development; unlabeled June 6 forecast",
        )
    publication = session.get(Publication, artifacts.publication_id)
    if (
        not publication
        or publication.provenance["explanations"] != identity
        or publication.calibration_version != identity["calibration_sha256"]
    ):
        raise ValueError("Artifact and database publication mismatch")
    counts = session.execute(
        select(Forecast.model, func.count())
        .where(Forecast.publication_id == publication.id)
        .group_by(Forecast.model)
    ).all()
    summary_counts = []
    for model in (RecommendationSummary, ExplanationSummary):
        summary_counts.append(
            session.scalar(
                select(func.count())
                .select_from(model)
                .join(Forecast, model.forecast_id == Forecast.id)
                .where(Forecast.publication_id == publication.id)
            )
        )
    validate_membership(counts, *summary_counts)
    versions = (
        session.execute(
            select(ModelVersion)
            .join(Forecast, Forecast.model_version == ModelVersion.id)
            .where(Forecast.publication_id == publication.id)
            .distinct()
        )
        .scalars()
        .all()
    )
    for version in versions:
        models[version.code].update(
            model_version=version.id,
            training_cutoff=str(version.training_cutoff),
            schema=version.feature_schema,
        )
    if activate:
        session.execute(text("SELECT pg_advisory_xact_lock(1300606)"))
        session.execute(
            update(Publication).where(Publication.active.is_(True)).values(active=False)
        )
        publication.active = True
    return dict(
        publication=publication.id,
        active=publication.active,
        dataset_revision=publication.dataset_revision,
        forecast_date=str(publication.forecast_date),
        calibration_version=publication.calibration_version,
        reconstruction_version=identity["reconstruction_sha256"],
        models=models,
        membership=dict(counts),
        verified=True,
    )
