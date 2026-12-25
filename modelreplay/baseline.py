"""Baseline RandomForestRegressor pipeline, Isolation Forest auxiliary scorer, and trusted persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from modelreplay.data import (
    DatasetSchema,
    DatasetSplits,
    build_reference_profile,
)


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "baseline"


class BaselineArtifactError(RuntimeError):
    """Raised when a baseline artifact is missing, corrupt, or untrusted."""


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract purely past-known calendar features from an ISO date column."""

    def __init__(self, date_column: str) -> None:
        self.date_column = date_column

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DateFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            raw = X[self.date_column]
        else:
            raw = pd.Series(np.asarray(X).ravel())
        dt = pd.to_datetime(raw, errors="coerce")
        doy = dt.dt.day_of_year.to_numpy(dtype=float)
        month = dt.dt.month.to_numpy(dtype=float)
        dow = dt.dt.day_of_week.to_numpy(dtype=float)
        sin_doy = np.sin(2.0 * np.pi * doy / 365.25)
        cos_doy = np.cos(2.0 * np.pi * doy / 365.25)
        return np.column_stack([month, dow, sin_doy, cos_doy])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(["date_month", "date_dow", "date_doy_sin", "date_doy_cos"], dtype=object)


@dataclass
class BaselineArtifact:
    pipeline: Pipeline
    isolation_forest: IsolationForest
    schema: DatasetSchema
    reference_profile: dict[str, Any]
    split_metadata: dict[str, Any]
    baseline_metrics: dict[str, dict[str, float]]
    feature_importances: list[dict[str, Any]]
    isolation_reference: dict[str, float]
    model_hash: str
    created_at: str
    seed: int
    model_version: str = "rf-baseline-v1"
    is_frozen: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


def _compute_regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_arr, pred_arr)),
        "rmse": float(root_mean_squared_error(y_arr, pred_arr)),
        "r2": float(r2_score(y_arr, pred_arr)),
        "n_rows": int(len(y_arr)),
    }


def _aggregate_feature_importances(
    pipeline: Pipeline,
    schema: DatasetSchema,
) -> list[dict[str, Any]]:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model: RandomForestRegressor = pipeline.named_steps["regressor"]
    importances = model.feature_importances_

    grouped: dict[str, float] = {}
    idx = 0

    for col_name in schema.numeric_features:
        # One transformed column per numeric feature
        grouped[col_name] = grouped.get(col_name, 0.0) + float(importances[idx])
        idx += 1

    if schema.categorical_features:
        cat_pipe = preprocessor.named_transformers_["categorical"]
        ohe: OneHotEncoder = cat_pipe.named_steps["encoder"]
        for cat_col, categories in zip(schema.categorical_features, ohe.categories_):
            n_cats = len(categories)
            grouped[cat_col] = float(np.sum(importances[idx : idx + n_cats]))
            idx += n_cats

    if schema.date_column:
        grouped[schema.date_column] = float(np.sum(importances[idx : idx + 4]))
        idx += 4

    ranked = [
        {"feature": feat, "importance": round(val, 6)}
        for feat, val in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    ]
    return ranked


def build_preprocessor(schema: DatasetSchema) -> ColumnTransformer:
    """Construct an unfitted sklearn ColumnTransformer for the schema."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if schema.numeric_features:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )
        transformers.append(("numeric", num_pipe, list(schema.numeric_features)))

    if schema.categorical_features:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", cat_pipe, list(schema.categorical_features)))

    if schema.date_column:
        date_pipe = Pipeline(
            steps=[
                ("extractor", DateFeatureExtractor(schema.date_column)),
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )
        transformers.append(("date", date_pipe, [schema.date_column]))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_baseline_model(
    splits: DatasetSplits,
    schema: DatasetSchema,
    seed: int = 42,
    n_estimators: int = 160,
    max_depth: int = 16,
    min_samples_leaf: int = 2,
) -> BaselineArtifact:
    """Fit preprocessor, RandomForestRegressor, and IsolationForest strictly on training data."""
    preprocessor = build_preprocessor(schema)
    regressor = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=seed,
        n_jobs=-1,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )

    # Fit ONLY on training features and labels
    pipeline.fit(splits.X_train, splits.y_train)

    # Auxiliary Isolation Forest fitted ONLY on clean transformed training features
    X_train_encoded = pipeline.named_steps["preprocessor"].transform(splits.X_train)
    iso_forest = IsolationForest(
        n_estimators=120,
        contamination=0.03,
        random_state=seed,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_encoded)
    train_iso_scores = iso_forest.decision_function(X_train_encoded)
    train_iso_preds = iso_forest.predict(X_train_encoded)

    reference_profile = build_reference_profile(splits.X_train, schema)

    baseline_metrics = {
        "train": _compute_regression_metrics(splits.y_train, pipeline.predict(splits.X_train)),
        "validation": _compute_regression_metrics(splits.y_val, pipeline.predict(splits.X_val)),
        "test": _compute_regression_metrics(splits.y_test, pipeline.predict(splits.X_test)),
    }

    feature_importances = _aggregate_feature_importances(pipeline, schema)
    created_at = datetime.now(timezone.utc).isoformat()
    fingerprint_payload = json.dumps(
        {
            "dataset_hash": splits.split_metadata.get("dataset_hash"),
            "seed": seed,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "train_rows": len(splits.X_train),
            "test_mae": round(baseline_metrics["test"]["mae"], 6),
        },
        sort_keys=True,
    ).encode("utf-8")
    model_hash = hashlib.sha256(fingerprint_payload).hexdigest()[:16]

    return BaselineArtifact(
        pipeline=pipeline,
        isolation_forest=iso_forest,
        schema=schema,
        reference_profile=reference_profile,
        split_metadata=splits.split_metadata,
        baseline_metrics=baseline_metrics,
        feature_importances=feature_importances,
        isolation_reference={
            "train_anomaly_rate": float(np.mean(train_iso_preds == -1)),
            "train_score_q01": float(np.quantile(train_iso_scores, 0.01)),
            "train_score_q05": float(np.quantile(train_iso_scores, 0.05)),
            "train_score_median": float(np.median(train_iso_scores)),
        },
        model_hash=model_hash,
        created_at=created_at,
        seed=seed,
        is_frozen=True,
        metadata={
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
        },
    )


def predict_with_frozen_model(artifact: BaselineArtifact, X: pd.DataFrame) -> np.ndarray:
    """Run inference with the frozen pipeline on a feature DataFrame without mutating it."""
    if not artifact.is_frozen:
        raise BaselineArtifactError("Model artifact is not marked frozen.")
    required = artifact.schema.model_input_columns
    missing = [c for c in required if c not in X.columns]
    if missing:
        raise ValueError(f"Input features missing required model columns: {missing}")
    preds = artifact.pipeline.predict(X[required])
    return np.asarray(preds, dtype=float)


def score_row_anomalies(artifact: BaselineArtifact, X: pd.DataFrame) -> dict[str, Any]:
    """Compute auxiliary Isolation Forest row-level anomaly signals."""
    required = artifact.schema.model_input_columns
    X_encoded = artifact.pipeline.named_steps["preprocessor"].transform(X[required])
    preds = artifact.isolation_forest.predict(X_encoded)
    scores = artifact.isolation_forest.decision_function(X_encoded)
    anomaly_mask = preds == -1
    return {
        "anomaly_rate": float(np.mean(anomaly_mask)) if len(anomaly_mask) > 0 else 0.0,
        "anomaly_count": int(np.sum(anomaly_mask)),
        "total_rows": int(len(anomaly_mask)),
        "anomaly_indices": np.where(anomaly_mask)[0].tolist(),
        "median_decision_score": float(np.median(scores)) if len(scores) > 0 else 0.0,
        "min_decision_score": float(np.min(scores)) if len(scores) > 0 else 0.0,
        "train_baseline_anomaly_rate": float(artifact.isolation_reference.get("train_anomaly_rate", 0.03)),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_baseline_artifact(
    artifact: BaselineArtifact,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
) -> Path:
    """Persist locally generated baseline artifact plus SHA-256 manifest for integrity checks."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "baseline_bundle.joblib"
    manifest_path = out_dir / "baseline_manifest.json"

    joblib.dump(artifact, bundle_path)
    bundle_sha = _sha256_file(bundle_path)
    manifest = {
        "model_hash": artifact.model_hash,
        "model_version": artifact.model_version,
        "created_at": artifact.created_at,
        "seed": artifact.seed,
        "dataset_hash": artifact.split_metadata.get("dataset_hash"),
        "bundle_file": bundle_path.name,
        "bundle_sha256": bundle_sha,
        "baseline_metrics": artifact.baseline_metrics,
        "split_metadata": artifact.split_metadata,
        "schema_name": artifact.schema.dataset_name,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_path


def load_baseline_artifact(
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    allowed_root: Path | str | None = None,
) -> BaselineArtifact:
    """Load only locally generated baseline artifacts verified against their SHA-256 manifest."""
    out_dir = Path(artifact_dir).resolve()
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        if root not in out_dir.parents and out_dir != root:
            raise BaselineArtifactError("Refusing to load model artifact outside trusted artifact directory.")

    bundle_path = out_dir / "baseline_bundle.joblib"
    manifest_path = out_dir / "baseline_manifest.json"
    if not bundle_path.exists() or not manifest_path.exists():
        raise BaselineArtifactError(
            "No saved baseline model found. Train a baseline model first."
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sha = manifest["bundle_sha256"]
    except Exception as exc:
        raise BaselineArtifactError(f"Baseline manifest is unreadable or corrupt: {exc}") from exc

    actual_sha = _sha256_file(bundle_path)
    if actual_sha != expected_sha:
        raise BaselineArtifactError(
            "Baseline artifact checksum mismatch; refusing to load potentially tampered file."
        )

    loaded = joblib.load(bundle_path)
    if not isinstance(loaded, BaselineArtifact):
        raise BaselineArtifactError("Loaded file is not a valid ModelReplay BaselineArtifact.")
    return loaded
