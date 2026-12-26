"""SQLite experiment history persistence and reproducible JSON/CSV report exports."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import io
import json
from pathlib import Path
import re
import secrets
import sqlite3
from typing import Any
import uuid

import pandas as pd


DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "modelreplay.db"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "reports"
DEFAULT_UPLOADS_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "uploads"


class StorageError(RuntimeError):
    """Raised when experiment history storage cannot be read or written."""


class AuthError(ValueError):
    """Raised when user registration or authentication fails."""


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    path = Path(db_path)
    try:
        with closing(_connect(path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    email TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    model_hash TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    evaluation_split TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    scenario TEXT NOT NULL,
                    target_feature TEXT,
                    severity_label TEXT,
                    has_labels INTEGER NOT NULL,
                    clean_mae REAL,
                    corrupted_mae REAL,
                    repaired_mae REAL,
                    recovery_pct REAL,
                    recommended_candidate_id TEXT,
                    recommendation_outcome TEXT NOT NULL,
                    overall_diagnosis_status TEXT NOT NULL,
                    runtime_seconds REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploaded_datasets (
                    dataset_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT '',
                    file_name TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    target_column TEXT NOT NULL,
                    date_column TEXT,
                    seed INTEGER NOT NULL,
                    row_count INTEGER NOT NULL,
                    column_count INTEGER NOT NULL,
                    schema_json TEXT NOT NULL,
                    validation_json TEXT NOT NULL DEFAULT '{}',
                    file_path TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    last_analyzed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    active_dataset_id TEXT,
                    detail_dataset_id TEXT,
                    last_page TEXT NOT NULL DEFAULT 'Dataset & Baseline',
                    theme TEXT NOT NULL DEFAULT 'light',
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )
            _ensure_column(conn, "experiment_runs", "user_id", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "experiment_runs", "dataset_id", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "uploaded_datasets", "user_id", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "uploaded_datasets", "validation_json", "TEXT NOT NULL DEFAULT '{}'")
            _ensure_column(conn, "uploaded_datasets", "baseline_model_hash", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "uploaded_datasets", "baseline_model_version", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "uploaded_datasets", "baseline_created_at", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "auth_sessions", "detail_run_id", "TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_visual_artifacts (
                    run_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT '',
                    dataset_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    visual_json TEXT NOT NULL
                )
                """
            )
            conn.commit()
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Experiment database '{path}' is unreadable or corrupted: {exc}") from exc


def build_run_record(
    *,
    dataset_hash: str,
    model_hash: str,
    model_version: str,
    evaluation_split: str,
    seed: int,
    incident_config: dict[str, Any],
    diagnosis_dict: dict[str, Any],
    policy_dict: dict[str, Any],
    evaluation_dict: dict[str, Any],
    user_id: str = "",
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """Assemble a complete reproducible JSON-serializable experiment record."""
    run_id = f"mr_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    created_at = datetime.now(timezone.utc).isoformat()

    rec_id = evaluation_dict.get("recommended_candidate_id")
    repaired_mae = None
    recovery_pct = None
    for cand in evaluation_dict.get("candidate_evaluations", []):
        if cand.get("candidate_id") == rec_id:
            repaired_mae = cand.get("metrics", {}).get("mae")
            recovery_pct = cand.get("metrics", {}).get("recovery_pct")
            break

    clean_mae = (evaluation_dict.get("clean_metrics") or {}).get("mae")
    corrupted_mae = (evaluation_dict.get("corrupted_metrics") or {}).get("mae")

    return {
        "run_id": run_id,
        "user_id": str(user_id),
        "dataset_id": str(dataset_id or ""),
        "created_at": created_at,
        "dataset_hash": dataset_hash,
        "model_hash": model_hash,
        "model_version": model_version,
        "evaluation_split": evaluation_split,
        "seed": int(seed),
        "incident_config": incident_config,
        "diagnosis": diagnosis_dict,
        "repair_policy": policy_dict,
        "evaluation": evaluation_dict,
        "summary": {
            "scenario": incident_config.get("scenario", "unknown"),
            "target_feature": incident_config.get("target_feature"),
            "severity_label": incident_config.get("severity_label", ""),
            "has_labels": bool(evaluation_dict.get("has_labels", False)),
            "clean_mae": clean_mae,
            "corrupted_mae": corrupted_mae,
            "repaired_mae": repaired_mae,
            "recovery_pct": recovery_pct,
            "recommended_candidate_id": rec_id,
            "recommendation_outcome": evaluation_dict.get("recommendation_outcome", "unknown"),
            "overall_diagnosis_status": diagnosis_dict.get("overall_status", "unknown"),
            "runtime_seconds": float(evaluation_dict.get("runtime_seconds", 0.0)),
        },
    }


def save_run(
    record: dict[str, Any],
    db_path: Path | str = DEFAULT_DB_PATH,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> Path:
    """Persist run record in SQLite and write JSON artifact."""
    path = Path(db_path)
    init_db(path)
    s = record["summary"]
    payload_str = json.dumps(record, indent=2)
    owner_id = str(record.get("user_id", ""))
    dataset_id = str(record.get("dataset_id", ""))

    try:
        with closing(_connect(path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_runs (
                    run_id, user_id, dataset_id, created_at, dataset_hash, model_hash, model_version,
                    evaluation_split, seed, scenario, target_feature, severity_label,
                    has_labels, clean_mae, corrupted_mae, repaired_mae, recovery_pct,
                    recommended_candidate_id, recommendation_outcome, overall_diagnosis_status,
                    runtime_seconds, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["run_id"],
                    owner_id,
                    dataset_id,
                    record["created_at"],
                    record["dataset_hash"],
                    record["model_hash"],
                    record["model_version"],
                    record["evaluation_split"],
                    int(record["seed"]),
                    s["scenario"],
                    s["target_feature"],
                    s["severity_label"],
                    1 if s["has_labels"] else 0,
                    s["clean_mae"],
                    s["corrupted_mae"],
                    s["repaired_mae"],
                    s["recovery_pct"],
                    s["recommended_candidate_id"],
                    s["recommendation_outcome"],
                    s["overall_diagnosis_status"],
                    float(s["runtime_seconds"]),
                    payload_str,
                ),
            )
            conn.commit()
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Failed to save run to SQLite: {exc}") from exc

    r_dir = Path(reports_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    report_path = r_dir / f"{record['run_id']}.json"
    report_path.write_text(payload_str, encoding="utf-8")
    return report_path


def list_runs(
    db_path: Path | str = DEFAULT_DB_PATH,
    limit: int = 100,
    user_id: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Load saved run records safely; returns (records, error_message)."""
    path = Path(db_path)
    if not path.exists():
        return [], None
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT dataset_id, payload_json FROM experiment_runs
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (str(user_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT dataset_id, payload_json FROM experiment_runs
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        records = []
        for row in rows:
            rec = json.loads(row["payload_json"])
            row_ds_id = str(row["dataset_id"] or "")
            if row_ds_id and not rec.get("dataset_id"):
                rec["dataset_id"] = row_ds_id
            records.append(rec)
        return records, None
    except (StorageError, sqlite3.DatabaseError, json.JSONDecodeError, KeyError) as exc:
        return [], f"Experiment history database '{path.name}' is corrupted or unreadable: {exc}"


def get_run(
    run_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    path = Path(db_path)
    if not path.exists():
        return None
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                row = conn.execute(
                    "SELECT dataset_id, payload_json FROM experiment_runs WHERE run_id = ? AND user_id = ?",
                    (run_id, str(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT dataset_id, payload_json FROM experiment_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
        if not row:
            return None
        rec = json.loads(row["payload_json"])
        row_ds_id = str(row["dataset_id"] or "")
        if row_ds_id and not rec.get("dataset_id"):
            rec["dataset_id"] = row_ds_id
        return rec
    except (StorageError, sqlite3.DatabaseError, json.JSONDecodeError):
        return None


def save_run_visual_artifacts(
    run_id: str,
    visual_data: dict[str, Any],
    *,
    user_id: str = "",
    dataset_id: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist lightweight visual plot arrays for a saved run without touching report JSON."""
    path = Path(db_path)
    init_db(path)
    now_iso = datetime.now(timezone.utc).isoformat()
    payload_str = json.dumps(visual_data)
    try:
        with closing(_connect(path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_visual_artifacts (
                    run_id, user_id, dataset_id, created_at, visual_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (str(run_id), str(user_id), str(dataset_id), now_iso, payload_str),
            )
            conn.commit()
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Failed to save run visual artifacts: {exc}") from exc


def get_run_visual_artifacts(
    run_id: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    """Load persisted workflow plot arrays for a saved run, if available."""
    path = Path(db_path)
    if not path.exists():
        return None
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                row = conn.execute(
                    "SELECT visual_json FROM experiment_visual_artifacts WHERE run_id = ? AND user_id = ?",
                    (str(run_id), str(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT visual_json FROM experiment_visual_artifacts WHERE run_id = ?",
                    (str(run_id),),
                ).fetchone()
        return json.loads(row["visual_json"]) if row else None
    except (StorageError, sqlite3.DatabaseError, json.JSONDecodeError):
        return None


def reset_corrupted_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path | None:
    """Back up a corrupted database file and initialize a fresh empty database."""
    path = Path(db_path)
    backup_path = None
    if path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = path.with_name(f"{path.stem}.corrupt_{stamp}{path.suffix}")
        path.replace(backup_path)
    init_db(path)
    return backup_path


def export_report_json_bytes(record: dict[str, Any]) -> bytes:
    return json.dumps(record, indent=2).encode("utf-8")


def export_report_csv_bytes(record: dict[str, Any]) -> bytes:
    """Export a clean tabular summary of run metadata and candidate outcomes as CSV."""
    s = record["summary"]
    eval_data = record["evaluation"]
    det = eval_data.get("detector_scores", {}).get("column_level", {})

    rows = []
    candidates = eval_data.get("candidate_evaluations", [])
    if not candidates:
        candidates = [{"candidate_id": "none", "status": "none", "recommended": False, "metrics": {}}]

    for cand in candidates:
        m = cand.get("metrics", {})
        rows.append(
            {
                "run_id": record["run_id"],
                "created_at": record["created_at"],
                "dataset_hash": record["dataset_hash"],
                "model_hash": record["model_hash"],
                "evaluation_split": record["evaluation_split"],
                "seed": record["seed"],
                "scenario": s["scenario"],
                "target_feature": s["target_feature"],
                "severity_label": s["severity_label"],
                "diagnosis_status": s["overall_diagnosis_status"],
                "detector_precision": det.get("precision"),
                "detector_recall": det.get("recall"),
                "detector_fpr": det.get("false_positive_rate"),
                "has_labels": s["has_labels"],
                "clean_mae": s["clean_mae"],
                "corrupted_mae": s["corrupted_mae"],
                "candidate_id": cand.get("candidate_id"),
                "candidate_status": cand.get("status"),
                "recommended": cand.get("recommended"),
                "constraints_passed": cand.get("constraints_passed"),
                "rows_modified": cand.get("rows_modified"),
                "candidate_mae": m.get("mae"),
                "candidate_rmse": m.get("rmse"),
                "candidate_r2": m.get("r2"),
                "recovery_pct": m.get("recovery_pct"),
                "runtime_seconds": s["runtime_seconds"],
            }
        )

    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def build_dataset_profile_id(
    *,
    dataset_hash: str,
    target_column: str,
    date_column: str | None,
    seed: int,
    user_id: str = "",
) -> str:
    """Compute a deterministic profile ID for an uploaded CSV, user, and split/target setup."""
    payload = f"{user_id}|{dataset_hash}|{target_column}|{date_column or ''}|{int(seed)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _resolve_upload_path(uploads_dir: Path, filename: str) -> Path:
    root = uploads_dir.resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise StorageError("Refusing to access uploaded dataset outside trusted uploads directory.")
    return candidate


def _validate_hex_token(value: str, label: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{8,64}", value):
        raise StorageError(f"Invalid {label}: '{value}'.")
    return value


def save_uploaded_dataset(
    *,
    file_name: str,
    csv_bytes: bytes,
    dataset_hash: str,
    row_count: int,
    column_count: int,
    schema_dict: dict[str, Any],
    seed: int,
    validation_summary: dict[str, Any] | None = None,
    user_id: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
    uploads_dir: Path | str = DEFAULT_UPLOADS_DIR,
) -> dict[str, Any]:
    """Persist an uploaded CSV file and its validated profile metadata in SQLite."""
    safe_hash = _validate_hex_token(dataset_hash, "dataset_hash")
    safe_display_name = Path(file_name).name or f"{safe_hash}.csv"
    owner_id = str(user_id)
    target_column = str(schema_dict["target_column"])
    date_column = schema_dict.get("date_column")
    dataset_id = build_dataset_profile_id(
        dataset_hash=safe_hash,
        target_column=target_column,
        date_column=date_column,
        seed=seed,
        user_id=owner_id,
    )

    u_dir = Path(uploads_dir)
    u_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{safe_hash}.csv"
    target_path = _resolve_upload_path(u_dir, stored_filename)
    if not target_path.exists():
        target_path.write_bytes(csv_bytes)

    now_iso = datetime.now(timezone.utc).isoformat()
    schema_str = json.dumps(schema_dict, indent=2)
    validation_payload = dict(validation_summary or {})
    validation_payload.setdefault("status", "validated")
    validation_payload.setdefault("validated_at", now_iso)
    validation_payload.setdefault("row_count", int(row_count))
    validation_payload.setdefault("column_count", int(column_count))
    validation_payload.setdefault("dataset_hash", safe_hash)
    validation_str = json.dumps(validation_payload, indent=2)
    path = Path(db_path)
    init_db(path)

    try:
        with closing(_connect(path)) as conn:
            existing = conn.execute(
                """
                SELECT uploaded_at, baseline_model_hash, baseline_model_version, baseline_created_at
                FROM uploaded_datasets WHERE dataset_id = ?
                """,
                (dataset_id,),
            ).fetchone()
            uploaded_at = existing["uploaded_at"] if existing else now_iso
            base_hash = str(existing["baseline_model_hash"] or "") if existing else ""
            base_ver = str(existing["baseline_model_version"] or "") if existing else ""
            base_created = str(existing["baseline_created_at"] or "") if existing else ""
            conn.execute(
                """
                INSERT OR REPLACE INTO uploaded_datasets (
                    dataset_id, user_id, file_name, dataset_hash, target_column, date_column,
                    seed, row_count, column_count, schema_json, validation_json, file_path,
                    uploaded_at, last_analyzed_at,
                    baseline_model_hash, baseline_model_version, baseline_created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    owner_id,
                    safe_display_name,
                    safe_hash,
                    target_column,
                    date_column,
                    int(seed),
                    int(row_count),
                    int(column_count),
                    schema_str,
                    validation_str,
                    stored_filename,
                    uploaded_at,
                    now_iso,
                    base_hash,
                    base_ver,
                    base_created,
                ),
            )
            conn.commit()
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Failed to save uploaded dataset metadata: {exc}") from exc

    return {
        "dataset_id": dataset_id,
        "user_id": owner_id,
        "file_name": safe_display_name,
        "dataset_hash": safe_hash,
        "target_column": target_column,
        "date_column": date_column,
        "seed": int(seed),
        "row_count": int(row_count),
        "column_count": int(column_count),
        "schema": schema_dict,
        "validation_summary": validation_payload,
        "file_path": stored_filename,
        "uploaded_at": uploaded_at,
        "last_analyzed_at": now_iso,
        "baseline_model_hash": base_hash,
        "baseline_model_version": base_ver,
        "baseline_created_at": base_created,
    }


def _row_to_dataset_record(row: sqlite3.Row) -> dict[str, Any]:
    keys = row.keys()
    raw_val = row["validation_json"] if "validation_json" in keys else "{}"
    validation_summary = json.loads(raw_val) if raw_val else {}
    return {
        "dataset_id": row["dataset_id"],
        "user_id": row["user_id"],
        "file_name": row["file_name"],
        "dataset_hash": row["dataset_hash"],
        "target_column": row["target_column"],
        "date_column": row["date_column"],
        "seed": int(row["seed"]),
        "row_count": int(row["row_count"]),
        "column_count": int(row["column_count"]),
        "schema": json.loads(row["schema_json"]),
        "validation_summary": validation_summary,
        "file_path": row["file_path"],
        "uploaded_at": row["uploaded_at"],
        "last_analyzed_at": row["last_analyzed_at"],
        "baseline_model_hash": str(row["baseline_model_hash"] or "") if "baseline_model_hash" in keys else "",
        "baseline_model_version": str(row["baseline_model_version"] or "") if "baseline_model_version" in keys else "",
        "baseline_created_at": str(row["baseline_created_at"] or "") if "baseline_created_at" in keys else "",
    }


def list_uploaded_datasets(
    db_path: Path | str = DEFAULT_DB_PATH,
    limit: int = 200,
    user_id: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Load saved uploaded dataset profile records safely."""
    path = Path(db_path)
    if not path.exists():
        return [], None
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT dataset_id, user_id, file_name, dataset_hash, target_column, date_column,
                           seed, row_count, column_count, schema_json, validation_json, file_path,
                           uploaded_at, last_analyzed_at,
                           baseline_model_hash, baseline_model_version, baseline_created_at
                    FROM uploaded_datasets
                    WHERE user_id = ?
                    ORDER BY last_analyzed_at DESC
                    LIMIT ?
                    """,
                    (str(user_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT dataset_id, user_id, file_name, dataset_hash, target_column, date_column,
                           seed, row_count, column_count, schema_json, validation_json, file_path,
                           uploaded_at, last_analyzed_at,
                           baseline_model_hash, baseline_model_version, baseline_created_at
                    FROM uploaded_datasets
                    ORDER BY last_analyzed_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [_row_to_dataset_record(r) for r in rows], None
    except (StorageError, sqlite3.DatabaseError, json.JSONDecodeError, KeyError) as exc:
        return [], f"Profile storage database '{path.name}' is unreadable or corrupted: {exc}"


def get_uploaded_dataset(
    dataset_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    path = Path(db_path)
    if not path.exists():
        return None
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                row = conn.execute(
                    """
                    SELECT dataset_id, user_id, file_name, dataset_hash, target_column, date_column,
                           seed, row_count, column_count, schema_json, validation_json, file_path,
                           uploaded_at, last_analyzed_at,
                           baseline_model_hash, baseline_model_version, baseline_created_at
                    FROM uploaded_datasets
                    WHERE dataset_id = ? AND user_id = ?
                    """,
                    (dataset_id, str(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT dataset_id, user_id, file_name, dataset_hash, target_column, date_column,
                           seed, row_count, column_count, schema_json, validation_json, file_path,
                           uploaded_at, last_analyzed_at,
                           baseline_model_hash, baseline_model_version, baseline_created_at
                    FROM uploaded_datasets
                    WHERE dataset_id = ?
                    """,
                    (dataset_id,),
                ).fetchone()
        return _row_to_dataset_record(row) if row else None
    except (StorageError, sqlite3.DatabaseError, json.JSONDecodeError):
        return None


def link_dataset_baseline(
    dataset_id: str,
    *,
    model_hash: str,
    model_version: str = "",
    created_at: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
    user_id: str | None = None,
) -> None:
    """Persist the frozen baseline model association on an uploaded dataset record."""
    if not dataset_id or not model_hash:
        return
    path = Path(db_path)
    if not path.exists():
        return
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                conn.execute(
                    """
                    UPDATE uploaded_datasets
                    SET baseline_model_hash = ?,
                        baseline_model_version = ?,
                        baseline_created_at = ?
                    WHERE dataset_id = ? AND user_id = ?
                    """,
                    (str(model_hash), str(model_version), str(created_at), str(dataset_id), str(user_id)),
                )
            else:
                conn.execute(
                    """
                    UPDATE uploaded_datasets
                    SET baseline_model_hash = ?,
                        baseline_model_version = ?,
                        baseline_created_at = ?
                    WHERE dataset_id = ?
                    """,
                    (str(model_hash), str(model_version), str(created_at), str(dataset_id)),
                )
            conn.commit()
    except (StorageError, sqlite3.DatabaseError):
        pass


def reconcile_dataset_associations(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    baselines_dir: Path | str | None = None,
    user_id: str | None = None,
) -> dict[str, int]:
    """Safely backfill missing SQLite dataset <-> baseline <-> experiment associations without duplicating or deleting records."""
    path = Path(db_path)
    if not path.exists():
        return {"baselines_linked": 0, "runs_linked": 0}

    baselines_linked = 0
    runs_linked = 0
    b_root = Path(baselines_dir).resolve() if baselines_dir else None

    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                ds_rows = conn.execute(
                    """
                    SELECT dataset_id, user_id, dataset_hash, seed, baseline_model_hash
                    FROM uploaded_datasets WHERE user_id = ?
                    """,
                    (str(user_id),),
                ).fetchall()
            else:
                ds_rows = conn.execute(
                    """
                    SELECT dataset_id, user_id, dataset_hash, seed, baseline_model_hash
                    FROM uploaded_datasets
                    """
                ).fetchall()

            ds_list = [dict(r) for r in ds_rows]

            # 1. Backfill missing dataset <-> baseline_model_hash from existing baseline manifests on disk
            if b_root is not None and b_root.exists():
                for ds in ds_list:
                    if ds.get("baseline_model_hash"):
                        continue
                    ds_id = str(ds["dataset_id"])
                    manifest_path = (b_root / Path(ds_id).name / "baseline_manifest.json").resolve()
                    if b_root not in manifest_path.parents or not manifest_path.exists():
                        continue
                    try:
                        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    m_hash = str(manifest.get("model_hash") or "")
                    if not m_hash:
                        continue
                    m_ds_hash = manifest.get("dataset_hash")
                    if m_ds_hash and str(m_ds_hash) != str(ds["dataset_hash"]):
                        continue
                    m_ver = str(manifest.get("model_version") or "")
                    m_created = str(manifest.get("created_at") or "")
                    conn.execute(
                        """
                        UPDATE uploaded_datasets
                        SET baseline_model_hash = ?,
                            baseline_model_version = ?,
                            baseline_created_at = ?
                        WHERE dataset_id = ? AND (baseline_model_hash = '' OR baseline_model_hash IS NULL)
                        """,
                        (m_hash, m_ver, m_created, ds_id),
                    )
                    ds["baseline_model_hash"] = m_hash
                    baselines_linked += 1

            # 2. Backfill missing experiment_runs.dataset_id without touching existing run payloads
            if user_id is not None:
                unlinked_runs = conn.execute(
                    """
                    SELECT run_id, user_id, dataset_hash, model_hash, seed
                    FROM experiment_runs
                    WHERE user_id = ? AND (dataset_id = '' OR dataset_id IS NULL)
                    """,
                    (str(user_id),),
                ).fetchall()
            else:
                unlinked_runs = conn.execute(
                    """
                    SELECT run_id, user_id, dataset_hash, model_hash, seed
                    FROM experiment_runs
                    WHERE dataset_id = '' OR dataset_id IS NULL
                    """
                ).fetchall()

            for run_row in unlinked_runs:
                r_uid = str(run_row["user_id"] or "")
                r_hash = str(run_row["dataset_hash"] or "")
                r_mhash = str(run_row["model_hash"] or "")
                r_seed = int(run_row["seed"])
                user_datasets = [d for d in ds_list if str(d["user_id"] or "") == r_uid]
                if not user_datasets:
                    continue

                matched_ds_id: str | None = None
                if r_mhash:
                    model_matches = [
                        d for d in user_datasets if str(d.get("baseline_model_hash") or "") == r_mhash
                    ]
                    if len(model_matches) == 1:
                        matched_ds_id = str(model_matches[0]["dataset_id"])

                if matched_ds_id is None and r_hash:
                    hash_seed_matches = [
                        d
                        for d in user_datasets
                        if str(d["dataset_hash"]) == r_hash
                        and int(d["seed"]) == r_seed
                        and (not d.get("baseline_model_hash") or str(d["baseline_model_hash"]) == r_mhash)
                    ]
                    if len(hash_seed_matches) == 1:
                        matched_ds_id = str(hash_seed_matches[0]["dataset_id"])

                if matched_ds_id is None and r_hash:
                    hash_matches = [
                        d
                        for d in user_datasets
                        if str(d["dataset_hash"]) == r_hash
                        and (not d.get("baseline_model_hash") or str(d["baseline_model_hash"]) == r_mhash)
                    ]
                    if len(hash_matches) == 1:
                        matched_ds_id = str(hash_matches[0]["dataset_id"])

                if matched_ds_id:
                    conn.execute(
                        """
                        UPDATE experiment_runs
                        SET dataset_id = ?
                        WHERE run_id = ? AND (dataset_id = '' OR dataset_id IS NULL)
                        """,
                        (matched_ds_id, str(run_row["run_id"])),
                    )
                    runs_linked += 1

            conn.commit()
    except (StorageError, sqlite3.DatabaseError):
        return {"baselines_linked": 0, "runs_linked": 0}

    return {"baselines_linked": baselines_linked, "runs_linked": runs_linked}


def filter_runs_for_dataset(
    dataset_record: dict[str, Any],
    all_runs: list[dict[str, Any]],
    *,
    model_hash: str | None = None,
    all_user_datasets: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return strictly the experiment runs belonging to one specific dataset profile (never mixing datasets)."""
    target_ds_id = str(dataset_record.get("dataset_id") or "")
    target_hash = str(dataset_record.get("dataset_hash") or "")
    target_seed = int(dataset_record.get("seed", 42))
    eff_model_hash = str(model_hash or dataset_record.get("baseline_model_hash") or "")

    same_hash_count = 1
    model_owner_count = 1 if eff_model_hash else 0
    if all_user_datasets is not None:
        same_hash_count = sum(
            1 for d in all_user_datasets if str(d.get("dataset_hash") or "") == target_hash
        )
        if eff_model_hash:
            model_owner_count = sum(
                1
                for d in all_user_datasets
                if str(d.get("baseline_model_hash") or "") == eff_model_hash
            )

    matched: list[dict[str, Any]] = []
    for run in all_runs:
        run_ds_id = str(run.get("dataset_id") or "")
        if run_ds_id:
            if run_ds_id == target_ds_id:
                matched.append(run)
            continue

        # Legacy unlinked runs (dataset_id == ""): only match strictly and unambiguously
        run_mhash = str(run.get("model_hash") or "")
        if eff_model_hash and run_mhash == eff_model_hash and model_owner_count <= 1:
            matched.append(run)
            continue

        if str(run.get("dataset_hash") or "") == target_hash:
            if eff_model_hash and run_mhash and run_mhash != eff_model_hash:
                continue
            if same_hash_count <= 1:
                matched.append(run)
            elif int(run.get("seed", -1)) == target_seed and not eff_model_hash:
                matched.append(run)

    return matched


def load_uploaded_dataset_bytes(
    record: dict[str, Any],
    uploads_dir: Path | str = DEFAULT_UPLOADS_DIR,
) -> bytes:
    """Safely read stored CSV bytes for a profile dataset record."""
    u_dir = Path(uploads_dir)
    stored_name = Path(str(record["file_path"])).name
    target_path = _resolve_upload_path(u_dir, stored_name)
    if not target_path.exists():
        raise StorageError(f"Stored CSV file for '{record.get('file_name', stored_name)}' was not found on disk.")
    return target_path.read_bytes()


def touch_uploaded_dataset(
    dataset_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    user_id: str | None = None,
) -> None:
    """Update last_analyzed_at timestamp when a stored dataset is used or analyzed."""
    path = Path(db_path)
    if not path.exists():
        return
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                conn.execute(
                    "UPDATE uploaded_datasets SET last_analyzed_at = ? WHERE dataset_id = ? AND user_id = ?",
                    (now_iso, dataset_id, str(user_id)),
                )
            else:
                conn.execute(
                    "UPDATE uploaded_datasets SET last_analyzed_at = ? WHERE dataset_id = ?",
                    (now_iso, dataset_id),
                )
            conn.commit()
    except sqlite3.DatabaseError:
        pass


def delete_uploaded_dataset(
    dataset_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    uploads_dir: Path | str = DEFAULT_UPLOADS_DIR,
    user_id: str | None = None,
) -> bool:
    """Delete a stored uploaded dataset profile entry and remove unreferenced CSV file."""
    path = Path(db_path)
    if not path.exists():
        return False
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            if user_id is not None:
                row = conn.execute(
                    "SELECT file_path FROM uploaded_datasets WHERE dataset_id = ? AND user_id = ?",
                    (dataset_id, str(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT file_path FROM uploaded_datasets WHERE dataset_id = ?",
                    (dataset_id,),
                ).fetchone()
            if not row:
                return False
            file_rel = str(row["file_path"])
            if user_id is not None:
                conn.execute(
                    "DELETE FROM uploaded_datasets WHERE dataset_id = ? AND user_id = ?",
                    (dataset_id, str(user_id)),
                )
            else:
                conn.execute("DELETE FROM uploaded_datasets WHERE dataset_id = ?", (dataset_id,))
            remaining = conn.execute(
                "SELECT COUNT(*) AS cnt FROM uploaded_datasets WHERE file_path = ?",
                (file_rel,),
            ).fetchone()
            conn.commit()
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Failed to remove uploaded dataset from SQLite: {exc}") from exc

    if remaining is not None and int(remaining["cnt"]) == 0:
        u_dir = Path(uploads_dir)
        if u_dir.exists():
            stored_name = Path(file_rel).name
            target_path = _resolve_upload_path(u_dir, stored_name)
            if target_path.exists():
                target_path.unlink()
    return True


def _normalize_username(username: str) -> str:
    cleaned = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9._-]{3,40}", cleaned):
        raise AuthError(
            "Username must be 3–40 characters using only letters, numbers, dots, underscores, or hyphens."
        )
    return cleaned


def _hash_password(password: str, salt_bytes: bytes | None = None) -> tuple[str, str]:
    salt = salt_bytes if salt_bytes is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return digest.hex(), salt.hex()


def _verify_password(password: str, stored_hash: str, stored_salt: str) -> bool:
    try:
        salt = bytes.fromhex(stored_salt)
        expected = bytes.fromhex(stored_hash)
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return hmac.compare_digest(actual, expected)


def _public_user_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "user_id": row["user_id"],
        "username": row["username"],
        "display_name": row["display_name"],
        "email": row["email"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


def register_user(
    *,
    username: str,
    display_name: str,
    password: str,
    email: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create a new local user account with salted PBKDF2-SHA256 password hash."""
    norm_user = _normalize_username(username)
    clean_name = display_name.strip()
    if not clean_name:
        raise AuthError("Please enter your name.")
    if len(password) < 6:
        raise AuthError("Password must be at least 6 characters long.")
    clean_email = email.strip()

    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    pw_hash, pw_salt = _hash_password(password)
    now_iso = datetime.now(timezone.utc).isoformat()
    path = Path(db_path)
    init_db(path)

    try:
        with closing(_connect(path)) as conn:
            existing = conn.execute(
                "SELECT 1 FROM users WHERE username = ?",
                (norm_user,),
            ).fetchone()
            if existing:
                raise AuthError(f"Username '{norm_user}' is already taken. Please log in or pick another.")
            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, display_name, email,
                    password_hash, password_salt, created_at, last_login_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, norm_user, clean_name, clean_email, pw_hash, pw_salt, now_iso, now_iso),
            )
            conn.commit()
    except AuthError:
        raise
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Could not create user account: {exc}") from exc

    return {
        "user_id": user_id,
        "username": norm_user,
        "display_name": clean_name,
        "email": clean_email,
        "created_at": now_iso,
        "last_login_at": now_iso,
    }


def authenticate_user(
    *,
    username: str,
    password: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Verify username and password and return public user metadata."""
    norm_user = username.strip().lower()
    if not norm_user or not password:
        raise AuthError("Please enter both your username and password.")
    path = Path(db_path)
    if not path.exists():
        raise AuthError("No account exists yet. Please create an account first.")

    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?",
                (norm_user,),
            ).fetchone()
            if row is None or not _verify_password(password, row["password_hash"], row["password_salt"]):
                raise AuthError("Incorrect username or password.")
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "UPDATE users SET last_login_at = ? WHERE user_id = ?",
                (now_iso, row["user_id"]),
            )
            conn.commit()
            user_dict = _public_user_dict(row)
            user_dict["last_login_at"] = now_iso
            return user_dict
    except AuthError:
        raise
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Could not verify login credentials: {exc}") from exc


def get_user_by_id(
    user_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    path = Path(db_path)
    if not path.exists():
        return None
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return _public_user_dict(row) if row else None
    except (StorageError, sqlite3.DatabaseError):
        return None


def _hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_auth_session(
    *,
    user_id: str,
    last_page: str = "Dataset & Baseline",
    theme: str = "light",
    ttl_days: int = 7,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Create a persistent server-side session token (stored hashed in SQLite) and return raw cookie token."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_session_token(raw_token)
    now_dt = datetime.now(timezone.utc)
    expires_dt = now_dt + timedelta(days=max(int(ttl_days), 1))
    path = Path(db_path)
    init_db(path)

    try:
        with closing(_connect(path)) as conn:
            conn.execute(
                "DELETE FROM auth_sessions WHERE expires_at < ?",
                (now_dt.isoformat(),),
            )
            conn.execute(
                """
                INSERT INTO auth_sessions (
                    token_hash, user_id, active_dataset_id, detail_dataset_id,
                    last_page, theme, created_at, expires_at
                ) VALUES (?, ?, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    token_hash,
                    str(user_id),
                    str(last_page or "Dataset & Baseline"),
                    "dark" if theme == "dark" else "light",
                    now_dt.isoformat(),
                    expires_dt.isoformat(),
                ),
            )
            conn.commit()
    except sqlite3.DatabaseError as exc:
        raise StorageError(f"Failed to persist login session: {exc}") from exc
    return raw_token


def get_auth_session(
    raw_token: str | None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Validate a persistent session cookie token and return stored workspace context."""
    if not raw_token or not isinstance(raw_token, str):
        return None
    path = Path(db_path)
    if not path.exists():
        return None
    token_hash = _hash_session_token(raw_token.strip())
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            row = conn.execute(
                "SELECT * FROM auth_sessions WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if str(row["expires_at"]) <= now_iso:
                conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))
                conn.commit()
                return None
            return {
                "user_id": row["user_id"],
                "active_dataset_id": row["active_dataset_id"],
                "detail_dataset_id": row["detail_dataset_id"],
                "detail_run_id": row["detail_run_id"] if "detail_run_id" in row.keys() else None,
                "last_page": row["last_page"],
                "theme": row["theme"],
                "created_at": row["created_at"],
                "expires_at": row["expires_at"],
            }
    except (StorageError, sqlite3.DatabaseError):
        return None


def update_auth_session_context(
    raw_token: str | None,
    *,
    active_dataset_id: str | None = None,
    detail_dataset_id: str | None = None,
    detail_run_id: str | None = None,
    last_page: str | None = None,
    theme: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist lightweight active dataset/page/theme context for a signed-in browser session."""
    if not raw_token or not isinstance(raw_token, str):
        return
    path = Path(db_path)
    if not path.exists():
        return
    token_hash = _hash_session_token(raw_token.strip())
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            conn.execute(
                """
                UPDATE auth_sessions
                SET active_dataset_id = ?,
                    detail_dataset_id = ?,
                    detail_run_id = ?,
                    last_page = COALESCE(?, last_page),
                    theme = COALESCE(?, theme)
                WHERE token_hash = ?
                """,
                (
                    active_dataset_id,
                    detail_dataset_id,
                    detail_run_id,
                    last_page,
                    ("dark" if theme == "dark" else "light") if theme else None,
                    token_hash,
                ),
            )
            conn.commit()
    except (StorageError, sqlite3.DatabaseError):
        pass


def delete_auth_session(
    raw_token: str | None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Revoke a persistent login session on explicit logout."""
    if not raw_token or not isinstance(raw_token, str):
        return
    path = Path(db_path)
    if not path.exists():
        return
    token_hash = _hash_session_token(raw_token.strip())
    try:
        init_db(path)
        with closing(_connect(path)) as conn:
            conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))
            conn.commit()
    except (StorageError, sqlite3.DatabaseError):
        pass
