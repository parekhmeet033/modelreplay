"""Read-only projections for the separate administrator process."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from .data import compute_dataframe_hash, DataValidationError, load_csv_source
from .storage import filter_runs_for_dataset, load_uploaded_dataset_bytes, StorageError
from .wording import cause, recovery_scope


def _one(rows, key, requested):
    if not requested:
        return None
    for row in rows:
        if row[key] == requested:
            return row
    raise LookupError("Invalid selection")


def _manifest(root, dataset):
    """Only read the dataset's JSON metrics. Never deserialize a model bundle."""
    key = dataset["dataset_id"]
    if not re.fullmatch(r"[0-9a-f]{16}", key):
        return None
    folder = root / "baselines" / key
    path = folder / "baseline_manifest.json"
    if path.resolve() != path or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if not isinstance(data, dict) or not data.get("model_hash"):
        return None
    if (data.get("dataset_hash") != dataset["dataset_hash"]
            or data.get("seed") != dataset["seed"]
            or dataset["baseline_model_hash"] not in (None, "", data["model_hash"])):
        return None
    metrics = data.get("baseline_metrics") or {}
    dataset["baseline_model_hash"] = data["model_hash"]
    return [
        {"group": label, **{key: metrics[group].get(key) for key in ("n_rows", "mae", "rmse", "r2")}}
        for group, label in (("train", "Training"), ("validation", "Validation"), ("test", "Test"))
        if isinstance(metrics.get(group), dict) and metrics[group]
    ] or None


def _datasets(db, root, user):
    datasets = [dict(row) for row in db.execute("""
        SELECT dataset_id, file_name, uploaded_at, row_count, column_count, target_column,
               date_column, dataset_hash, seed, baseline_model_hash,
               json_extract(schema_json, '$.target_unit') AS unit,
               json_extract(validation_json, '$.status') AS validation,
               json_extract(validation_json, '$.missing_cells') AS missing,
               json_array_length(validation_json, '$.warnings') AS warnings
        FROM uploaded_datasets WHERE user_id = ? ORDER BY uploaded_at DESC, dataset_id
    """, (user,))]
    by_id = {}
    for ds in datasets:
        ds["metrics"] = _manifest(root, ds)
        ds["runs"] = []
        by_id[ds["dataset_id"]] = ds

    # Use owner-scoped links first. Never reassign an explicit link to a deleted profile.
    runs = db.execute("""
        SELECT run_id, created_at, dataset_id, dataset_hash, model_hash, seed,
               scenario, target_feature, recommendation_outcome,
               json_extract(payload_json, '$.dataset_id') AS saved_dataset
        FROM experiment_runs
        WHERE user_id = ? AND COALESCE(NULLIF(json_extract(payload_json, '$.user_id'), ''), user_id) = user_id
        ORDER BY created_at DESC, run_id
    """, (user,))
    for row in runs:
        run = dict(row)
        if run["dataset_id"] and run["saved_dataset"] and run["dataset_id"] != run["saved_dataset"]:
            continue
        key = run["dataset_id"] or run["saved_dataset"]
        if key:
            match = by_id.get(key)
        else:
            # Apply Profile's legacy matching rules without its database backfill.
            matches = [ds for ds in datasets if filter_runs_for_dataset(
                ds, [run], all_user_datasets=datasets
            )]
            match = matches[0] if len(matches) == 1 else None
        if match:
            match["runs"].append(run)
    return datasets


def _experiment(db, user, run):
    # Project individual aggregate fields in SQL. Evidence strings may include actual
    # category examples, so these, report payloads and visual samples stay out of the UI.
    args = (user, run["run_id"])
    info = dict(db.execute("""
        SELECT has_labels, clean_mae, corrupted_mae, repaired_mae, recovery_pct,
               recommended_candidate_id, overall_diagnosis_status, severity_label,
               json_extract(payload_json, '$.evaluation.n_rows') AS total,
               json_extract(payload_json, '$.incident_config.parameters.n_affected') AS affected,
               json_extract(payload_json, '$.diagnosis.row_anomaly_summary.anomaly_rate') AS unusual,
               json_array_length(payload_json, '$.diagnosis.schema_issues') AS issues,
               json_type(payload_json, '$.diagnosis') AS diagnosis,
               json_type(payload_json, '$.evaluation') AS evaluation
        FROM experiment_runs WHERE user_id = ? AND run_id = ?
    """, args).fetchone())
    findings = [dict(row) for row in db.execute("""
        SELECT json_extract(f.value, '$.feature') AS feature,
               json_extract(f.value, '$.dtype') AS dtype,
               json_extract(f.value, '$.suspected_cause') AS suspected_cause,
               json_extract(f.value, '$.severity_score') AS severity,
               json_extract(f.value, '$.requires_manual_review') AS review,
               json_extract(f.value, '$.schema_violation_rate') AS schema_violation_rate,
               json_extract(f.value, '$.incoming_missing_rate') AS missing
        FROM experiment_runs r, json_each(r.payload_json, '$.diagnosis.feature_findings') f
        WHERE r.user_id = ? AND r.run_id = ? AND
              (json_extract(f.value, '$.is_flagged_error') OR json_extract(f.value, '$.requires_manual_review'))
    """, args)]
    for finding in findings:
        finding["reason"] = cause(finding)

    options = [dict(row) for row in db.execute("""
        SELECT json_extract(c.value, '$.candidate_id') AS strategy,
               json_extract(c.value, '$.status') AS status,
               json_extract(c.value, '$.applied') AS applied,
               json_extract(c.value, '$.target_features') AS columns_json,
               json_extract(c.value, '$.rows_modified') AS changed,
               json_extract(c.value, '$.metrics.mae') AS mae,
               json_extract(c.value, '$.metrics.recovery_pct') AS recovery
        FROM experiment_runs r, json_each(r.payload_json, '$.evaluation.candidate_evaluations') c
        WHERE r.user_id = ? AND r.run_id = ?
    """, args)]
    candidate = None
    for option in options:
        option["columns"] = json.loads(option.pop("columns_json") or "[]")
        if option["strategy"] == info["recommended_candidate_id"]:
            candidate = dict(applied=option["applied"], rows_modified=option["changed"],
                             target_features=option["columns"])
    scope = recovery_scope(
        run["recommendation_outcome"], candidate, [f["feature"] for f in findings],
        [f["feature"] for f in findings if f["review"]],
        info["issues"] or info["overall_diagnosis_status"] in ("manual_review_required", "schema_invalid"),
    )
    if run["scenario"] == "clean":
        info["affected"] = 0
    return dict(run, **info, findings=findings, options=options, **scope)


def read_portal(root: Path, user=None, dataset=None, run=None):
    """Read one consistent snapshot. IDs must belong to their selected parent."""
    root = Path(root).resolve()
    uri = (root / "modelreplay.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        users = [dict(r) for r in db.execute("""
            SELECT u.user_id, u.username, u.created_at, u.last_login_at,
                   (SELECT COUNT(*) FROM uploaded_datasets d WHERE d.user_id = u.user_id) AS dataset_count,
                   (SELECT COUNT(*) FROM experiment_runs e WHERE e.user_id = u.user_id) AS experiment_count
            FROM users u ORDER BY u.username COLLATE NOCASE, u.user_id
        """)]
        account = _one(users, "user_id", user)
        datasets = _datasets(db, root, user) if account else []
        selected = _one(datasets, "dataset_id", dataset)
        runs = selected["runs"] if selected else []
        experiment = _one(runs, "run_id", run) if run else (runs[0] if runs else None)
        result = _experiment(db, user, experiment) if experiment else None
        baseline = selected["metrics"] if selected else None
        mismatch = bool(result and result["model_hash"] != selected["baseline_model_hash"])
        return dict(users=users, total_users=len(users),
                    total_datasets=sum(u["dataset_count"] for u in users),
                    total_experiments=sum(u["experiment_count"] for u in users),
                    account=account, datasets=datasets, dataset=selected,
                    baseline=None if mismatch else baseline, mismatch=mismatch, result=result)


def _load_verified_upload(root: Path, user_id: str, dataset_id: str, *, parse_frame: bool = False):
    """Load an owner's saved CSV bytes and verify integrity against raw or DataFrame SHA-256."""
    resolved_root = Path(root).resolve()
    uri = (resolved_root / "modelreplay.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        row = db.execute("""
            SELECT file_name, file_path, dataset_hash, row_count, column_count
            FROM uploaded_datasets WHERE user_id = ? AND dataset_id = ?
        """, (user_id, dataset_id)).fetchone()
    if row is None:
        raise LookupError("This dataset does not belong to the selected user.")

    row_dict = dict(row)
    csv_bytes = load_uploaded_dataset_bytes(row_dict, uploads_dir=resolved_root / "uploads")
    raw_matches = hashlib.sha256(csv_bytes).hexdigest()[:16] == row_dict["dataset_hash"]

    frame = None
    if parse_frame or not raw_matches:
        try:
            frame = load_csv_source(csv_bytes)
        except DataValidationError as exc:
            if not raw_matches:
                raise StorageError("The saved file does not match its dataset record.") from exc
            raise
        if not raw_matches and compute_dataframe_hash(frame) != row_dict["dataset_hash"]:
            raise StorageError("The saved file does not match its dataset record.")
        if len(frame) != row_dict["row_count"] or len(frame.columns) != row_dict["column_count"]:
            raise StorageError("The saved file size does not match its dataset record.")

    return csv_bytes, row_dict, frame


def read_uploaded_csv_bytes(root: Path, user_id: str, dataset_id: str):
    """Read the exact saved CSV after confirming its owner and saved file hash."""
    csv_bytes, row_dict, _ = _load_verified_upload(root, user_id, dataset_id, parse_frame=False)
    return csv_bytes, row_dict


def read_uploaded_dataset(root: Path, user_id: str, dataset_id: str):
    """Read a selected owner's original CSV for the read-only dataset view."""
    csv_bytes, _, frame = _load_verified_upload(root, user_id, dataset_id, parse_frame=True)
    return frame, csv_bytes
