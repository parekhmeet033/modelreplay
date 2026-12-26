"""ModelReplay — Explainable ML Failure Investigation & Recovery Lab (Streamlit UI)."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from modelreplay.baseline import (
    DEFAULT_ARTIFACT_DIR,
    BaselineArtifact,
    BaselineArtifactError,
    load_baseline_artifact,
    predict_with_frozen_model,
    save_baseline_artifact,
    train_baseline_model,
)
from modelreplay.data import (
    DEFAULT_SCHEMA_PATH,
    DataValidationError,
    DatasetSchema,
    DatasetSplits,
    build_runtime_schema_from_df,
    load_csv_source,
    load_schema,
    split_dataset,
    summarize_dataframe,
    validate_dataset,
    validate_unlabelled_batch,
)
from modelreplay.diagnosis import DiagnosisReport, diagnose_batch
from modelreplay.evaluation import EvaluationSummary, evaluate_experiment
from modelreplay.incidents import IncidentConfigError, IncidentResult, simulate_incident
from modelreplay.repair import (
    RepairCandidateResult,
    RepairPolicy,
    default_repair_policy,
    generate_and_check_repairs,
    tune_repair_policy_on_validation,
)
from modelreplay.storage import (
    DEFAULT_DB_PATH,
    DEFAULT_REPORTS_DIR,
    DEFAULT_UPLOADS_DIR,
    AuthError,
    StorageError,
    authenticate_user,
    build_dataset_profile_id,
    build_run_record,
    create_auth_session,
    delete_auth_session,
    delete_uploaded_dataset,
    export_report_csv_bytes,
    export_report_json_bytes,
    get_auth_session,
    get_run_visual_artifacts,
    get_uploaded_dataset,
    get_user_by_id,
    filter_runs_for_dataset,
    link_dataset_baseline,
    list_runs,
    list_uploaded_datasets,
    load_uploaded_dataset_bytes,
    reconcile_dataset_associations,
    register_user,
    reset_corrupted_db,
    save_run,
    save_run_visual_artifacts,
    save_uploaded_dataset,
    touch_uploaded_dataset,
    update_auth_session_context,
)
from modelreplay.ui import (
    apply_custom_styles,
    build_diagnosis_highlights_html,
    build_final_report_summary_html,
    build_incident_details_cards_html,
    build_incident_impact_html,
    build_manual_review_warnings_html,
    build_profile_dataset_meta_html,
    build_recovery_comparison_html,
    build_recovery_explanation_html,
    friendly_batch_label,
    plot_anomaly_gauge,
    plot_diagnosis_severity,
    plot_distribution_comparison,
    plot_feature_distribution_explorer,
    plot_feature_importances,
    plot_generalization_comparison,
    plot_history_trends,
    plot_metric_comparison,
    plot_predicted_vs_actual,
    plot_prediction_shift_scatter,
    plot_recovery_waterfall,
    plot_residual_errors,
    plot_saved_error_impact,
    plot_saved_feature_shift_summary,
    plot_split_timeline,
    render_baseline_chart_note,
    render_chart_oneline,
    render_dataset_detail_summary,
    render_dataset_split_summary,
    render_dataset_types_summary,
    render_frozen_baseline_banner,
    render_generalization_analysis,
    render_generalization_chart_note,
    render_model_details_cards,
    render_page_header,
    render_residual_analysis_note,
    render_saved_run_metrics,
    render_section_title,
    render_stage_narrative,
    render_workflow_readiness_strip,
    render_workflow_step_header,
    summarize_dataset_split,
    svg_icon,
)


PROJECT_ROOT = Path(__file__).resolve().parent
_CUSTOM_ARTIFACT_ROOT = os.environ.get("MODELREPLAY_ARTIFACT_DIR")
ARTIFACT_ROOT = Path(_CUSTOM_ARTIFACT_ROOT) if _CUSTOM_ARTIFACT_ROOT else (PROJECT_ROOT / "artifacts")
ARTIFACT_BASELINE_DIR = ARTIFACT_ROOT / "baseline" if _CUSTOM_ARTIFACT_ROOT else DEFAULT_ARTIFACT_DIR
DB_PATH = ARTIFACT_ROOT / "modelreplay.db" if _CUSTOM_ARTIFACT_ROOT else DEFAULT_DB_PATH
REPORTS_DIR = ARTIFACT_ROOT / "reports" if _CUSTOM_ARTIFACT_ROOT else DEFAULT_REPORTS_DIR
UPLOADS_DIR = ARTIFACT_ROOT / "uploads" if _CUSTOM_ARTIFACT_ROOT else DEFAULT_UPLOADS_DIR
BASELINES_CACHE_DIR = ARTIFACT_ROOT / "baselines"
USERS_CACHE_DIR = ARTIFACT_ROOT / "users"
PAGES = [
    "Home",
    "Dataset & Baseline",
    "Incident Simulator",
    "Diagnosis & Recovery",
    "Experiment History",
    "Profile",
]


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "auth_user": None,
        "auth_session_token": None,
        "_session_restore_attempted": False,
        "_cookie_sync_action": None,
        "nav_page": "Home",
        "last_nav_page": "Home",
        "pending_nav_page": None,
        "dark_mode_toggle": False,
        "raw_df": None,
        "raw_bytes": None,
        "clean_df": None,
        "schema": None,
        "dataset_info": None,
        "dataset_source_label": None,
        "active_dataset_id": None,
        "profile_detail_dataset_id": None,
        "profile_detail_run_id": None,
        "splits": None,
        "baseline_artifact": None,
        "repair_policy": None,
        "active_experiment": None,
        "confirm_reset_open": False,
        "confirm_delete_profile_id": None,
        "flash_message": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _active_theme() -> str:
    return "dark" if st.session_state.get("dark_mode_toggle", False) else "light"


def _set_flash(msg: str) -> None:
    st.session_state["flash_message"] = msg


def _consume_flash() -> None:
    msg = st.session_state.get("flash_message")
    if msg:
        st.success(msg)
        st.session_state["flash_message"] = None


def _navigate_to(page: str) -> None:
    st.session_state["pending_nav_page"] = page


def _inject_csv_only_file_picker() -> None:
    """Restrict file explorer dialogs on uploaders strictly to .csv files."""
    st.iframe(
        """
<script>
(function () {
  let parentWin;
  let doc;
  try {
    parentWin = window.parent;
    doc = parentWin.document;
  } catch (err) {
    return;
  }
  if (!doc || !doc.body) return;

  function enforceAcceptOnlyCsv() {
    const inputs = doc.querySelectorAll('input[data-testid="stFileUploaderDropzoneInput"]');
    inputs.forEach((input) => {
      if (input.getAttribute('accept') !== '.csv') {
        input.setAttribute('accept', '.csv');
      }
      const dropzone = input.closest('[data-testid="stFileUploaderDropzone"]');
      if (!dropzone || dropzone.dataset.mrCsvPickerBound === '1') return;
      dropzone.dataset.mrCsvPickerBound = '1';

      let bypassing = false;
      dropzone.addEventListener(
        'click',
        async function (ev) {
          if (bypassing) return;
          if (
            ev.target &&
            ev.target.closest &&
            ev.target.closest('[data-testid="stFileChips"], [data-testid="stFileChipDeleteBtn"]')
          ) {
            return;
          }
          if (input.disabled || dropzone.getAttribute('aria-disabled') === 'true') {
            return;
          }
          const canShowPicker =
            typeof parentWin.showOpenFilePicker === 'function' &&
            parentWin.isSecureContext &&
            parentWin.top === parentWin.self;
          if (!canShowPicker) {
            input.setAttribute('accept', '.csv');
            return;
          }

          ev.preventDefault();
          ev.stopPropagation();
          if (typeof ev.stopImmediatePropagation === 'function') {
            ev.stopImmediatePropagation();
          }

          try {
            const handles = await parentWin.showOpenFilePicker({
              multiple: Boolean(input.multiple),
              excludeAcceptAllOption: true,
              types: [
                {
                  description: 'CSV files',
                  accept: { 'text/csv': ['.csv'] },
                },
              ],
            });
            if (!handles || !handles.length) return;
            const file = await handles[0].getFile();
            if (!file) return;
            const dt = new parentWin.DataTransfer();
            dt.items.add(file);
            input.value = '';
            input.files = dt.files;
            input.dispatchEvent(new parentWin.Event('change', { bubbles: true }));
          } catch (pickerErr) {
            if (pickerErr && pickerErr.name === 'AbortError') {
              return;
            }
            input.setAttribute('accept', '.csv');
            bypassing = true;
            try {
              input.click();
            } finally {
              bypassing = false;
            }
          }
        },
        true
      );
    });
  }

  enforceAcceptOnlyCsv();
  if (!parentWin.__mrCsvPickerObserver) {
    const observer = new MutationObserver(enforceAcceptOnlyCsv);
    observer.observe(doc.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['accept'],
    });
    parentWin.__mrCsvPickerObserver = observer;
  }
})();
</script>
        """,
        height=1,
        width=1,
        tab_index=-1,
        alt="csv-picker-helper",
    )


def _current_user() -> dict[str, Any] | None:
    user = st.session_state.get("auth_user")
    return user if isinstance(user, dict) and user.get("user_id") else None


def _current_user_id() -> str:
    user = _current_user()
    return str(user["user_id"]) if user else ""


def _user_baseline_dir(user_id: str | None = None) -> Path:
    uid = user_id if user_id is not None else _current_user_id()
    if not uid:
        return ARTIFACT_BASELINE_DIR
    root = USERS_CACHE_DIR.resolve()
    candidate = (root / Path(uid).name / "baseline").resolve()
    if root not in candidate.parents:
        raise ValueError("Invalid user baseline directory.")
    return candidate


def _clear_workspace_state() -> None:
    for key in (
        "raw_df",
        "raw_bytes",
        "clean_df",
        "schema",
        "dataset_info",
        "dataset_source_label",
        "active_dataset_id",
        "profile_detail_dataset_id",
        "profile_detail_run_id",
        "splits",
        "baseline_artifact",
        "repair_policy",
        "active_experiment",
    ):
        st.session_state[key] = None
    st.session_state["confirm_reset_open"] = False
    st.session_state["confirm_delete_profile_id"] = None
    for widget_key in list(st.session_state.keys()):
        if widget_key in ("explorer_feature", "profile_explorer_feature") or widget_key.startswith(
            "detail_explorer_feature_"
        ):
            st.session_state.pop(widget_key, None)


def _complete_login(user: dict[str, Any], message: str) -> None:
    _clear_workspace_state()
    raw_token = create_auth_session(
        user_id=str(user["user_id"]),
        last_page="Dataset & Baseline",
        theme=_active_theme(),
        db_path=DB_PATH,
    )
    st.session_state["auth_user"] = user
    st.session_state["auth_session_token"] = raw_token
    st.session_state["_cookie_sync_action"] = ("set", raw_token)
    st.session_state["pending_nav_page"] = "Dataset & Baseline"
    _set_flash(message)
    st.rerun()


def _logout_user() -> None:
    raw_token = st.session_state.get("auth_session_token")
    if raw_token:
        delete_auth_session(str(raw_token), db_path=DB_PATH)
    _clear_workspace_state()
    st.session_state["auth_user"] = None
    st.session_state["auth_session_token"] = None
    st.session_state["_cookie_sync_action"] = ("clear", "")
    st.session_state["pending_nav_page"] = "Home"
    _set_flash("You have signed out safely.")
    st.rerun()


def _inject_session_cookie_sync(action: str, raw_token: str = "") -> None:
    """Sync or clear the mr_session browser cookie so logins and context survive page refresh."""
    if action == "set" and raw_token:
        tok_js = json.dumps(raw_token)
        script_body = (
            f"var tok = {tok_js};"
            "var target = 'mr_session=' + encodeURIComponent(tok);"
            "var hasExact = (doc.cookie || '').split('; ').some(function (c) { return c === target; });"
            "if (!hasExact) {"
            "  doc.cookie = target + '; path=/; max-age=604800; SameSite=Lax';"
            "}"
        )
    elif action == "clear":
        script_body = (
            "doc.cookie = 'mr_session=; path=/; max-age=0; expires=Thu, 01 Jan 1970 00:00:00 GMT; SameSite=Lax';"
        )
    else:
        return

    st.iframe(
        f"""
<script>
(function () {{
  try {{
    var doc = window.parent.document;
    if (!doc) return;
    {script_body}
  }} catch (err) {{}}
}})();
</script>
        """,
        height=1,
        width=1,
        tab_index=-1,
        alt="session-cookie-helper",
    )


def _restore_persisted_session() -> None:
    """Restore signed-in user, page, theme, and active dataset/baseline after a browser refresh."""
    if st.session_state.get("_session_restore_attempted") or st.session_state.get("auth_user") is not None:
        return
    st.session_state["_session_restore_attempted"] = True

    try:
        cookies = getattr(st.context, "cookies", {}) or {}
        raw_token = cookies.get("mr_session")
    except Exception:
        raw_token = None

    sess = get_auth_session(raw_token, db_path=DB_PATH)
    if not sess:
        return

    user = get_user_by_id(str(sess["user_id"]), db_path=DB_PATH)
    if user is None:
        return

    st.session_state["auth_user"] = user
    st.session_state["auth_session_token"] = raw_token
    st.session_state["dark_mode_toggle"] = sess.get("theme") == "dark"

    saved_page = str(sess.get("last_page") or "Dataset & Baseline")
    if saved_page in PAGES and saved_page != "Home":
        st.session_state["nav_page"] = saved_page
        st.session_state["last_nav_page"] = saved_page
    else:
        st.session_state["nav_page"] = "Dataset & Baseline"
        st.session_state["last_nav_page"] = "Dataset & Baseline"

    if saved_page == "Profile" and sess.get("detail_dataset_id"):
        st.session_state["profile_detail_dataset_id"] = sess["detail_dataset_id"]
        if sess.get("detail_run_id"):
            st.session_state["profile_detail_run_id"] = sess["detail_run_id"]
            st.session_state[f"detail_run_id_{sess['detail_dataset_id']}"] = sess["detail_run_id"]

    active_ds_id = sess.get("active_dataset_id")
    if active_ds_id:
        rec = get_uploaded_dataset(str(active_ds_id), db_path=DB_PATH, user_id=str(user["user_id"]))
        if rec is not None:
            try:
                _activate_stored_dataset(rec, touch_db=False)
            except Exception:
                pass


def _dataset_baseline_dir(dataset_id: str) -> Path:
    root = BASELINES_CACHE_DIR.resolve()
    candidate = (root / Path(dataset_id).name).resolve()
    if candidate.parent != root:
        raise ValueError("Invalid dataset baseline cache directory.")
    return candidate


def _find_matching_baseline(
    dataset_id: str | None,
    dataset_hash: str,
    target_column: str,
    user_id: str | None = None,
    *,
    date_column: str | None = None,
    seed: int | None = None,
    strict_dataset_dir: bool = False,
) -> BaselineArtifact | None:
    uid = user_id if user_id is not None else _current_user_id()
    candidate_dirs: list[Path] = []
    if dataset_id:
        candidate_dirs.append(_dataset_baseline_dir(dataset_id))
    if not strict_dataset_dir:
        candidate_dirs.append(_user_baseline_dir(uid))

    for b_dir in candidate_dirs:
        if not (b_dir / "baseline_bundle.joblib").exists():
            continue
        try:
            art = load_baseline_artifact(b_dir, allowed_root=ARTIFACT_ROOT)
        except BaselineArtifactError:
            continue
        if art.split_metadata.get("dataset_hash") != dataset_hash:
            continue
        if art.schema.target_column != target_column:
            continue
        if strict_dataset_dir or date_column is not None:
            if (art.schema.date_column or "") != (date_column or ""):
                continue
        if seed is not None and "seed" in art.split_metadata:
            if int(art.split_metadata["seed"]) != int(seed):
                continue
        return art
    return None


def _validate_and_persist_dataset(
    *,
    raw_df: pd.DataFrame,
    raw_bytes: bytes,
    file_name: str,
    target_col: str,
    date_col: str | None,
    seed: int,
    restore_saved_baseline: bool = False,
) -> dict[str, Any]:
    """Validate an uploaded/configured CSV, split it, and persist dataset + profile metadata."""
    base_schema = load_schema(DEFAULT_SCHEMA_PATH) if DEFAULT_SCHEMA_PATH.exists() else None
    schema = build_runtime_schema_from_df(
        raw_df,
        target_column=target_col,
        date_column=date_col,
        base_schema=base_schema,
        dataset_name=Path(file_name).stem,
    )
    clean_df, info = validate_dataset(raw_df, schema, min_rows=60, require_target=True)
    splits = split_dataset(raw_df, schema, seed=int(seed))
    completeness = float(1.0 - clean_df.isna().mean().mean())
    missing_cells = int(clean_df.isna().sum().sum())
    validation_summary = {
        "status": "validated",
        "row_count": int(info["row_count"]),
        "column_count": int(info["column_count"]),
        "dataset_hash": str(info["dataset_hash"]),
        "warnings": list(info.get("warnings", [])),
        "completeness": completeness,
        "missing_cells": missing_cells,
        "split_method": str(splits.split_metadata["split_method"]),
        "row_counts": dict(splits.split_metadata["row_counts"]),
    }

    uid = _current_user_id()
    saved_profile = save_uploaded_dataset(
        file_name=file_name,
        csv_bytes=raw_bytes,
        dataset_hash=info["dataset_hash"],
        row_count=info["row_count"],
        column_count=info["column_count"],
        schema_dict=schema.to_dict(),
        seed=int(seed),
        validation_summary=validation_summary,
        user_id=uid,
        db_path=DB_PATH,
        uploads_dir=UPLOADS_DIR,
    )

    st.session_state["raw_df"] = raw_df
    st.session_state["raw_bytes"] = raw_bytes
    st.session_state["clean_df"] = clean_df
    st.session_state["schema"] = schema
    st.session_state["dataset_info"] = info
    st.session_state["dataset_source_label"] = f"Uploaded CSV ({saved_profile['file_name']})"
    st.session_state["active_dataset_id"] = saved_profile["dataset_id"]
    st.session_state["splits"] = splits
    st.session_state["active_experiment"] = None
    st.session_state["confirm_reset_open"] = False
    st.session_state.pop("explorer_feature", None)

    restored_art = (
        _find_matching_baseline(
            saved_profile["dataset_id"],
            info["dataset_hash"],
            schema.target_column,
            user_id=uid,
            date_column=schema.date_column,
            seed=int(seed),
            strict_dataset_dir=True,
        )
        if restore_saved_baseline
        else None
    )
    if restored_art is not None:
        st.session_state["baseline_artifact"] = restored_art
        st.session_state["repair_policy"] = tune_repair_policy_on_validation(
            splits.X_val, splits.y_val, restored_art, seed=restored_art.seed
        )
    else:
        st.session_state["baseline_artifact"] = None
        st.session_state["repair_policy"] = None
    return saved_profile


def _activate_stored_dataset(record: dict[str, Any], *, touch_db: bool = True) -> tuple[bool, str]:
    """Load a stored CSV profile record into active session state and restore any matching model."""
    uid = _current_user_id()
    csv_bytes = load_uploaded_dataset_bytes(record, uploads_dir=UPLOADS_DIR)
    raw_df = load_csv_source(csv_bytes)
    schema = DatasetSchema.from_dict(record["schema"])
    clean_df, info = validate_dataset(raw_df, schema, min_rows=60, require_target=True)
    splits = split_dataset(raw_df, schema, seed=int(record["seed"]))

    st.session_state["raw_df"] = raw_df
    st.session_state["raw_bytes"] = csv_bytes
    st.session_state["clean_df"] = clean_df
    st.session_state["schema"] = schema
    st.session_state["dataset_info"] = info
    st.session_state["dataset_source_label"] = f"Profile CSV ({record['file_name']})"
    st.session_state["active_dataset_id"] = record["dataset_id"]
    st.session_state["splits"] = splits
    st.session_state["active_experiment"] = None
    st.session_state["confirm_reset_open"] = False
    st.session_state.pop("explorer_feature", None)

    art = _find_matching_baseline(
        record["dataset_id"],
        record["dataset_hash"],
        schema.target_column,
        user_id=uid,
        date_column=record.get("date_column"),
        seed=int(record["seed"]),
        strict_dataset_dir=True,
    )
    if art is not None:
        st.session_state["baseline_artifact"] = art
        st.session_state["repair_policy"] = tune_repair_policy_on_validation(
            splits.X_val, splits.y_val, art, seed=art.seed
        )
        if touch_db:
            touch_uploaded_dataset(record["dataset_id"], db_path=DB_PATH, user_id=uid)
        return True, f"Loaded '{record['file_name']}' and restored its trained model ({len(clean_df)} rows)."

    st.session_state["baseline_artifact"] = None
    st.session_state["repair_policy"] = None
    if touch_db:
        touch_uploaded_dataset(record["dataset_id"], db_path=DB_PATH, user_id=uid)
    return False, f"Loaded '{record['file_name']}' ({len(clean_df)} rows). Train a baseline model when ready."


def _train_and_freeze_baseline(seed: int | None = None) -> None:
    uid = _current_user_id()
    splits: DatasetSplits = st.session_state["splits"]
    schema: DatasetSchema = st.session_state["schema"]
    resolved_seed = int(seed if seed is not None else splits.split_metadata.get("seed", 42))
    artifact = train_baseline_model(splits, schema, seed=resolved_seed)
    save_baseline_artifact(artifact, _user_baseline_dir(uid))
    dataset_id = st.session_state.get("active_dataset_id")
    if not dataset_id:
        ds_hash = splits.split_metadata.get("dataset_hash")
        if ds_hash:
            dataset_id = build_dataset_profile_id(
                dataset_hash=str(ds_hash),
                target_column=schema.target_column,
                date_column=schema.date_column,
                seed=int(splits.split_metadata.get("seed", 42)),
                user_id=uid,
            )
    if dataset_id:
        save_baseline_artifact(artifact, _dataset_baseline_dir(str(dataset_id)))
        link_dataset_baseline(
            str(dataset_id),
            model_hash=artifact.model_hash,
            model_version=artifact.model_version,
            created_at=artifact.created_at,
            db_path=DB_PATH,
            user_id=uid,
        )
        touch_uploaded_dataset(str(dataset_id), db_path=DB_PATH, user_id=uid)
    policy = tune_repair_policy_on_validation(splits.X_val, splits.y_val, artifact, seed=resolved_seed)
    st.session_state["baseline_artifact"] = artifact
    st.session_state["repair_policy"] = policy
    st.session_state["active_experiment"] = None


def _render_sidebar() -> str:
    user = _current_user()
    if st.session_state.get("pending_nav_page"):
        st.session_state["nav_page"] = st.session_state["pending_nav_page"]
        st.session_state["pending_nav_page"] = None

    with st.sidebar:
        st.markdown(
            f"""
<div class="mr-brand-block">
<div class="mr-brand-mark">{svg_icon("layers", size=19)}</div>
<div>
<div class="mr-brand-name">ModelReplay</div>
<div class="mr-brand-sub">ML Failure & Recovery Lab</div>
</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        if user is None:
            st.markdown(
                """
<div class="mr-sidebar-status">
<div class="mr-sidebar-status-row"><strong>Workspace Access</strong><span class="mr-status-pill mr-pill-warn">Locked</span></div>
<div>Sign in on the Home page to upload files and run analyses.</div>
</div>
                """,
                unsafe_allow_html=True,
            )
            st.divider()
            st.toggle(
                "Dark mode",
                key="dark_mode_toggle",
                help="Switch the interface between Light and Dark themes.",
            )
            return "Home"

        safe_name = html.escape(str(user["display_name"]))
        safe_handle = html.escape(str(user["username"]))
        st.markdown(
            f"""
<div class="mr-sidebar-status">
<div class="mr-sidebar-status-row"><strong>{safe_name}</strong><span class="mr-status-pill mr-pill-ok">Signed In</span></div>
<div>@{safe_handle}</div>
</div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Log Out", width="stretch", key="sidebar_logout_btn"):
            _logout_user()

        selected = st.radio(
            "Navigation",
            PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.toggle("Dark mode", key="dark_mode_toggle", help="Switch the lab interface and charts between Light and Dark themes.")
        st.divider()

        st.caption("Workspace Telemetry")
        ds_label = st.session_state.get("dataset_source_label")
        if ds_label:
            clean_df = st.session_state["clean_df"]
            ds_hash = st.session_state["dataset_info"]["dataset_hash"]
            st.markdown(
                f"""
<div class="mr-sidebar-status">
<div class="mr-sidebar-status-row"><strong>Dataset</strong><span class="mr-status-pill mr-pill-ok">Ready</span></div>
<div>{len(clean_df)} rows · <span class="mr-mono-chip">{ds_hash}</span></div>
</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
<div class="mr-sidebar-status">
<div class="mr-sidebar-status-row"><strong>Dataset</strong><span class="mr-status-pill mr-pill-info">Pending</span></div>
<div>Upload a CSV file</div>
</div>
                """,
                unsafe_allow_html=True,
            )

        art: BaselineArtifact | None = st.session_state.get("baseline_artifact")
        if art is not None:
            test_mae = art.baseline_metrics["test"]["mae"]
            test_r2 = art.baseline_metrics["test"]["r2"]
            st.markdown(
                f"""
<div class="mr-sidebar-status">
<div class="mr-sidebar-status-row"><strong>Baseline</strong><span class="mr-status-pill mr-pill-ok">Frozen</span></div>
<div>MAE {test_mae:.2f} · R2 {test_r2:.3f} · <span class="mr-mono-chip">{art.model_hash}</span></div>
</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
<div class="mr-sidebar-status">
<div class="mr-sidebar-status-row"><strong>Baseline</strong><span class="mr-status-pill mr-pill-warn">Untrained</span></div>
<div>Train or load artifact</div>
</div>
                """,
                unsafe_allow_html=True,
            )

        exp = st.session_state.get("active_experiment")
        if exp is not None:
            saved_tag = "Saved" if exp.get("is_saved") else "Unsaved"
            pill_cls = "mr-pill-ok" if exp.get("is_saved") else "mr-pill-warn"
            st.markdown(
                f"""
<div class="mr-sidebar-status">
<div class="mr-sidebar-status-row"><strong>Experiment</strong><span class="mr-status-pill {pill_cls}">{saved_tag}</span></div>
<div>Scenario: <code>{exp['truth'].scenario}</code></div>
</div>
                """,
                unsafe_allow_html=True,
            )

        uid = str(user["user_id"])
        runs, _ = list_runs(DB_PATH, limit=200, user_id=uid)
        stored_files, _ = list_uploaded_datasets(DB_PATH, limit=200, user_id=uid)
        st.caption(f"Your Profile files: **{len(stored_files)}** · Analyses: **{len(runs)}**")
    return selected


def _page_home() -> None:
    user = _current_user()
    features = [
        (
            "shield",
            "Safe Testing Sandbox",
            "Your original spreadsheet and trained model are never overwritten. Every test runs on a separate copy first.",
        ),
        (
            "search",
            "Automatic Problem Finder",
            "Without peeking at what you changed, ModelReplay inspects your columns and pinpoints which number went wrong.",
        ),
        (
            "check",
            "Proof Before Fixing",
            "Candidate repairs are tested against your trained model. Any fix that makes accuracy worse is automatically blocked.",
        ),
        (
            "folder",
            "Private Account Profile",
            "Every CSV you upload, every trained model, and every saved report stays stored privately under your own login.",
        ),
    ]
    feature_cards_html = "".join(
        f'<div class="mr-feature-card">'
        f'<div class="mr-feature-head">{svg_icon(icon, size=17)}<span>{title}</span></div>'
        f'<p class="mr-feature-desc">{desc}</p>'
        f"</div>"
        for icon, title, desc in features
    )

    failures = [
        (
            "Missing Entries",
            "Blank or skipped cells in an incoming spreadsheet (for example, missing mileage or weight entries).",
        ),
        (
            "Wrong Measurement Units",
            "Numbers entered in the wrong scale—such as quintals instead of kilograms (100x difference).",
        ),
        (
            "Extreme Typo Spikes",
            "Sudden unrealistic numbers caused by extra zeros, sensor glitches, or manual typing mistakes.",
        ),
    ]
    failure_cards_html = "".join(
        f'<div class="mr-feature-card">'
        f'<div class="mr-feature-head">{svg_icon("alert", size=16)}<span>{ftitle}</span></div>'
        f'<p class="mr-feature-desc">{fdesc}</p>'
        f"</div>"
        for ftitle, fdesc in failures
    )

    phases = [
        (
            "PHASE 1",
            "Dataset & Baseline",
            "database",
            "Setup · Learn Normal Patterns",
            [
                (
                    "Step 1.1 · Upload & Check Your File",
                    "Upload a <code>.csv</code> spreadsheet. The app checks that values are valid, hides any unfair answer-hint columns, and splits rows into learning and testing groups.",
                ),
                (
                    "Step 1.2 · Learn Normal Behavior",
                    "The prediction model learns from the clean data, records its normal accuracy, and remembers what healthy numbers look like for later checks.",
                ),
            ],
        ),
        (
            "PHASE 2",
            "Incident Simulator → Diagnosis",
            "search",
            "Test & Spot What Broke",
            [
                (
                    "Step 2.1 · Practice a Data Mistake",
                    "Create a safe copy of test data and add a realistic error—such as missing entries, wrong measurement units, or sudden extreme typos.",
                ),
                (
                    "Step 2.2 · Find the Broken Column",
                    "Without peeking at the added mistake, the tool compares the messy copy to normal data to pinpoint which column looks wrong and explain why.",
                ),
            ],
        ),
        (
            "PHASE 3",
            "Diagnosis & Recovery → Profile",
            "shield",
            "Fix Safely & Prove Results",
            [
                (
                    "Step 3.1 · Test Fixes on Safe Copies",
                    "Try clean fixes—like converting units, filling blanks, or replacing extreme values—on separate copies. Any fix that makes errors worse is blocked, and unsure cases ask for human review.",
                ),
                (
                    "Step 3.2 · Save & Revisit Anytime",
                    "Measure how much accuracy came back, save downloadable reports, and revisit any uploaded file or past analysis in your personal Profile.",
                ),
            ],
        ),
    ]

    phase_cards_html = []
    for phase_tag, slide_hint, icon, phase_title, sub_steps in phases:
        steps_html = "".join(
            f'<div class="mr-hier-step">'
            f'<div class="mr-hier-step-title">{st_title}</div>'
            f'<p class="mr-hier-step-desc">{st_desc}</p>'
            f"</div>"
            for st_title, st_desc in sub_steps
        )
        phase_cards_html.append(
            f'<div class="mr-hier-phase">'
            f'<div class="mr-hier-phase-head"><span class="mr-hier-phase-tag">{phase_tag}</span>'
            f'<span class="mr-hier-slide">{slide_hint}</span></div>'
            f'<div class="mr-hier-phase-title">{svg_icon(icon, size=16)}{phase_title}</div>'
            f'<div class="mr-hier-children">{steps_html}</div>'
            f"</div>"
        )

    st.markdown(
        f"""
<div class="mr-hier-wrap">
<div class="mr-hero" style="margin-bottom:0;">
<div class="mr-hero-top">
<span class="mr-eyebrow"><span class="mr-live-dot"></span>LOCAL-FIRST ML QUALITY &amp; RECOVERY LAB</span>
</div>
<h1>ModelReplay — Data Problem &amp; Recovery Lab</h1>
<p>A safe testing tool that shows why a prediction model goes wrong when messy spreadsheet data arrives, finds the problem column automatically, tests fixes on a copy, and proves whether accuracy actually improves.</p>
</div>
<div class="mr-feature-grid">{feature_cards_html}</div>
<div class="mr-hier-why-grid">
<div class="mr-hier-why-card">
<div class="mr-hier-step-title">Why It Exists · The Problem</div>
<p class="mr-hier-step-desc">Prediction tools quietly give bad answers when incoming files have blank cells, wrong units (like quintals instead of kg), or typo spikes—without showing an error message.</p>
</div>
<div class="mr-hier-why-card">
<div class="mr-hier-step-title">How It Works · The Safety Rule</div>
<p class="mr-hier-step-desc">Your original file and trained model are never changed. Every simulated mistake and candidate fix runs on a separate copy first so bad edits are caught before causing harm.</p>
</div>
</div>
<div class="mr-hier-stem"></div>
<div class="mr-hier-branches">{"".join(phase_cards_html)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("Types of Data Mistakes ModelReplay Catches", "alert")
    st.markdown(f'<div class="mr-failure-grid">{failure_cards_html}</div>', unsafe_allow_html=True)

    with st.expander("What kind of CSV files work with ModelReplay?"):
        st.markdown(
            "- Any standard `.csv` spreadsheet with at least **60 rows**.\n"
            "- At least one **plain number column** that you want to predict (for example, `Selling_Price`, `Sales`, or `modal_price`).\n"
            "- Everything runs **100% locally on your own computer**—no external accounts or paid services needed."
        )

    st.divider()
    if user is not None:
        safe_name = html.escape(str(user["display_name"]))
        safe_handle = html.escape(str(user["username"]))
        st.markdown(
            f"""
<div class="mr-auth-banner">
<strong>Signed in as {safe_name}</strong> (<code>@{safe_handle}</code>) — You have full access to all lab pages and your private Profile.
</div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2, b3 = st.columns(3)
        with b1:
            st.button(
                "Go to Dataset & Baseline",
                type="primary",
                width="stretch",
                on_click=_navigate_to,
                args=("Dataset & Baseline",),
            )
        with b2:
            st.button(
                "Open My Profile",
                width="stretch",
                on_click=_navigate_to,
                args=("Profile",),
            )
        with b3:
            st.button(
                "Open Experiment History",
                width="stretch",
                on_click=_navigate_to,
                args=("Experiment History",),
            )
        return

    render_section_title("Sign In or Create an Account to Enter the Lab", "lock")
    st.caption("Read how ModelReplay works above, then log in or create a local account below to access the workspace.")

    tab_login, tab_register = st.tabs(["Log In", "Create Account"])
    with tab_login:
        with st.form("home_login_form", clear_on_submit=False):
            login_user = st.text_input("Username", placeholder="e.g. meet_parekh", key="login_username")
            login_pw = st.text_input("Password", type="password", key="login_password")
            login_submit = st.form_submit_button("Log In & Enter Lab", type="primary", width="stretch")

        if login_submit:
            try:
                authed = authenticate_user(username=login_user, password=login_pw, db_path=DB_PATH)
                _complete_login(authed, f"Welcome back, {authed['display_name']}!")
            except (AuthError, StorageError) as exc:
                st.error(str(exc))

    with tab_register:
        with st.form("home_register_form", clear_on_submit=False):
            reg_name = st.text_input("Your Name", placeholder="e.g. Meet Parekh", key="reg_display_name")
            reg_user = st.text_input(
                "Choose a Username",
                placeholder="3-40 letters/numbers (e.g. meet_parekh)",
                key="reg_username",
            )
            reg_email = st.text_input("Email (optional)", placeholder="name@example.com", key="reg_email")
            reg_pw = st.text_input("Create Password (at least 6 characters)", type="password", key="reg_password")
            reg_pw2 = st.text_input("Confirm Password", type="password", key="reg_password_confirm")
            reg_submit = st.form_submit_button("Create Account & Enter Lab", type="primary", width="stretch")

        if reg_submit:
            if reg_pw != reg_pw2:
                st.error("Passwords do not match. Please type the same password twice.")
            else:
                try:
                    created = register_user(
                        username=reg_user,
                        display_name=reg_name,
                        password=reg_pw,
                        email=reg_email,
                        db_path=DB_PATH,
                    )
                    _complete_login(created, f"Account created! Welcome, {created['display_name']}.")
                except (AuthError, StorageError) as exc:
                    st.error(str(exc))


def _render_dataset_profiling_panel(
    *,
    clean_df: pd.DataFrame,
    schema: DatasetSchema,
    splits: DatasetSplits,
    info: dict[str, Any],
    source_label: str,
    theme: str,
    explorer_key: str,
    show_header: bool = True,
) -> None:
    """Render dataset KPIs, completeness, split timeline, data types/missing table, distribution chart, and preview."""
    for w in info.get("warnings", []):
        st.warning(w)

    if show_header:
        render_section_title(f"Dataset Profile — {source_label}", "database")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", f"{info['row_count']}")
    k2.metric("Columns", f"{info['column_count']}")
    k3.metric("Split Method", splits.split_metadata["split_method"])
    k4.metric("Dataset SHA-256", info["dataset_hash"])

    completeness = float(1.0 - clean_df.isna().mean().mean())
    st.caption(f"Overall Feature Completeness: **{completeness:.1%}** non-missing cells")
    st.progress(min(max(completeness, 0.0), 1.0))

    st.plotly_chart(plot_split_timeline(splits.split_metadata, theme=theme), theme=None, width="stretch")
    split_sum = summarize_dataset_split(splits.split_metadata)
    if split_sum["total_rows"] > 0:
        sp_parts = ", ".join(f"{s['label']} {s['rows']:,} ({s['pct']:.1f}%)" for s in split_sum["splits"])
        render_chart_oneline(
            f"<strong>Dataset Split Chart:</strong> Splits <strong>{split_sum['total_rows']:,}</strong> rows "
            f"({html.escape(str(split_sum['split_method']))}) into {sp_parts}, because test rows stay untouched for fair scoring."
        )

    tab_prof, tab_dist, tab_prev = st.tabs(
        ["Schema & Feature Profile", "Feature Distribution Explorer", "Data Preview (Top 15 Rows)"]
    )
    with tab_prof:
        st.dataframe(summarize_dataframe(clean_df, schema), width="stretch", hide_index=True)
    with tab_dist:
        num_cols = [
            c
            for c in (list(schema.numeric_features) + [schema.target_column])
            if c in clean_df.columns
        ]
        if not num_cols:
            st.info("No numeric columns are available to plot in the current dataset.")
        else:
            if st.session_state.get(explorer_key) not in num_cols:
                st.session_state[explorer_key] = num_cols[0]
            exp_col = st.selectbox("Select Numeric Column to Inspect", num_cols, key=explorer_key)
            exp_unit = (
                schema.target_unit
                if exp_col == schema.target_column
                else str(schema.feature_specs.get(exp_col, {}).get("unit", ""))
            )
            st.plotly_chart(
                plot_feature_distribution_explorer(clean_df, exp_col, unit=exp_unit, theme=theme),
                theme=None,
                width="stretch",
            )
            vals_num = pd.to_numeric(clean_df[exp_col], errors="coerce").dropna()
            if len(vals_num) > 0:
                q25, med_v, q75 = np.quantile(vals_num, [0.25, 0.50, 0.75])
                u_sfx = f" {html.escape(exp_unit)}" if exp_unit else ""
                render_chart_oneline(
                    f"<strong>Distribution Graph (<code>{html.escape(exp_col)}</code>):</strong> Median is "
                    f"<strong>{med_v:,.2f}{u_sfx}</strong> (middle 50%: {q25:,.2f}–{q75:,.2f} across {len(vals_num):,} rows), "
                    "showing where normal values cluster."
                )
    with tab_prev:
        st.dataframe(clean_df.head(15), width="stretch", hide_index=True)


def _render_baseline_results_panel(
    *,
    art: BaselineArtifact,
    splits: DatasetSplits | None,
    schema: DatasetSchema,
    theme: str,
) -> None:
    """Render frozen baseline banner, split summary, metrics, generalization analysis, and charts."""
    unit_label = str(art.schema.target_unit or schema.target_unit or "units")
    splits_match_art = (
        splits is not None
        and splits.split_metadata.get("dataset_hash") == art.split_metadata.get("dataset_hash")
    )
    active_split_meta = splits.split_metadata if splits_match_art else art.split_metadata

    st.markdown(
        f"**Frozen Model Fingerprint:** `{art.model_hash}` · **Version:** `{art.model_version}` · **Target Unit:** `{unit_label}`"
    )
    render_frozen_baseline_banner(art.model_hash, art.model_version, unit_label)

    render_dataset_split_summary(active_split_meta, baseline_metrics=art.baseline_metrics)

    render_generalization_analysis(
        art.baseline_metrics,
        target_unit=unit_label,
        target_column=art.schema.target_column,
    )
    st.plotly_chart(
        plot_generalization_comparison(art.baseline_metrics, target_unit=unit_label, theme=theme),
        theme=None,
        width="stretch",
    )
    render_generalization_chart_note(
        art.baseline_metrics,
        target_unit=unit_label,
        target_column=art.schema.target_column,
    )

    test_preds = predict_with_frozen_model(art, splits.X_test) if splits_match_art else None

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(plot_feature_importances(art.feature_importances, theme=theme), theme=None, width="stretch")
        render_baseline_chart_note(
            "feature_importance",
            target_column=art.schema.target_column,
            target_unit=unit_label,
            importances=art.feature_importances,
        )
    with ch2:
        if test_preds is not None:
            st.plotly_chart(
                plot_predicted_vs_actual(
                    splits.y_test,
                    test_preds,
                    split_label="Held-Out Test",
                    target_unit=unit_label,
                    theme=theme,
                ),
                theme=None,
                width="stretch",
            )
            render_baseline_chart_note(
                "predicted_vs_actual",
                target_column=art.schema.target_column,
                target_unit=unit_label,
                y_true=splits.y_test,
                y_pred=test_preds,
            )

    if test_preds is not None:
        render_section_title("Residual Error Analysis (Held-Out Test)", "chart")
        st.plotly_chart(
            plot_residual_errors(
                splits.y_test,
                test_preds,
                split_label="Held-Out Test",
                target_unit=unit_label,
                theme=theme,
            ),
            theme=None,
            width="stretch",
        )
        render_residual_analysis_note(
            splits.y_test,
            test_preds,
            target_column=art.schema.target_column,
            target_unit=unit_label,
        )


def _page_dataset_baseline(theme: str) -> None:
    render_page_header(
        "Dataset & Baseline Model",
        "Upload and validate a tabular CSV dataset, inspect distributions, and freeze the baseline pipeline.",
        "database",
    )

    uploaded = st.file_uploader(
        "Upload Tabular CSV (.csv only)",
        type=["csv"],
        help="Only .csv files are shown and accepted (UTF-8 CSV with >= 60 rows, numeric finite target, and valid feature columns).",
    )
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            raw_df = load_csv_source(raw_bytes)
            cols = list(raw_df.columns)
            numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(raw_df[c])]
            target_options = numeric_cols if numeric_cols else cols
            if "modal_price" in target_options:
                default_target_idx = target_options.index("modal_price")
            elif "Selling_Price" in target_options:
                default_target_idx = target_options.index("Selling_Price")
            elif numeric_cols:
                default_target_idx = len(target_options) - 1
            else:
                default_target_idx = len(target_options) - 1
            date_choices = ["<None (non-temporal seeded split)>"] + cols
            default_date_idx = date_choices.index("date") if "date" in date_choices else 0

            m1, m2, m3 = st.columns(3)
            with m1:
                target_col = st.selectbox("Target Column (numeric)", target_options, index=default_target_idx)
            with m2:
                date_choice = st.selectbox("Date Column (chronological split)", date_choices, index=default_date_idx)
                date_col = None if date_choice.startswith("<None") else date_choice
            with m3:
                up_seed = int(st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="upload_seed"))

            if st.button("Validate & Update Dataset", type="primary"):
                saved_profile = _validate_and_persist_dataset(
                    raw_df=raw_df,
                    raw_bytes=raw_bytes,
                    file_name=uploaded.name,
                    target_col=target_col,
                    date_col=date_col,
                    seed=up_seed,
                    restore_saved_baseline=False,
                )
                _set_flash(
                    f"Validated, updated, and saved '{saved_profile['file_name']}' to your Profile ({saved_profile['row_count']} rows)."
                )
                st.rerun()
        except DataValidationError as exc:
            st.error(f"CSV Validation Failed: {exc}")
        except Exception as exc:
            st.error(f"Could not process uploaded file: {exc}")
    elif st.session_state.get("raw_df") is not None and st.session_state.get("schema") is not None:
        active_raw: pd.DataFrame = st.session_state["raw_df"]
        active_schema: DatasetSchema = st.session_state["schema"]
        active_splits: DatasetSplits | None = st.session_state.get("splits")
        active_bytes: bytes = st.session_state.get("raw_bytes") or active_raw.to_csv(index=False).encode("utf-8")
        active_name = str(st.session_state.get("dataset_source_label") or "dataset.csv")
        if "(" in active_name and active_name.endswith(")"):
            active_name = active_name.split("(", 1)[1][:-1]

        with st.expander("Update Target, Date Column, or Seed for Loaded Dataset", expanded=False):
            try:
                cols = list(active_raw.columns)
                numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(active_raw[c])]
                target_options = numeric_cols if numeric_cols else cols
                t_idx = target_options.index(active_schema.target_column) if active_schema.target_column in target_options else 0
                date_choices = ["<None (non-temporal seeded split)>"] + cols
                d_idx = date_choices.index(active_schema.date_column) if active_schema.date_column in date_choices else 0
                curr_seed = int(active_splits.split_metadata.get("seed", 42)) if active_splits else 42

                u1, u2, u3 = st.columns(3)
                with u1:
                    upd_target = st.selectbox("Target Column (numeric)", target_options, index=t_idx, key="upd_target_col")
                with u2:
                    upd_date_choice = st.selectbox("Date Column (chronological split)", date_choices, index=d_idx, key="upd_date_col")
                    upd_date = None if upd_date_choice.startswith("<None") else upd_date_choice
                with u3:
                    upd_seed = int(st.number_input("Seed", min_value=0, max_value=99999, value=curr_seed, step=1, key="upd_seed"))

                if st.button("Validate & Update Dataset", type="primary", key="update_active_ds_btn"):
                    saved_profile = _validate_and_persist_dataset(
                        raw_df=active_raw,
                        raw_bytes=active_bytes,
                        file_name=active_name,
                        target_col=upd_target,
                        date_col=upd_date,
                        seed=upd_seed,
                        restore_saved_baseline=True,
                    )
                    _set_flash(
                        f"Validated and updated '{saved_profile['file_name']}' in your Profile ({saved_profile['row_count']} rows)."
                    )
                    st.rerun()
            except DataValidationError as exc:
                st.error(f"CSV Validation Failed: {exc}")
            except Exception as exc:
                st.error(f"Could not update active dataset: {exc}")

    clean_df: pd.DataFrame | None = st.session_state.get("clean_df")
    schema: DatasetSchema | None = st.session_state.get("schema")
    splits: DatasetSplits | None = st.session_state.get("splits")

    if clean_df is None or schema is None or splits is None:
        st.info("Upload and validate a CSV file above to inspect features and train the baseline model.")
        user_b_dir = _user_baseline_dir()
        if (user_b_dir / "baseline_bundle.joblib").exists():
            if st.button("Load Previously Saved Baseline Artifact"):
                try:
                    art = load_baseline_artifact(user_b_dir, allowed_root=ARTIFACT_ROOT)
                    st.session_state["baseline_artifact"] = art
                    st.session_state["schema"] = art.schema
                    st.session_state["active_dataset_id"] = None
                    st.session_state["repair_policy"] = default_repair_policy()
                    st.session_state["active_experiment"] = None
                    st.session_state.pop("explorer_feature", None)
                    _set_flash(f"Loaded trusted baseline artifact `{art.model_hash}`.")
                    st.rerun()
                except BaselineArtifactError as exc:
                    st.error(str(exc))
        return

    st.divider()
    info = st.session_state["dataset_info"]
    _render_dataset_profiling_panel(
        clean_df=clean_df,
        schema=schema,
        splits=splits,
        info=info,
        source_label=str(st.session_state["dataset_source_label"]),
        theme=theme,
        explorer_key="explorer_feature",
        show_header=True,
    )

    st.divider()
    render_section_title("Baseline Model & Validation Policy", "cpu")
    model_seed = int(splits.split_metadata.get("seed", 42))
    st.caption(f"Random Seed (saved during Validate & Update Dataset): **{model_seed}**")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Train & Freeze Baseline Model", type="primary", width="stretch"):
            with st.spinner("Fitting RandomForestRegressor + IsolationForest on training split & tuning policy on validation..."):
                _train_and_freeze_baseline(seed=model_seed)
            _set_flash("Baseline model trained, verified, saved locally, and frozen.")
            st.rerun()
    with b2:
        if st.button("Load Saved Baseline Artifact", width="stretch"):
            try:
                art = load_baseline_artifact(_user_baseline_dir(), allowed_root=ARTIFACT_ROOT)
                s_obj = st.session_state.get("splits")
                if s_obj is not None and s_obj.split_metadata.get("dataset_hash") != art.split_metadata.get("dataset_hash"):
                    st.error(
                        f"The saved baseline model belongs to a different dataset (`{art.schema.dataset_name}`). "
                        "Click **Train & Freeze Baseline Model** to train a model for the dataset you currently loaded."
                    )
                else:
                    st.session_state["baseline_artifact"] = art
                    st.session_state["schema"] = art.schema
                    if s_obj is not None:
                        st.session_state["repair_policy"] = tune_repair_policy_on_validation(
                            s_obj.X_val, s_obj.y_val, art, seed=art.seed
                        )
                    else:
                        st.session_state["repair_policy"] = default_repair_policy()
                    st.session_state["active_experiment"] = None
                    _set_flash(f"Loaded trusted local artifact `{art.model_hash}` (checksum verified).")
                    st.rerun()
            except BaselineArtifactError as exc:
                st.error(str(exc))

    art: BaselineArtifact | None = st.session_state.get("baseline_artifact")
    if art is None:
        st.warning("Train or load the frozen baseline model to unlock incident simulation and recovery.")
        render_dataset_split_summary(splits.split_metadata)
        return

    _render_baseline_results_panel(art=art, splits=splits, schema=schema, theme=theme)

    policy: RepairPolicy | None = st.session_state.get("repair_policy")
    if policy is not None:
        with st.expander("Validation-Tuned & Frozen Repair Policy Details"):
            st.json(policy.to_dict())


def _page_incident_simulator(theme: str) -> None:
    render_page_header(
        "Incident Simulator",
        "Inject deterministic failures into a deep copy of held-out features. Original splits, labels, and the frozen baseline model stay untouched.",
        "zap",
    )

    art: BaselineArtifact | None = st.session_state.get("baseline_artifact")
    if art is None:
        st.warning("No frozen baseline model is active. Train or load a baseline on **Dataset & Baseline** first.")
        st.button("Go to Dataset & Baseline", on_click=_navigate_to, args=("Dataset & Baseline",))
        return

    splits: DatasetSplits | None = st.session_state.get("splits")
    schema = art.schema
    splits_match = (
        splits is not None
        and splits.split_metadata.get("dataset_hash") == art.split_metadata.get("dataset_hash")
    )

    batch_options = []
    if splits_match:
        batch_options.extend(
            [
                "Held-Out Test Split (Labelled)",
                "Validation Split (Labelled)",
                "Unlabelled Held-Out Batch (Labels Stripped)",
            ]
        )
    batch_options.append("Upload Unlabelled Live CSV Batch")

    # Selectbox 0: Target Evaluation Batch
    batch_source = st.selectbox("Target Evaluation Batch", batch_options)

    clean_X: pd.DataFrame | None = None
    y_true: pd.Series | None = None
    eval_split_label = "test"
    batch_hash = art.split_metadata.get("dataset_hash", "unknown")

    if batch_source == "Held-Out Test Split (Labelled)" and splits_match and splits is not None:
        clean_X = splits.X_test
        y_true = splits.y_test
        eval_split_label = "test"
    elif batch_source == "Validation Split (Labelled)" and splits_match and splits is not None:
        clean_X = splits.X_val
        y_true = splits.y_val
        eval_split_label = "validation"
    elif batch_source == "Unlabelled Held-Out Batch (Labels Stripped)" and splits_match and splits is not None:
        clean_X = splits.X_test.copy(deep=True)
        y_true = None
        eval_split_label = "unlabelled_test_features"
    else:
        up_batch = st.file_uploader(
            "Upload Unlabelled Feature Batch CSV (.csv only)",
            type=["csv"],
            key="unlabelled_upload",
            help="Only .csv files are shown and accepted.",
        )
        if up_batch is not None:
            try:
                raw_b = load_csv_source(up_batch.getvalue())
                validated_b, b_info = validate_unlabelled_batch(raw_b, schema)
                clean_X = validated_b[schema.model_input_columns].copy(deep=True)
                y_true = validated_b[schema.target_column].copy(deep=True) if b_info["has_labels"] else None
                eval_split_label = "uploaded_labelled" if b_info["has_labels"] else "uploaded_unlabelled"
                batch_hash = b_info["dataset_hash"]
                st.success(f"Loaded batch ({b_info['row_count']} rows, labelled={b_info['has_labels']}).")
            except DataValidationError as exc:
                st.error(f"Batch validation error: {exc}")

    if y_true is None and clean_X is not None:
        st.info("Unlabelled batch mode active: diagnosis and candidate constraint validation will run, and accuracy/recovery % will be marked N/A.")

    st.divider()
    eligible_features = schema.eligible_simulation_features
    if not eligible_features:
        st.error("No eligible numeric features available for simulation.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        # Selectbox 1: Failure Scenario
        scenario = st.selectbox(
            "Failure Scenario",
            ["unit_mismatch", "missing_values", "numeric_spikes", "clean"],
            format_func=lambda s: {
                "unit_mismatch": "Unit Mismatch (scale shift)",
                "missing_values": "Missing Values (random NaN masking)",
                "numeric_spikes": "Numeric Spikes (extreme outliers)",
                "clean": "Clean Control (no-fault check)",
            }[s],
            help="Choose a controlled data-quality failure or clean no-op batch.",
        )
    with c2:
        default_feat_idx = eligible_features.index("arrivals_kg") if "arrivals_kg" in eligible_features else 0
        # Selectbox 2: Target Numeric Feature
        target_feature = st.selectbox(
            "Target Numeric Feature",
            eligible_features,
            index=default_feat_idx,
            disabled=(scenario == "clean"),
            help="Target, date, and ID columns are excluded automatically.",
        )
    with c3:
        sim_seed = int(st.number_input("Incident Random Seed", min_value=0, max_value=99999, value=42, step=1))

    missing_rate = 0.25
    unit_factor = 0.01
    unit_fraction = 1.0
    spike_rate = 0.15
    spike_mult = 10.0
    spike_dir = "high"

    if scenario == "missing_values":
        missing_pct = st.slider("Missingness Rate (%)", min_value=5, max_value=60, value=30, step=5)
        missing_rate = missing_pct / 100.0
    elif scenario == "unit_mismatch":
        u1, u2 = st.columns(2)
        with u1:
            unit_preset = st.selectbox(
                "Unit Mismatch Factor",
                [
                    "Quintal reported instead of kg (0.01x) [Known Rule]",
                    "100x scale inflation (100.0x) [Known Rule]",
                    "Tonnes / 0.001x scale (0.001x) [Unverified/Unknown]",
                    "Custom Factor",
                ],
            )
            if unit_preset.startswith("Quintal"):
                unit_factor = 0.01
            elif unit_preset.startswith("100x"):
                unit_factor = 100.0
            elif unit_preset.startswith("Tonnes"):
                unit_factor = 0.001
            else:
                unit_factor = float(
                    st.number_input("Custom Unit Multiplier (!= 1.0)", min_value=0.0001, max_value=10000.0, value=0.05, format="%.4f")
                )
        with u2:
            unit_frac_pct = st.slider("Affected Batch Rows (%)", min_value=10, max_value=100, value=100, step=10)
            unit_fraction = unit_frac_pct / 100.0
    elif scenario == "numeric_spikes":
        s1, s2, s3 = st.columns(3)
        with s1:
            spike_pct = st.slider("Corrupted Rows (%)", min_value=5, max_value=45, value=15, step=5)
            spike_rate = spike_pct / 100.0
        with s2:
            spike_mult = float(st.slider("Spike Magnitude (x)", min_value=2, max_value=25, value=10, step=1))
        with s3:
            spike_dir = st.selectbox("Spike Direction", ["high", "low", "mixed"])
    else:
        st.caption("Clean control batch runs with zero injected corruptions to verify false-positive rate.")

    b_run, b_reset = st.columns([2, 1])
    with b_run:
        run_clicked = st.button("Run Experiment", type="primary", width="stretch", disabled=(clean_X is None))
    with b_reset:
        reset_clicked = st.button(
            "Reset Experiment",
            width="stretch",
            disabled=(st.session_state.get("active_experiment") is None),
        )

    if reset_clicked:
        active_exp = st.session_state.get("active_experiment")
        if active_exp is not None and not active_exp.get("is_saved", False):
            st.session_state["confirm_reset_open"] = True
        else:
            st.session_state["active_experiment"] = None
            st.session_state["confirm_reset_open"] = False
            _set_flash("Active experiment cleared.")
            st.rerun()

    if st.session_state.get("confirm_reset_open"):
        st.warning("The current incident has not been evaluated and saved yet. Discard active run?")
        rc1, rc2 = st.columns(2)
        with rc1:
            if st.button("Confirm Discard & Reset", type="primary", width="stretch"):
                st.session_state["active_experiment"] = None
                st.session_state["confirm_reset_open"] = False
                st.rerun()
        with rc2:
            if st.button("Cancel", width="stretch"):
                st.session_state["confirm_reset_open"] = False
                st.rerun()

    if run_clicked and clean_X is not None:
        try:
            t0 = time.perf_counter()
            inc_res: IncidentResult = simulate_incident(
                clean_X,
                schema,
                scenario=scenario,
                feature=None if scenario == "clean" else target_feature,
                seed=sim_seed,
                missing_rate=missing_rate,
                unit_factor=unit_factor,
                unit_affected_fraction=unit_fraction,
                spike_rate=spike_rate,
                spike_multiplier=spike_mult,
                spike_direction=spike_dir,
            )
            policy: RepairPolicy = st.session_state.get("repair_policy") or default_repair_policy()
            diag: DiagnosisReport = diagnose_batch(
                inc_res.corrupted_X,
                art,
                thresholds=policy.diagnosis_thresholds,
            )
            elapsed = time.perf_counter() - t0
            st.session_state["active_experiment"] = {
                "clean_X": clean_X.copy(deep=True),
                "y_true": y_true.copy(deep=True) if y_true is not None else None,
                "corrupted_X": inc_res.corrupted_X,
                "truth": inc_res.truth,
                "diagnosis": diag,
                "evaluation": None,
                "candidates": None,
                "saved_record": None,
                "is_saved": False,
                "evaluation_split": eval_split_label,
                "evaluation_batch_label": batch_source,
                "dataset_id": st.session_state.get("active_dataset_id") or "",
                "dataset_hash": batch_hash,
                "seed": sim_seed,
                "diag_runtime_seconds": elapsed,
            }
            st.session_state["confirm_reset_open"] = False
            _set_flash(f"Incident simulated: {inc_res.truth.description} Proceed to Diagnosis & Recovery.")
            st.rerun()
        except IncidentConfigError as exc:
            st.error(f"Invalid incident configuration: {exc}")

    exp = st.session_state.get("active_experiment")
    if exp is None:
        st.info("Configure an incident above and click **Run Experiment** to inspect corrupted vs clean distributions.")
        return

    truth = exp["truth"]
    diag = exp["diagnosis"]
    st.divider()
    render_section_title("Simulated Batch Impact Preview", "chart")
    p_feat = truth.target_feature or schema.eligible_simulation_features[0]
    unit = str(schema.feature_specs.get(p_feat, {}).get("unit", ""))

    n_total = len(exp["clean_X"])
    n_mutated = len(truth.affected_row_indices)
    mutated_ratio = n_mutated / max(n_total, 1)

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Scenario", truth.scenario)
    col_b.metric("Target Feature", truth.target_feature or "None (Clean)")
    col_c.metric("Mutated Rows", f"{n_mutated} / {n_total} ({mutated_ratio:.1%})")
    col_d.metric("Flagged (Truth-Blind)", ", ".join(diag.flagged_features) or "None")

    st.progress(min(max(mutated_ratio, 0.0), 1.0))

    clean_preds = predict_with_frozen_model(art, exp["clean_X"])
    corr_preds = predict_with_frozen_model(art, exp["corrupted_X"])

    if exp.get("y_true") is not None:
        y_arr = np.asarray(exp["y_true"], dtype=float)
        c_mae = float(np.mean(np.abs(y_arr - clean_preds)))
        k_mae = float(np.mean(np.abs(y_arr - corr_preds)))
        st.metric(
            "Frozen Model Prediction MAE Impact",
            f"{k_mae:.2f} {schema.target_unit}",
            delta=f"{k_mae - c_mae:+.2f} vs clean ({c_mae:.2f})",
            delta_color="inverse",
        )

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(
            plot_distribution_comparison(
                exp["clean_X"][p_feat],
                exp["corrupted_X"][p_feat],
                feature_name=p_feat,
                unit=unit,
                theme=theme,
            ),
            theme=None,
            width="stretch",
        )
        c_vals = pd.to_numeric(exp["clean_X"][p_feat], errors="coerce").dropna()
        k_vals = pd.to_numeric(exp["corrupted_X"][p_feat], errors="coerce").dropna()
        c_med_txt = f"{float(c_vals.median()):,.2f}" if len(c_vals) > 0 else "N/A"
        k_med_txt = f"{float(k_vals.median()):,.2f}" if len(k_vals) > 0 else "N/A"
        render_chart_oneline(
            f"<strong>Distribution Shift Graph (<code>{html.escape(p_feat)}</code>):</strong> Corrupted median is "
            f"<strong>{k_med_txt}</strong> vs clean <strong>{c_med_txt}</strong>, because the simulated fault changed this column."
        )
    with v2:
        st.plotly_chart(
            plot_prediction_shift_scatter(
                clean_preds,
                corr_preds,
                target_unit=schema.target_unit,
                theme=theme,
            ),
            theme=None,
            width="stretch",
        )
        mean_drift = float(np.mean(np.asarray(corr_preds, dtype=float) - np.asarray(clean_preds, dtype=float)))
        render_chart_oneline(
            f"<strong>Prediction Drift Graph:</strong> Average prediction shifted by <strong>{mean_drift:+,.2f} "
            f"{html.escape(schema.target_unit)}</strong>, because broken inputs push outputs away from the clean line."
        )

    if n_mutated > 0 and truth.target_feature:
        with st.expander("Sample Mutated Rows (Clean vs Corrupted Comparison)"):
            sample_idx = truth.affected_row_indices[:12]
            diff_df = pd.DataFrame(
                {
                    "row_index": sample_idx,
                    f"clean_{p_feat}": exp["clean_X"].iloc[sample_idx][p_feat].to_numpy(),
                    f"corrupted_{p_feat}": exp["corrupted_X"].iloc[sample_idx][p_feat].to_numpy(),
                    "clean_pred": np.round(clean_preds[sample_idx], 2),
                    "corrupted_pred": np.round(corr_preds[sample_idx], 2),
                }
            )
            st.dataframe(diff_df, width="stretch", hide_index=True)

    st.button(
        "Proceed to Diagnosis & Recovery",
        type="primary",
        on_click=_navigate_to,
        args=("Diagnosis & Recovery",),
    )


def _page_diagnosis_recovery(theme: str) -> None:
    render_page_header(
        "Diagnosis & Recovery",
        "Truth-blind statistical/schema diagnosis paired with isolated candidate repair validation on the frozen baseline model.",
        "search",
    )

    art: BaselineArtifact | None = st.session_state.get("baseline_artifact")
    exp: dict[str, Any] | None = st.session_state.get("active_experiment")

    if art is None:
        st.warning("Train or load a baseline model first on **Dataset & Baseline**.")
        return
    if exp is None:
        st.info("No active experiment running. Simulate an incident on **Incident Simulator** first.")
        st.button("Go to Incident Simulator", on_click=_navigate_to, args=("Incident Simulator",))
        return

    diag: DiagnosisReport = exp["diagnosis"]
    policy: RepairPolicy = st.session_state.get("repair_policy") or default_repair_policy()
    schema = art.schema

    status_map = {
        "clean": ("Clean Batch", "mr-pill-ok"),
        "benign_drift": ("Benign Drift (No Error Flagged)", "mr-pill-info"),
        "incident_detected": ("Incident Detected", "mr-pill-warn"),
        "manual_review_required": ("Manual Review Required", "mr-pill-err"),
        "schema_invalid": ("Schema Invalid", "mr-pill-err"),
    }
    label, css_cls = status_map.get(diag.overall_status, (diag.overall_status, "mr-pill-info"))
    st.markdown(
        f'<span class="mr-status-pill {css_cls}">{label}</span> &nbsp; {diag.summary_message}',
        unsafe_allow_html=True,
    )

    if diag.schema_issues:
        for issue in diag.schema_issues:
            st.warning(issue)

    findings_dicts = [f.to_dict() for f in diag.feature_findings]
    row_anom = diag.row_anomaly_summary

    d_left, d_right = st.columns([2, 1])
    with d_left:
        st.plotly_chart(plot_diagnosis_severity(findings_dicts, theme=theme), theme=None, width="stretch")
        if findings_dicts:
            top_f = max(findings_dicts, key=lambda r: float(r.get("severity_score", 0.0)))
            render_chart_oneline(
                f"<strong>Column Severity Graph:</strong> Highest score is <code>{html.escape(str(top_f['feature']))}</code> "
                f"(<strong>{float(top_f['severity_score']):.2f}</strong>, {html.escape(str(top_f['suspected_cause']))}), "
                "detected automatically against clean training bounds."
            )
    with d_right:
        if row_anom.get("anomaly_rate") is not None:
            st.plotly_chart(
                plot_anomaly_gauge(
                    float(row_anom["anomaly_rate"]),
                    float(row_anom["train_baseline_anomaly_rate"]),
                    theme=theme,
                ),
                theme=None,
                width="stretch",
            )
            render_chart_oneline(
                f"<strong>Row Anomaly Chart:</strong> Flags <strong>{float(row_anom['anomaly_rate']):.1%}</strong> of incoming rows "
                f"({row_anom['anomaly_count']}/{row_anom['total_rows']}) vs {float(row_anom['train_baseline_anomaly_rate']):.1%} clean baseline "
                "because faulty rows look unusual together."
            )

    diag_rows = _build_diagnosis_rows(findings_dicts)
    st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)

    st.divider()
    render_section_title("Candidate Repair Evaluation (Isolated Copies)", "shield")
    st.caption(
        f"Using frozen repair policy `{policy.policy_version}` "
        f"(preferred missing: `{policy.preferred_missing_strategy}`, preferred spike: `{policy.preferred_spike_strategy}`)."
    )

    eval_btn_col, reset_btn_col = st.columns([2, 1])
    with eval_btn_col:
        eval_clicked = st.button("Evaluate Repair", type="primary", width="stretch")
    with reset_btn_col:
        if st.button("Clear & New Incident", width="stretch"):
            st.session_state["active_experiment"] = None
            st.session_state["confirm_reset_open"] = False
            _navigate_to("Incident Simulator")
            st.rerun()

    if eval_clicked:
        with st.spinner("Generating isolated candidate copies, checking domain constraints, and evaluating frozen model..."):
            t0 = time.perf_counter()
            candidates: list[RepairCandidateResult] = generate_and_check_repairs(
                exp["corrupted_X"],
                diag,
                art,
                policy=policy,
            )
            ev: EvaluationSummary = evaluate_experiment(
                artifact=art,
                clean_X=exp["clean_X"],
                corrupted_X=exp["corrupted_X"],
                diagnosis=diag,
                candidates=candidates,
                y_true=exp["y_true"],
                truth=exp["truth"],
                runtime_seconds=exp.get("diag_runtime_seconds", 0.0) + (time.perf_counter() - t0),
            )
            truth = exp["truth"]
            run_dataset_id = str(exp.get("dataset_id") or st.session_state.get("active_dataset_id") or "")
            record = build_run_record(
                dataset_hash=exp["dataset_hash"],
                model_hash=art.model_hash,
                model_version=art.model_version,
                evaluation_split=exp["evaluation_split"],
                seed=exp["seed"],
                incident_config={
                    "scenario": truth.scenario,
                    "target_feature": truth.target_feature,
                    "affected_columns": truth.affected_columns,
                    "severity_label": truth.severity_label,
                    "parameters": truth.parameters,
                    "description": truth.description,
                },
                diagnosis_dict=diag.to_dict(),
                policy_dict=policy.to_dict(),
                evaluation_dict=ev.to_dict(),
                user_id=_current_user_id(),
                dataset_id=run_dataset_id,
            )
            save_run(record, db_path=DB_PATH, reports_dir=REPORTS_DIR)
            visual_payload = _build_run_visual_artifacts_payload(
                art=art,
                exp=exp,
                ev=ev,
                candidates=candidates,
            )
            save_run_visual_artifacts(
                record["run_id"],
                visual_payload,
                user_id=_current_user_id(),
                dataset_id=run_dataset_id,
                db_path=DB_PATH,
            )
            if run_dataset_id:
                touch_uploaded_dataset(
                    run_dataset_id,
                    db_path=DB_PATH,
                    user_id=_current_user_id(),
                )
            exp["candidates"] = candidates
            exp["evaluation"] = ev
            exp["saved_record"] = record
            exp["is_saved"] = True
            _set_flash(f"Repair evaluation complete and persisted as run `{record['run_id']}`.")
            st.rerun()

    ev: EvaluationSummary | None = exp.get("evaluation")
    if ev is None:
        st.info("Click **Evaluate Repair** above to test constrained repair candidates against the frozen model and record results.")
        return

    _render_outcome_banner(ev.recommendation_outcome, ev.recommended_candidate_id)
    for note in ev.notes:
        st.warning(note)

    det_col = ev.detector_scores.get("column_level", {})
    rec_cand = next(
        (c for c in ev.candidate_evaluations if c["candidate_id"] == ev.recommended_candidate_id),
        None,
    )

    if ev.has_labels and ev.clean_metrics and ev.corrupted_metrics:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Clean MAE", f"{ev.clean_metrics['mae']:.2f}")
        m2.metric(
            "Corrupted MAE",
            f"{ev.corrupted_metrics['mae']:.2f}",
            delta=f"{ev.corrupted_metrics['mae'] - ev.clean_metrics['mae']:+.2f}",
            delta_color="inverse",
        )
        if rec_cand and rec_cand["metrics"].get("mae") is not None:
            m3.metric("Recommended MAE", f"{rec_cand['metrics']['mae']:.2f}")
            m4.metric("Recovery %", rec_cand["metrics"].get("recovery_display", "N/A"))
        else:
            m3.metric("Recommended MAE", "None")
            m4.metric("Recovery %", "N/A")
        m5.metric(
            "Detector P / R / FPR",
            f"{det_col.get('precision_display', 'N/A')} / {det_col.get('recall_display', 'N/A')}",
            f"FPR: {det_col.get('fpr_display', 'N/A')}",
        )

        if rec_cand and rec_cand["metrics"].get("recovery_pct") is not None:
            rec_pct_val = float(rec_cand["metrics"]["recovery_pct"])
            if rec_pct_val > 0:
                st.caption(f"Error Recovery Progress: **{rec_pct_val:.1f}%** of corruption penalty reversed")
                st.progress(min(max(rec_pct_val / 100.0, 0.0), 1.0))

        w_col, m_col = st.columns(2)
        with w_col:
            rep_mae_val = rec_cand["metrics"].get("mae") if rec_cand else None
            st.plotly_chart(
                plot_recovery_waterfall(
                    ev.clean_metrics["mae"],
                    ev.corrupted_metrics["mae"],
                    rep_mae_val,
                    ev.recommended_candidate_id or "None",
                    target_unit=schema.target_unit,
                    theme=theme,
                ),
                theme=None,
                width="stretch",
            )
            rep_seg = f" to <strong>{float(rep_mae_val):,.2f}</strong> after repair" if rep_mae_val is not None else ""
            render_chart_oneline(
                f"<strong>MAE Recovery Waterfall:</strong> Error shifted from <strong>{float(ev.clean_metrics['mae']):,.2f}</strong> "
                f"to <strong>{float(ev.corrupted_metrics['mae']):,.2f}</strong>{rep_seg} ({html.escape(schema.target_unit)}), "
                "showing fault impact vs fix gain."
            )
        with m_col:
            st.plotly_chart(
                plot_metric_comparison(ev.to_dict(), target_unit=schema.target_unit, theme=theme),
                theme=None,
                width="stretch",
            )
            best_c = ev.recommended_candidate_id or "Corrupted Batch"
            render_chart_oneline(
                f"<strong>Candidate MAE &amp; RMSE Graph:</strong> Best option is <code>{html.escape(str(best_c))}</code> "
                f"({html.escape(schema.target_unit)}), because lower MAE and RMSE bars mean safer accuracy."
            )

    target_feat = exp["truth"].target_feature or (
        diag.flagged_features[0] if diag.flagged_features else schema.eligible_simulation_features[0]
    )
    rep_series = None
    rep_preds = None
    rep_label = "Repaired"
    if exp.get("candidates") and ev.recommended_candidate_id:
        for c_obj in exp["candidates"]:
            if c_obj.candidate_id == ev.recommended_candidate_id and c_obj.repaired_X is not None:
                rep_series = c_obj.repaired_X[target_feat]
                rep_preds = predict_with_frozen_model(art, c_obj.repaired_X)
                rep_label = f"Repaired ({c_obj.candidate_id})"
                break

    clean_preds = predict_with_frozen_model(art, exp["clean_X"])
    corr_preds = predict_with_frozen_model(art, exp["corrupted_X"])

    d1_col, d2_col = st.columns(2)
    with d1_col:
        st.plotly_chart(
            plot_distribution_comparison(
                exp["clean_X"][target_feat],
                exp["corrupted_X"][target_feat],
                feature_name=target_feat,
                unit=str(schema.feature_specs.get(target_feat, {}).get("unit", "")),
                repaired_series=rep_series,
                repaired_label=rep_label,
                theme=theme,
            ),
            theme=None,
            width="stretch",
        )
        c_m = pd.to_numeric(exp["clean_X"][target_feat], errors="coerce").median()
        k_m = pd.to_numeric(exp["corrupted_X"][target_feat], errors="coerce").median()
        rep_part = f", restored {float(pd.to_numeric(rep_series, errors='coerce').median()):,.2f}" if rep_series is not None else ""
        render_chart_oneline(
            f"<strong>Distribution Graph (<code>{html.escape(target_feat)}</code>):</strong> Clean median {float(c_m):,.2f} vs "
            f"broken {float(k_m):,.2f}{rep_part}, showing how closely repair recovers normal scale."
        )
    with d2_col:
        st.plotly_chart(
            plot_prediction_shift_scatter(
                clean_preds,
                corr_preds,
                repaired_preds=rep_preds,
                repaired_label=rep_label,
                target_unit=schema.target_unit,
                theme=theme,
            ),
            theme=None,
            width="stretch",
        )
        drift_corr = float(np.mean(np.asarray(corr_preds, dtype=float) - np.asarray(clean_preds, dtype=float)))
        drift_rep = (
            f" -> <strong>{float(np.mean(np.asarray(rep_preds, dtype=float) - np.asarray(clean_preds, dtype=float))):+,.2f}</strong> after repair"
            if rep_preds is not None
            else ""
        )
        render_chart_oneline(
            f"<strong>Prediction Drift Graph:</strong> Mean shift from clean predictions was <strong>{drift_corr:+,.2f}</strong>{drift_rep} "
            f"{html.escape(schema.target_unit)}, because dots near the diagonal match clean predictions."
        )

    render_section_title("Candidate Comparison Table", "check")
    cand_rows = _build_candidate_rows(ev.candidate_evaluations)
    st.dataframe(pd.DataFrame(cand_rows), width="stretch", hide_index=True)

    if ev.detector_scores.get("truth_available"):
        with st.expander("Detector Scoring Details (Column & Auxiliary Row-Level)"):
            st.json(ev.detector_scores)

    record = exp.get("saved_record")
    if record is not None:
        render_section_title("Export Reproducible Report", "chart")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download JSON Report",
                data=export_report_json_bytes(record),
                file_name=f"{record['run_id']}.json",
                mime="application/json",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download CSV Summary",
                data=export_report_csv_bytes(record),
                file_name=f"{record['run_id']}.csv",
                mime="text/csv",
                width="stretch",
            )


def _page_experiment_history(theme: str) -> None:
    render_page_header(
        "Experiment History",
        "Local SQLite audit trail of ModelReplay simulations, diagnostics, repair validations, and downloadable reports.",
        "clock",
    )

    runs, err = list_runs(DB_PATH, limit=200, user_id=_current_user_id())
    if err:
        st.error(err)
        if st.button("Reset Corrupted Experiment Database", type="primary"):
            backup = reset_corrupted_db(DB_PATH)
            _set_flash(f"Reinitialized database cleanly (corrupted copy backed up to `{backup}`).")
            st.rerun()
        return

    if not runs:
        st.info("No experiments recorded yet. Run an incident and click **Evaluate Repair** to save your first report.")
        return

    rec_count = sum(1 for r in runs if r["summary"]["recommendation_outcome"] == "recommended_recovery")
    rev_rej_count = sum(
        1
        for r in runs
        if r["summary"]["recommendation_outcome"] in ("manual_review_required", "rejected_harmful_or_no_gain")
    )
    rec_pcts = [r["summary"]["recovery_pct"] for r in runs if r["summary"].get("recovery_pct") is not None]
    best_rec = f"{max(rec_pcts):.1f}%" if rec_pcts else "N/A"

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Saved Runs", f"{len(runs)}")
    s2.metric("Verified Recoveries", f"{rec_count}")
    s3.metric("Manual Review / Rejected", f"{rev_rej_count}")
    s4.metric("Best Recovery %", best_rec)

    scenarios = sorted({r["summary"]["scenario"] for r in runs})
    outcomes = sorted({r["summary"]["recommendation_outcome"] for r in runs})
    f1, f2 = st.columns(2)
    with f1:
        sel_scenarios = st.multiselect("Filter by Scenario", scenarios, default=scenarios)
    with f2:
        sel_outcomes = st.multiselect("Filter by Outcome", outcomes, default=outcomes)

    filtered = [
        r
        for r in runs
        if r["summary"]["scenario"] in sel_scenarios
        and r["summary"]["recommendation_outcome"] in sel_outcomes
    ]

    if not filtered:
        st.warning("No runs match the selected filters.")
        return

    st.plotly_chart(plot_history_trends(filtered, theme=theme), theme=None, width="stretch")
    n_lbl = sum(1 for r in filtered if r["summary"].get("clean_mae") is not None)
    render_chart_oneline(
        f"<strong>Experiment Trend Graph:</strong> Compares Clean, Corrupted, and Repaired MAE across <strong>{n_lbl}</strong> "
        "labelled runs, showing whether repairs consistently lower error."
    )
    st.dataframe(pd.DataFrame(_build_history_summary_rows(filtered)), width="stretch", hide_index=True)

    st.divider()
    render_section_title("Inspect Saved Run Report", "search")
    run_ids = [r["run_id"] for r in filtered]
    selected_id = st.selectbox("Select Run ID", run_ids)
    chosen = next(r for r in filtered if r["run_id"] == selected_id)

    render_saved_run_metrics(chosen)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Selected JSON Report",
            data=export_report_json_bytes(chosen),
            file_name=f"{chosen['run_id']}.json",
            mime="application/json",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Download Selected CSV Summary",
            data=export_report_csv_bytes(chosen),
            file_name=f"{chosen['run_id']}.csv",
            mime="text/csv",
            width="stretch",
        )

    with st.expander("Full Reproducible Run Payload (JSON)", expanded=False):
        st.json(chosen)


_OUTCOME_MESSAGES = {
    "recommended_recovery": ("Recommended Repair Verified", st.success),
    "no_repair_needed": ("Clean / Minor Drift — No Repair Needed", st.info),
    "manual_review_required": ("Manual Review Required — No Automatic Fix Recommended", st.warning),
    "rejected_harmful_or_no_gain": ("Repair Rejected — Did Not Safely Improve Model Error", st.error),
    "unlabelled_diagnostics_only": ("Unlabelled Batch — Diagnostics & Constraint Checks Only", st.info),
}


def _render_outcome_banner(outcome: str, recommended_candidate_id: str | None) -> None:
    msg, box_fn = _OUTCOME_MESSAGES.get(outcome, (outcome, st.info))
    box_fn(f"**Outcome:** {msg} · **Recommended Candidate:** `{recommended_candidate_id or 'None'}`")


def _build_diagnosis_rows(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in findings:
        train_med = f.get("train_median")
        inc_med = f.get("incoming_median")
        ks_stat = f.get("ks_statistic")
        ks_pval = f.get("ks_pvalue")
        rows.append(
            {
                "Feature": f["feature"],
                "Flagged": "YES" if f.get("is_flagged_error") else "No",
                "Cause": f.get("suspected_cause", "-"),
                "Severity": round(float(f.get("severity_score", 0.0)), 3),
                "Missing % (Train -> Inc)": f"{float(f.get('train_missing_rate', 0.0)):.1%} -> {float(f.get('incoming_missing_rate', 0.0)):.1%}",
                "Median (Train -> Inc)": (
                    f"{float(train_med):,.2f} -> {float(inc_med):,.2f}"
                    if (train_med is not None and inc_med is not None)
                    else "-"
                ),
                "KS Stat (p-val)": (
                    f"{float(ks_stat):.3f} ({float(ks_pval):.2e})" if (ks_stat is not None and ks_pval is not None) else "-"
                ),
                "Schema Viol %": f"{float(f.get('schema_violation_rate', 0.0)):.1%}",
                "Evidence": " | ".join(f.get("evidence", [])),
            }
        )
    return rows


def _build_candidate_rows(candidate_evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in candidate_evaluations:
        m = c.get("metrics", {})
        rows.append(
            {
                "Candidate ID": c["candidate_id"],
                "Status": c["status"],
                "Recommended": "YES" if c.get("recommended") else "No",
                "Constraints OK": "Pass" if c.get("constraints_passed") else "Fail",
                "Rows Modified": c.get("rows_modified"),
                "MAE": round(m["mae"], 2) if m.get("mae") is not None else None,
                "RMSE": round(m["rmse"], 2) if m.get("rmse") is not None else None,
                "R2": round(m["r2"], 4) if m.get("r2") is not None else None,
                "Recovery %": m.get("recovery_display", "N/A"),
                "Notes": " | ".join(c.get("constraint_notes", [])),
            }
        )
    return rows


def _build_history_summary_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in runs:
        s = r["summary"]
        rows.append(
            {
                "Run ID": r["run_id"],
                "Timestamp (UTC)": r["created_at"][:19].replace("T", " "),
                "Split": r["evaluation_split"],
                "Scenario": s["scenario"],
                "Feature": s["target_feature"] or "-",
                "Severity": s["severity_label"],
                "Seed": r["seed"],
                "Clean MAE": round(s["clean_mae"], 2) if s["clean_mae"] is not None else None,
                "Corrupted MAE": round(s["corrupted_mae"], 2) if s["corrupted_mae"] is not None else None,
                "Repaired MAE": round(s["repaired_mae"], 2) if s["repaired_mae"] is not None else None,
                "Recovery %": f"{s['recovery_pct']:.1f}%" if s["recovery_pct"] is not None else "N/A",
                "Outcome": s["recommendation_outcome"],
                "Runtime (s)": round(s["runtime_seconds"], 3),
            }
        )
    return rows


def _to_json_float_list(values: Any) -> list[float | None]:
    out: list[float | None] = []
    for v in values:
        try:
            fv = float(v)
            out.append(fv if np.isfinite(fv) else None)
        except (TypeError, ValueError):
            out.append(None)
    return out


def _build_run_visual_artifacts_payload(
    *,
    art: BaselineArtifact,
    exp: dict[str, Any],
    ev: EvaluationSummary,
    candidates: list[RepairCandidateResult],
) -> dict[str, Any]:
    """Extract compact, aligned plot arrays at save time so Dataset Details never needs to rerun experiments."""
    clean_X: pd.DataFrame = exp["clean_X"]
    corrupted_X: pd.DataFrame = exp["corrupted_X"]
    truth = exp["truth"]
    diag: DiagnosisReport = exp["diagnosis"]
    schema = art.schema

    p_feat = truth.target_feature or (
        diag.flagged_features[0]
        if diag.flagged_features
        else (schema.eligible_simulation_features[0] if schema.eligible_simulation_features else None)
    )
    feature_unit = str(schema.feature_specs.get(p_feat, {}).get("unit", "")) if p_feat else ""

    clean_preds = predict_with_frozen_model(art, clean_X)
    corr_preds = predict_with_frozen_model(art, corrupted_X)

    rep_preds: np.ndarray | None = None
    rep_series: pd.Series | None = None
    rep_label: str | None = None
    if ev.recommended_candidate_id:
        for c_obj in candidates:
            if c_obj.candidate_id == ev.recommended_candidate_id and c_obj.repaired_X is not None:
                rep_preds = predict_with_frozen_model(art, c_obj.repaired_X)
                if p_feat and p_feat in c_obj.repaired_X.columns:
                    rep_series = c_obj.repaired_X[p_feat]
                rep_label = f"Repaired ({c_obj.candidate_id})"
                break

    n_total = len(clean_X)
    max_pts = 2500
    if n_total > max_pts:
        sample_idx = np.linspace(0, n_total - 1, max_pts, dtype=int)
    else:
        sample_idx = np.arange(n_total, dtype=int)

    clean_feat_vals: list[float | None] = []
    corr_feat_vals: list[float | None] = []
    rep_feat_vals: list[float | None] | None = None
    if p_feat and p_feat in clean_X.columns and p_feat in corrupted_X.columns:
        c_num = pd.to_numeric(clean_X[p_feat], errors="coerce").to_numpy(dtype=float)[sample_idx]
        k_num = pd.to_numeric(corrupted_X[p_feat], errors="coerce").to_numpy(dtype=float)[sample_idx]
        clean_feat_vals = _to_json_float_list(c_num)
        corr_feat_vals = _to_json_float_list(k_num)
        if rep_series is not None:
            r_num = pd.to_numeric(rep_series, errors="coerce").to_numpy(dtype=float)[sample_idx]
            rep_feat_vals = _to_json_float_list(r_num)

    sample_mutated_rows: list[dict[str, Any]] = []
    if truth.affected_row_indices and p_feat and p_feat in clean_X.columns and p_feat in corrupted_X.columns:
        for r_idx in truth.affected_row_indices[:12]:
            c_raw = clean_X.iloc[r_idx][p_feat]
            k_raw = corrupted_X.iloc[r_idx][p_feat]
            c_val = float(c_raw) if pd.notna(c_raw) and np.isfinite(float(c_raw)) else None
            k_val = float(k_raw) if pd.notna(k_raw) and np.isfinite(float(k_raw)) else None
            sample_mutated_rows.append(
                {
                    "row_index": int(r_idx),
                    f"clean_{p_feat}": c_val,
                    f"corrupted_{p_feat}": k_val,
                    "clean_pred": round(float(clean_preds[r_idx]), 2),
                    "corrupted_pred": round(float(corr_preds[r_idx]), 2),
                }
            )

    return {
        "evaluation_batch_label": friendly_batch_label(
            exp.get("evaluation_split"),
            exp.get("evaluation_batch_label"),
        ),
        "n_total_rows": int(n_total),
        "n_mutated_rows": int(len(truth.affected_row_indices)),
        "target_feature": p_feat,
        "feature_unit": feature_unit,
        "target_unit": str(schema.target_unit or "units"),
        "clean_feature_values": clean_feat_vals,
        "corrupted_feature_values": corr_feat_vals,
        "repaired_feature_values": rep_feat_vals,
        "repaired_label": rep_label,
        "clean_predictions": _to_json_float_list(clean_preds[sample_idx]),
        "corrupted_predictions": _to_json_float_list(corr_preds[sample_idx]),
        "repaired_predictions": _to_json_float_list(rep_preds[sample_idx]) if rep_preds is not None else None,
        "sample_mutated_rows": sample_mutated_rows,
    }


def _replay_run_from_profile(ds_record: dict[str, Any], run_record: dict[str, Any]) -> None:
    """Restore a stored dataset and re-run a saved experiment setup into Diagnosis & Recovery."""
    has_baseline, _ = _activate_stored_dataset(ds_record)
    if not has_baseline:
        _set_flash(
            f"Loaded '{ds_record['file_name']}'. Train the baseline model first, then you can run this analysis."
        )
        _navigate_to("Dataset & Baseline")
        st.rerun()
        return

    art: BaselineArtifact = st.session_state["baseline_artifact"]
    splits: DatasetSplits = st.session_state["splits"]
    policy: RepairPolicy = st.session_state.get("repair_policy") or default_repair_policy()
    schema = art.schema

    eval_split = str(run_record.get("evaluation_split", "test"))
    if eval_split == "validation":
        clean_X = splits.X_val
        y_true: pd.Series | None = splits.y_val
    elif eval_split == "unlabelled_test_features":
        clean_X = splits.X_test.copy(deep=True)
        y_true = None
    else:
        clean_X = splits.X_test
        y_true = splits.y_test

    inc_cfg = run_record.get("incident_config", {})
    scenario = str(inc_cfg.get("scenario", "clean"))
    target_feature = inc_cfg.get("target_feature")
    params = inc_cfg.get("parameters", {})
    sim_seed = int(run_record.get("seed", 42))

    t0 = time.perf_counter()
    inc_res = simulate_incident(
        clean_X,
        schema,
        scenario=scenario,
        feature=None if scenario == "clean" else target_feature,
        seed=sim_seed,
        missing_rate=float(params.get("missing_rate", 0.25)),
        unit_factor=float(params.get("unit_factor", 0.01)),
        unit_affected_fraction=float(params.get("unit_affected_fraction", 1.0)),
        spike_rate=float(params.get("spike_rate", 0.15)),
        spike_multiplier=float(params.get("spike_multiplier", 10.0)),
        spike_direction=str(params.get("spike_direction", "high")),
    )
    diag = diagnose_batch(
        inc_res.corrupted_X,
        art,
        thresholds=policy.diagnosis_thresholds,
    )
    elapsed = time.perf_counter() - t0
    st.session_state["active_experiment"] = {
        "clean_X": clean_X.copy(deep=True),
        "y_true": y_true.copy(deep=True) if y_true is not None else None,
        "corrupted_X": inc_res.corrupted_X,
        "truth": inc_res.truth,
        "diagnosis": diag,
        "evaluation": None,
        "candidates": None,
        "saved_record": None,
        "is_saved": False,
        "evaluation_split": eval_split,
        "evaluation_batch_label": friendly_batch_label(eval_split),
        "dataset_id": ds_record["dataset_id"],
        "dataset_hash": ds_record["dataset_hash"],
        "seed": sim_seed,
        "diag_runtime_seconds": elapsed,
    }
    _set_flash(
        f"Replayed setup from saved run `{run_record['run_id']}` on '{ds_record['file_name']}'. "
        "Click **Evaluate Repair** to test fixes live."
    )
    _navigate_to("Diagnosis & Recovery")
    st.rerun()


def _render_dataset_detail_page(
    record: dict[str, Any],
    *,
    uid: str,
    theme: str,
    all_datasets: list[dict[str, Any]],
    all_runs: list[dict[str, Any]],
) -> None:
    """Dedicated Dataset Details page presenting the complete 6-step sequential workflow walkthrough without retraining."""
    if st.button("Back to Profile", key="back_to_profile_btn"):
        st.session_state["profile_detail_dataset_id"] = None
        st.session_state["profile_detail_run_id"] = None
        st.session_state["confirm_delete_profile_id"] = None
        st.rerun()

    render_page_header(
        f"Dataset Profile — {record['file_name']}",
        "Dataset Details · Complete dataset-specific workflow walkthrough (Steps 01–06 loaded from saved records without retraining).",
        "database",
    )

    try:
        stored_bytes = load_uploaded_dataset_bytes(record, uploads_dir=UPLOADS_DIR)
        raw_df = load_csv_source(stored_bytes)
        schema = DatasetSchema.from_dict(record["schema"])
        clean_df, val_info = validate_dataset(raw_df, schema, min_rows=60, require_target=True)
        splits = split_dataset(raw_df, schema, seed=int(record["seed"]))
    except (StorageError, DataValidationError, Exception) as exc:
        st.error(f"Could not inspect saved file '{record['file_name']}': {exc}")
        if st.button("Remove Unreadable Entry", key="remove_broken_ds_btn"):
            delete_uploaded_dataset(record["dataset_id"], db_path=DB_PATH, uploads_dir=UPLOADS_DIR, user_id=uid)
            st.session_state["profile_detail_dataset_id"] = None
            st.session_state["profile_detail_run_id"] = None
            st.rerun()
        return

    detail_art = _find_matching_baseline(
        record["dataset_id"],
        record["dataset_hash"],
        schema.target_column,
        user_id=uid,
        date_column=record.get("date_column"),
        seed=int(record["seed"]),
        strict_dataset_dir=True,
    )
    if detail_art is not None and str(record.get("baseline_model_hash") or "") != str(detail_art.model_hash):
        link_dataset_baseline(
            record["dataset_id"],
            model_hash=detail_art.model_hash,
            model_version=detail_art.model_version,
            created_at=detail_art.created_at,
            db_path=DB_PATH,
            user_id=uid,
        )

    ds_runs = filter_runs_for_dataset(
        record,
        all_runs,
        model_hash=detail_art.model_hash if detail_art is not None else None,
        all_user_datasets=all_datasets,
    )

    a1, a2, a3 = st.columns(3)
    with a1:
        if st.button("Load File & Restore Analysis", type="primary", width="stretch", key=f"detail_load_{record['dataset_id']}"):
            try:
                _, msg = _activate_stored_dataset(record)
                st.session_state["confirm_delete_profile_id"] = None
                _set_flash(msg)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not restore '{record['file_name']}': {exc}")
    with a2:
        st.download_button(
            "Download Stored CSV",
            data=stored_bytes,
            file_name=record["file_name"],
            mime="text/csv",
            width="stretch",
            key=f"detail_dl_{record['dataset_id']}",
        )
    with a3:
        if st.button("Remove File from Profile", width="stretch", key=f"detail_del_{record['dataset_id']}"):
            st.session_state["confirm_delete_profile_id"] = record["dataset_id"]

    if st.session_state.get("confirm_delete_profile_id") == record["dataset_id"]:
        st.warning(
            f"Remove **{record['file_name']}** from your stored Profile files? "
            "(Any past experiment reports remain safely in Experiment History.)"
        )
        dc1, dc2 = st.columns(2)
        with dc1:
            if st.button("Confirm Remove File", type="primary", width="stretch", key=f"detail_confirm_del_{record['dataset_id']}"):
                delete_uploaded_dataset(
                    record["dataset_id"],
                    db_path=DB_PATH,
                    uploads_dir=UPLOADS_DIR,
                    user_id=uid,
                )
                cache_dir = _dataset_baseline_dir(record["dataset_id"])
                if cache_dir.exists():
                    shutil.rmtree(cache_dir, ignore_errors=True)
                if st.session_state.get("active_dataset_id") == record["dataset_id"]:
                    st.session_state["active_dataset_id"] = None
                st.session_state["profile_detail_dataset_id"] = None
                st.session_state["profile_detail_run_id"] = None
                st.session_state["confirm_delete_profile_id"] = None
                _set_flash(f"Removed '{record['file_name']}' from your Profile.")
                st.rerun()
        with dc2:
            if st.button("Cancel Removal", width="stretch", key=f"detail_cancel_del_{record['dataset_id']}"):
                st.session_state["confirm_delete_profile_id"] = None
                st.rerun()

    if st.session_state.get("active_dataset_id") == record["dataset_id"]:
        q1, q2 = st.columns(2)
        with q1:
            st.button(
                "Open in Dataset & Baseline",
                width="stretch",
                key=f"detail_open_db_{record['dataset_id']}",
                on_click=_navigate_to,
                args=("Dataset & Baseline",),
            )
        with q2:
            if st.session_state.get("baseline_artifact") is not None:
                st.button(
                    "Open in Incident Simulator",
                    width="stretch",
                    key=f"detail_open_inc_{record['dataset_id']}",
                    on_click=_navigate_to,
                    args=("Incident Simulator",),
                )

    # Experiment selector (if saved experiments exist for this dataset)
    chosen_run: dict[str, Any] | None = None
    if ds_runs:
        run_map = {r["run_id"]: r for r in ds_runs}
        run_ids = list(run_map.keys())
        sel_key = f"detail_run_id_{record['dataset_id']}"
        if st.session_state.get(sel_key) not in run_map:
            restored_rid = st.session_state.get("profile_detail_run_id")
            st.session_state[sel_key] = restored_rid if restored_rid in run_map else run_ids[0]

        render_section_title(f"Saved Experiment Selector ({len(ds_runs)} Saved)", "clock")
        if len(ds_runs) > 1:
            st.caption(
                f"Multiple experiments exist for **{record['file_name']}**. Select an experiment below to review its complete Step 01–06 workflow separately."
            )
        chosen_run_id = st.selectbox(
            "Select Saved Experiment Workflow",
            run_ids,
            format_func=lambda rid: (
                f"{run_map[rid]['created_at'][:19].replace('T', ' ')} UTC · "
                f"{run_map[rid]['summary']['scenario']} "
                f"({run_map[rid]['summary']['target_feature'] or 'clean control'}) · "
                f"{run_map[rid]['summary']['recommendation_outcome']} [{rid}]"
            ),
            key=sel_key,
        )
        chosen_run = run_map[chosen_run_id]
        st.session_state["profile_detail_run_id"] = chosen_run_id

        if len(ds_runs) > 1:
            with st.expander(f"Compare All {len(ds_runs)} Saved Experiments for {record['file_name']}", expanded=False):
                st.plotly_chart(plot_history_trends(ds_runs, theme=theme), theme=None, width="stretch")
                n_ds_lbl = sum(1 for r in ds_runs if r["summary"].get("clean_mae") is not None)
                render_chart_oneline(
                    f"<strong>Dataset MAE History Graph:</strong> Compares Clean, Corrupted, and Repaired MAE across <strong>{n_ds_lbl}</strong> "
                    "labelled runs for this file."
                )
                st.dataframe(pd.DataFrame(_build_history_summary_rows(ds_runs)), width="stretch", hide_index=True)
    else:
        st.session_state["profile_detail_run_id"] = None

    # Compact stage readiness strip (Steps 01-06)
    diag_status = (chosen_run.get("diagnosis") or {}).get("overall_status") if chosen_run else None
    rec_outcome = (chosen_run.get("summary") or {}).get("recommendation_outcome") if chosen_run else None
    readiness_steps = [
        {"num": "01", "label": "Upload & Validation", "status": "Completed", "tone": "ok"},
        {
            "num": "02",
            "label": "Baseline & Freeze",
            "status": "Frozen" if detail_art is not None else "Pending",
            "tone": "ok" if detail_art is not None else "warn",
        },
        {
            "num": "03",
            "label": "Incident Simulation",
            "status": "Completed" if chosen_run is not None else "Pending",
            "tone": "ok" if chosen_run is not None else "warn",
        },
        {
            "num": "04",
            "label": "Diagnosis",
            "status": (
                "Manual Review"
                if diag_status == "manual_review_required"
                else ("Completed" if chosen_run is not None else "Pending")
            ),
            "tone": (
                "warn"
                if (chosen_run is None or diag_status == "manual_review_required")
                else "ok"
            ),
        },
        {
            "num": "05",
            "label": "Recovery & Evaluation",
            "status": (
                "Rejected / Review"
                if rec_outcome in ("manual_review_required", "rejected_harmful_or_no_gain")
                else ("Completed" if chosen_run is not None else "Pending")
            ),
            "tone": (
                "warn"
                if chosen_run is None
                else ("err" if rec_outcome == "rejected_harmful_or_no_gain" else ("warn" if rec_outcome == "manual_review_required" else "ok"))
            ),
        },
        {
            "num": "06",
            "label": "Final Report",
            "status": "Saved" if chosen_run is not None else "Pending",
            "tone": "ok" if chosen_run is not None else "warn",
        },
    ]
    render_workflow_readiness_strip(
        readiness_steps,
        active_run_id=chosen_run["run_id"] if chosen_run is not None else None,
    )

    unit_label = str((detail_art.schema.target_unit if detail_art else schema.target_unit) or "units")

    # =========================================================================
    # STEP 01 - Dataset Upload & Validation
    # =========================================================================
    val_status_txt = str((record.get("validation_summary") or {}).get("status") or "validated").title()
    render_workflow_step_header(
        "01",
        "Dataset Upload & Validation",
        f"Completed · {val_status_txt}",
        "ok",
        "database",
        "Original CSV file check, schema roles, data types, missing values, splitting, and profiling distributions.",
    )
    missing_cells = int(clean_df.isna().sum().sum())
    completeness = float(1.0 - clean_df.isna().mean().mean())
    n_warnings = len(val_info.get("warnings") or [])
    render_stage_narrative(
        user_did=(
            f"Uploaded <code>{html.escape(str(record['file_name']))}</code> and selected target "
            f"<code>{html.escape(str(schema.target_column))}</code>, date column "
            f"<code>{html.escape(str(schema.date_column or 'None'))}</code>, and random seed <strong>{int(record['seed'])}</strong>."
        ),
        system_processed=(
            "Verified CSV encoding, header uniqueness, minimum row threshold, numeric/categorical types, finite target values, "
            "and leakage-column exclusions without altering the original file."
        ),
        actual_result=(
            f"<strong>{int(clean_df.shape[0]):,}</strong> rows × <strong>{int(clean_df.shape[1])}</strong> columns validated "
            f"(completeness <strong>{completeness:.1%}</strong>, <strong>{missing_cells:,}</strong> missing cells, "
            f"<strong>{n_warnings}</strong> warning{'s' if n_warnings != 1 else ''}; SHA-256 <code>{html.escape(str(record['dataset_hash']))}</code>)."
        ),
        significance=(
            "Establishes an immutable dataset profile and isolated train/validation/test boundaries so downstream training and tests stay reproducible."
        ),
    )
    render_dataset_detail_summary(
        record,
        clean_df,
        schema,
        val_info,
        splits.split_metadata,
        has_baseline=(detail_art is not None),
    )
    render_dataset_types_summary(clean_df, schema)
    _render_dataset_profiling_panel(
        clean_df=clean_df,
        schema=schema,
        splits=splits,
        info=val_info,
        source_label=record["file_name"],
        theme=theme,
        explorer_key=f"detail_explorer_feature_{record['dataset_id']}",
        show_header=False,
    )

    st.divider()

    # =========================================================================
    # STEP 02 - Baseline Training & Freeze
    # =========================================================================
    if detail_art is not None:
        render_workflow_step_header(
            "02",
            "Baseline Training & Freeze",
            "Completed · Frozen",
            "ok",
            "cpu",
            "Model parameters, split row counts, clean error metrics, generalization check, and diagnostic graphs.",
        )
        tr_rows = int(detail_art.baseline_metrics["train"]["n_rows"])
        va_rows = int(detail_art.baseline_metrics["validation"]["n_rows"])
        te_rows = int(detail_art.baseline_metrics["test"]["n_rows"])
        te_mae = float(detail_art.baseline_metrics["test"]["mae"])
        te_rmse = float(detail_art.baseline_metrics["test"]["rmse"])
        te_r2 = float(detail_art.baseline_metrics["test"]["r2"])
        render_stage_narrative(
            user_did=(
                f"Trained and froze the baseline regression pipeline on <code>{html.escape(str(record['file_name']))}</code> "
                f"using seed <strong>{int(detail_art.seed)}</strong>."
            ),
            system_processed=(
                f"Fitted <code>RandomForestRegressor</code> and auxiliary <code>IsolationForest</code> strictly on the "
                f"<strong>{tr_rows:,}</strong> training rows, tuned policy thresholds on <strong>{va_rows:,}</strong> validation rows, "
                f"and scored clean performance on <strong>{te_rows:,}</strong> untouched held-out test rows."
            ),
            actual_result=(
                f"Frozen model <code>{html.escape(str(detail_art.model_hash))}</code> (<code>{html.escape(str(detail_art.model_version))}</code>) achieved "
                f"Held-Out Test MAE <strong>{te_mae:,.2f} {html.escape(unit_label)}</strong>, "
                f"RMSE <strong>{te_rmse:,.2f} {html.escape(unit_label)}</strong>, and R² <strong>{te_r2:.3f}</strong>."
            ),
            significance=(
                "Locking this model prevents retraining or data leakage when simulating faults and evaluating candidate fixes later."
            ),
        )
        render_model_details_cards(detail_art)
        _render_baseline_results_panel(art=detail_art, splits=splits, schema=schema, theme=theme)
    else:
        render_workflow_step_header(
            "02",
            "Baseline Training & Freeze",
            "Pending",
            "pending",
            "cpu",
            "Train and freeze a baseline model on this dataset's training split to unlock simulation and diagnosis.",
        )
        rc = splits.split_metadata["row_counts"]
        render_stage_narrative(
            user_did="Validated and saved this dataset profile, but have not trained its baseline model yet.",
            system_processed=(
                f"Prepared clean disjoint splits (<strong>{rc['train']:,}</strong> train / <strong>{rc['validation']:,}</strong> validation / "
                f"<strong>{rc['test']:,}</strong> test) ready for fitting without modifying original data."
            ),
            actual_result="Pending — no frozen baseline artifact exists for this dataset configuration.",
            significance="A frozen baseline model is required before incidents can be simulated or repairs verified.",
        )
        st.info("Baseline not trained yet.")
        render_dataset_split_summary(splits.split_metadata)
        if st.button("Open in Dataset & Baseline to Train", key=f"detail_go_train_{record['dataset_id']}"):
            _activate_stored_dataset(record)
            _navigate_to("Dataset & Baseline")
            st.rerun()

    st.divider()

    # =========================================================================
    # STEP 03 - Incident Simulation
    # =========================================================================
    visual_art: dict[str, Any] | None = (
        get_run_visual_artifacts(chosen_run["run_id"], db_path=DB_PATH, user_id=uid)
        if chosen_run is not None
        else None
    )
    if chosen_run is None:
        render_workflow_step_header(
            "03",
            "Incident Simulation",
            "Pending",
            "pending",
            "zap",
            "No saved incident simulation exists for this dataset yet.",
        )
        render_stage_narrative(
            user_did="No incident scenario has been simulated and saved for this dataset yet.",
            system_processed="Waiting for an evaluation batch, failure scenario, target feature, and incident seed.",
            actual_result="Pending — run an experiment in Incident Simulator and evaluate repairs to record this stage.",
            significance="Creates a reproducible, isolated corrupted copy to test model sensitivity without altering original splits.",
        )
        st.info(
            "Stage 03 is pending. Load this dataset (with a frozen baseline), run a scenario on **Incident Simulator**, "
            "and click **Evaluate Repair** on **Diagnosis & Recovery** to persist a complete workflow."
        )
    else:
        inc_cfg = chosen_run.get("incident_config") or {}
        eval_dict = chosen_run.get("evaluation") or {}
        cs = chosen_run.get("summary") or {}
        scen_raw = str(cs.get("scenario") or inc_cfg.get("scenario") or "unknown")
        t_feat = cs.get("target_feature") or inc_cfg.get("target_feature")
        sev_lbl = str(cs.get("severity_label") or inc_cfg.get("severity_label") or "none")
        batch_lbl = friendly_batch_label(
            chosen_run.get("evaluation_split"),
            visual_art.get("evaluation_batch_label") if visual_art else None,
        )
        n_total = int(visual_art["n_total_rows"]) if visual_art and visual_art.get("n_total_rows") is not None else int(eval_dict.get("n_rows") or 0)
        n_mutated = (
            int(visual_art["n_mutated_rows"])
            if visual_art and visual_art.get("n_mutated_rows") is not None
            else (0 if scen_raw == "clean" else int((inc_cfg.get("parameters") or {}).get("n_affected", 0) or 0))
        )

        render_workflow_step_header(
            "03",
            "Incident Simulation",
            f"Completed · {chosen_run['run_id']}",
            "ok",
            "zap",
            "Controlled corruption injected into an isolated evaluation copy while preserving clean splits and the frozen model.",
        )
        clean_m = eval_dict.get("clean_metrics") or {}
        corr_m = eval_dict.get("corrupted_metrics") or {}
        if cs.get("has_labels") and clean_m.get("mae") is not None and corr_m.get("mae") is not None:
            step3_result = (
                f"Mutated <strong>{n_mutated:,} / {n_total:,}</strong> rows. Clean MAE moved from "
                f"<strong>{float(clean_m['mae']):,.2f}</strong> to Corrupted MAE "
                f"<strong>{float(corr_m['mae']):,.2f} {html.escape(unit_label)}</strong>."
            )
        else:
            step3_result = f"Mutated <strong>{n_mutated:,} / {n_total:,}</strong> rows on an unlabelled evaluation batch."

        render_stage_narrative(
            user_did=(
                f"Selected <strong>{html.escape(batch_lbl)}</strong>, scenario <code>{html.escape(scen_raw)}</code>, "
                f"feature <code>{html.escape(str(t_feat or 'None'))}</code>, severity <strong>{html.escape(sev_lbl)}</strong>, "
                f"and incident seed <strong>{int(chosen_run.get('seed', 42))}</strong>."
            ),
            system_processed=(
                "Cloned the selected evaluation batch into an isolated deep copy and applied deterministic mutations "
                "without changing the stored CSV or frozen baseline."
            ),
            actual_result=step3_result,
            significance="Measures how strongly this specific data fault shifts frozen-model inputs and predictions.",
        )

        st.markdown(
            build_incident_details_cards_html(
                chosen_run,
                target_unit=unit_label,
                batch_label=batch_lbl,
                n_mutated=n_mutated,
                n_total=n_total,
            ),
            unsafe_allow_html=True,
        )

        mean_pred_drift: float | None = None
        if visual_art and visual_art.get("clean_predictions") and visual_art.get("corrupted_predictions"):
            c_arr = np.asarray(visual_art["clean_predictions"], dtype=float)
            k_arr = np.asarray(visual_art["corrupted_predictions"], dtype=float)
            if len(c_arr) > 0 and len(c_arr) == len(k_arr):
                mean_pred_drift = float(np.mean(k_arr - c_arr))

        st.markdown(
            build_incident_impact_html(
                chosen_run,
                target_unit=unit_label,
                mean_pred_drift=mean_pred_drift,
            ),
            unsafe_allow_html=True,
        )

        if (
            visual_art
            and visual_art.get("clean_feature_values")
            and visual_art.get("corrupted_feature_values")
            and visual_art.get("clean_predictions")
            and visual_art.get("corrupted_predictions")
        ):
            fallback_feat = schema.eligible_simulation_features[0] if schema.eligible_simulation_features else "feature"
            p_feat = str(visual_art.get("target_feature") or t_feat or fallback_feat)
            f_unit = str(visual_art.get("feature_unit") or "")
            c_ser = pd.Series(visual_art["clean_feature_values"], dtype=float)
            k_ser = pd.Series(visual_art["corrupted_feature_values"], dtype=float)
            c_preds = np.asarray(visual_art["clean_predictions"], dtype=float)
            k_preds = np.asarray(visual_art["corrupted_predictions"], dtype=float)

            v1, v2 = st.columns(2)
            with v1:
                st.plotly_chart(
                    plot_distribution_comparison(
                        c_ser,
                        k_ser,
                        feature_name=p_feat,
                        unit=f_unit,
                        theme=theme,
                    ),
                    theme=None,
                    width="stretch",
                )
                c_vals = c_ser.dropna()
                k_vals = k_ser.dropna()
                c_med_txt = f"{float(c_vals.median()):,.2f}" if len(c_vals) > 0 else "N/A"
                k_med_txt = f"{float(k_vals.median()):,.2f}" if len(k_vals) > 0 else "N/A"
                render_chart_oneline(
                    f"<strong>Distribution Shift Graph (<code>{html.escape(p_feat)}</code>):</strong> Corrupted median is "
                    f"<strong>{k_med_txt}</strong> vs clean <strong>{c_med_txt}</strong>, showing how the fault altered feature values."
                )
            with v2:
                st.plotly_chart(
                    plot_prediction_shift_scatter(
                        c_preds,
                        k_preds,
                        target_unit=unit_label,
                        theme=theme,
                    ),
                    theme=None,
                    width="stretch",
                )
                drift_txt = f"{mean_pred_drift:+,.2f}" if mean_pred_drift is not None else "0.00"
                render_chart_oneline(
                    f"<strong>Prediction Drift Graph:</strong> Average prediction shifted by <strong>{drift_txt} "
                    f"{html.escape(unit_label)}</strong> relative to the clean reference line."
                )

            sample_muts = visual_art.get("sample_mutated_rows") or []
            if sample_muts:
                with st.expander("Sample Mutated Rows (Clean vs Corrupted Comparison)"):
                    st.dataframe(pd.DataFrame(sample_muts), width="stretch", hide_index=True)
        else:
            findings_list = (chosen_run.get("diagnosis") or {}).get("feature_findings") or []
            v1, v2 = st.columns(2)
            with v1:
                st.plotly_chart(
                    plot_saved_feature_shift_summary(findings_list, target_feature=t_feat, theme=theme),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Saved Distribution Shift Summary (<code>{html.escape(str(t_feat or 'top feature'))}</code>):</strong> "
                    "Compares clean training reference rates against the saved simulated batch."
                )
            with v2:
                st.plotly_chart(
                    plot_saved_error_impact(eval_dict, target_unit=unit_label, theme=theme),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Saved Prediction Impact Graph ({html.escape(unit_label)}):</strong> "
                    "Compares clean reference MAE/RMSE against corrupted batch error from the saved run."
                )
            st.caption(
                "Note: Row-level scatter & histogram samples were not stored for this earlier saved run; "
                "newly evaluated runs automatically save full distribution-shift and prediction-drift arrays without rerunning."
            )

    st.divider()

    # =========================================================================
    # STEP 04 - Diagnosis
    # =========================================================================
    if chosen_run is None:
        render_workflow_step_header(
            "04",
            "Diagnosis",
            "Pending",
            "pending",
            "search",
            "Truth-blind statistical and anomaly diagnosis runs automatically once an incident batch is simulated.",
        )
        render_stage_narrative(
            user_did="Waiting for an incident simulation run.",
            system_processed="Will inspect every column against the clean training profile without reading simulator ground truth.",
            actual_result="Pending.",
            significance="Identifies the broken feature(s), probable cause, severity score, and whether manual human review is required.",
        )
        st.info("Stage 04 is pending until an experiment is run for this dataset.")
    else:
        diag_dict = chosen_run.get("diagnosis") or {}
        eval_dict = chosen_run.get("evaluation") or {}
        findings = list(diag_dict.get("feature_findings") or [])
        flagged_list = list(diag_dict.get("flagged_features") or [])
        overall_diag = str(diag_dict.get("overall_status") or "unknown")
        diag_tone = "warn" if overall_diag in ("manual_review_required", "incident_detected") else ("err" if overall_diag == "schema_invalid" else "ok")
        diag_badge = overall_diag.replace("_", " ").title()

        render_workflow_step_header(
            "04",
            "Diagnosis",
            diag_badge,
            diag_tone,
            "search",
            "Truth-blind column statistics, KS/Wasserstein drift checks, schema checks, and Isolation Forest anomaly scoring.",
        )
        row_anom = diag_dict.get("row_anomaly_summary") or {}
        anom_pct_txt = f"{float(row_anom['anomaly_rate']):.1%}" if row_anom.get("anomaly_rate") is not None else "N/A"
        render_stage_narrative(
            user_did="Submitted the simulated batch to ModelReplay's truth-blind diagnostic inspector.",
            system_processed=(
                "Evaluated missingness shifts, median scale ratios, two-sample KS tests, schema bounds, extreme outliers, "
                "unseen categories, and multivariate Isolation Forest row anomalies against the frozen training reference."
            ),
            actual_result=(
                f"Status <code>{html.escape(overall_diag)}</code>: flagged <strong>{len(flagged_list)}</strong> feature(s) "
                f"({html.escape(', '.join(flagged_list) or 'None')}); Isolation Forest flagged <strong>{anom_pct_txt}</strong> of rows."
            ),
            significance="Isolates probable root causes objectively and surfaces manual-review warnings before any repair is attempted.",
        )

        status_map = {
            "clean": ("Clean Batch", "mr-pill-ok"),
            "benign_drift": ("Benign Drift (No Error Flagged)", "mr-pill-info"),
            "incident_detected": ("Incident Detected", "mr-pill-warn"),
            "manual_review_required": ("Manual Review Required", "mr-pill-err"),
            "schema_invalid": ("Schema Invalid", "mr-pill-err"),
        }
        s_label, s_cls = status_map.get(overall_diag, (diag_badge, "mr-pill-info"))
        st.markdown(
            f'<span class="mr-status-pill {s_cls}">{html.escape(s_label)}</span> &nbsp; {html.escape(str(diag_dict.get("summary_message") or ""))}',
            unsafe_allow_html=True,
        )

        warnings_html = build_manual_review_warnings_html(diag_dict)
        if warnings_html:
            st.markdown(warnings_html, unsafe_allow_html=True)

        st.markdown(build_diagnosis_highlights_html(diag_dict, eval_dict), unsafe_allow_html=True)

        d_left, d_right = st.columns([2, 1])
        with d_left:
            st.plotly_chart(plot_diagnosis_severity(findings, theme=theme), theme=None, width="stretch")
            if findings:
                top_f = max(findings, key=lambda r: float(r.get("severity_score", 0.0)))
                render_chart_oneline(
                    f"<strong>Column Severity Graph:</strong> Highest score is <code>{html.escape(str(top_f['feature']))}</code> "
                    f"(<strong>{float(top_f['severity_score']):.2f}</strong>, {html.escape(str(top_f['suspected_cause']))}), "
                    "detected against clean training bounds."
                )
        with d_right:
            if row_anom.get("anomaly_rate") is not None:
                st.plotly_chart(
                    plot_anomaly_gauge(
                        float(row_anom["anomaly_rate"]),
                        float(row_anom.get("train_baseline_anomaly_rate", 0.03)),
                        theme=theme,
                    ),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Row Anomaly Chart:</strong> Flags <strong>{float(row_anom['anomaly_rate']):.1%}</strong> of rows "
                    f"({row_anom.get('anomaly_count', 0)}/{row_anom.get('total_rows', 0)}) vs "
                    f"{float(row_anom.get('train_baseline_anomaly_rate', 0.03)):.1%} clean baseline."
                )

        if findings:
            st.dataframe(pd.DataFrame(_build_diagnosis_rows(findings)), width="stretch", hide_index=True)

    st.divider()

    # =========================================================================
    # STEP 05 - Recovery & Evaluation
    # =========================================================================
    if chosen_run is None:
        render_workflow_step_header(
            "05",
            "Recovery & Evaluation",
            "Pending",
            "pending",
            "shield",
            "Isolated candidate repair evaluation and MAE/RMSE/R² recovery verification.",
        )
        render_stage_narrative(
            user_did="Waiting for an evaluated experiment run.",
            system_processed="Will test constrained repair candidates on separate batch copies using the frozen baseline model.",
            actual_result="Pending.",
            significance="Proves whether a proposed fix reverses corruption error without harming model performance.",
        )
        st.info("Stage 05 is pending until repairs are evaluated on Diagnosis & Recovery.")
    else:
        ev_dict = chosen_run.get("evaluation") or {}
        cs = chosen_run.get("summary") or {}
        policy_dict = chosen_run.get("repair_policy") or {}
        outcome = str(cs.get("recommendation_outcome") or ev_dict.get("recommendation_outcome") or "unknown")
        rec_id = ev_dict.get("recommended_candidate_id") or cs.get("recommended_candidate_id")
        cand_evals = list(ev_dict.get("candidate_evaluations") or [])
        outcome_tone = (
            "ok"
            if outcome in ("recommended_recovery", "no_repair_needed")
            else ("err" if outcome == "rejected_harmful_or_no_gain" else ("info" if outcome == "unlabelled_diagnostics_only" else "warn"))
        )

        render_workflow_step_header(
            "05",
            "Recovery & Evaluation",
            outcome.replace("_", " ").title(),
            outcome_tone,
            "shield",
            "Isolated repair candidates, safety constraint checks, Clean/Corrupted/Repaired MAE, RMSE, R², and error recovery %.",
        )

        rec_pct_val = cs.get("recovery_pct")
        rec_pct_seg = f" ({float(rec_pct_val):.1f}% of incident MAE penalty reversed)" if rec_pct_val is not None else ""
        render_stage_narrative(
            user_did="Triggered isolated candidate repair evaluation against the frozen baseline model.",
            system_processed=(
                f"Generated <strong>{len(cand_evals)}</strong> candidate copy/copies under policy "
                f"<code>{html.escape(str(policy_dict.get('policy_version') or 'frozen'))}</code>, checked schema &amp; diversity rules, "
                "and verified frozen-model error before recommending any candidate."
            ),
            actual_result=(
                f"Outcome <code>{html.escape(outcome)}</code> · Recommended repair: "
                f"<code>{html.escape(str(rec_id or 'None'))}</code>{rec_pct_seg}."
            ),
            significance="Measures how much corruption penalty was recovered while blocking fixes that fail constraints or increase error.",
        )

        _render_outcome_banner(outcome, rec_id)
        for note in ev_dict.get("notes", []):
            st.warning(note)

        st.markdown(build_recovery_comparison_html(ev_dict, target_unit=unit_label), unsafe_allow_html=True)

        if rec_pct_val is not None and float(rec_pct_val) > 0:
            st.caption(
                f"Error Recovery Progress: **{float(rec_pct_val):.1f}%** of incident MAE penalty reversed (measures error restoration, not model accuracy)"
            )
            st.progress(min(max(float(rec_pct_val) / 100.0, 0.0), 1.0))

        clean_m = ev_dict.get("clean_metrics") or {}
        corr_m = ev_dict.get("corrupted_metrics") or {}
        if cs.get("has_labels") and clean_m and corr_m:
            w_col, m_col = st.columns(2)
            with w_col:
                st.plotly_chart(
                    plot_recovery_waterfall(
                        float(clean_m["mae"]),
                        float(corr_m["mae"]),
                        float(cs["repaired_mae"]) if cs.get("repaired_mae") is not None else None,
                        str(rec_id or "None"),
                        target_unit=unit_label,
                        theme=theme,
                    ),
                    theme=None,
                    width="stretch",
                )
                rep_s = f" to <strong>{float(cs['repaired_mae']):,.2f}</strong> after repair" if cs.get("repaired_mae") is not None else ""
                render_chart_oneline(
                    f"<strong>MAE Recovery Waterfall:</strong> MAE moved from <strong>{float(clean_m['mae']):,.2f}</strong> to "
                    f"<strong>{float(corr_m['mae']):,.2f}</strong>{rep_s} ({html.escape(unit_label)}), showing error added vs recovered."
                )
            with m_col:
                st.plotly_chart(
                    plot_metric_comparison(ev_dict, target_unit=unit_label, theme=theme),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Candidate MAE &amp; RMSE Graph:</strong> Compares Clean, Corrupted, and candidate fixes "
                    f"(recommended: <code>{html.escape(str(rec_id or 'None'))}</code>) in {html.escape(unit_label)}."
                )

        if (
            visual_art
            and visual_art.get("repaired_feature_values")
            and visual_art.get("repaired_predictions")
            and visual_art.get("clean_feature_values")
            and visual_art.get("corrupted_feature_values")
            and visual_art.get("clean_predictions")
            and visual_art.get("corrupted_predictions")
        ):
            fallback_feat = schema.eligible_simulation_features[0] if schema.eligible_simulation_features else "feature"
            p_feat = str(visual_art.get("target_feature") or fallback_feat)
            f_unit = str(visual_art.get("feature_unit") or "")
            rep_lbl = str(visual_art.get("repaired_label") or "Repaired")
            c_ser = pd.Series(visual_art["clean_feature_values"], dtype=float)
            k_ser = pd.Series(visual_art["corrupted_feature_values"], dtype=float)
            r_ser = pd.Series(visual_art["repaired_feature_values"], dtype=float)
            c_preds = np.asarray(visual_art["clean_predictions"], dtype=float)
            k_preds = np.asarray(visual_art["corrupted_predictions"], dtype=float)
            r_preds = np.asarray(visual_art["repaired_predictions"], dtype=float)

            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.plotly_chart(
                    plot_distribution_comparison(
                        c_ser,
                        k_ser,
                        feature_name=p_feat,
                        unit=f_unit,
                        repaired_series=r_ser,
                        repaired_label=rep_lbl,
                        theme=theme,
                    ),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Repaired Distribution Graph (<code>{html.escape(p_feat)}</code>):</strong> Compares Clean, Corrupted, and "
                    f"<code>{html.escape(rep_lbl)}</code> feature distributions."
                )
            with r_col2:
                st.plotly_chart(
                    plot_prediction_shift_scatter(
                        c_preds,
                        k_preds,
                        repaired_preds=r_preds,
                        repaired_label=rep_lbl,
                        target_unit=unit_label,
                        theme=theme,
                    ),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Repaired Prediction Alignment Graph:</strong> Shows how <code>{html.escape(rep_lbl)}</code> shifts predictions back toward the clean reference diagonal."
                )

        if cand_evals:
            render_section_title("Candidate Repairs Comparison Table", "check")
            st.dataframe(pd.DataFrame(_build_candidate_rows(cand_evals)), width="stretch", hide_index=True)

        st.markdown(build_recovery_explanation_html(chosen_run, target_unit=unit_label), unsafe_allow_html=True)

    st.divider()

    # =========================================================================
    # STEP 06 - Final Experiment Report
    # =========================================================================
    if chosen_run is None:
        render_workflow_step_header(
            "06",
            "Final Experiment Report",
            "Pending",
            "pending",
            "chart",
            "Reproducible report summary, remaining warnings, and JSON/CSV download options.",
        )
        render_stage_narrative(
            user_did="No saved experiment report exists for this dataset yet.",
            system_processed="Will archive the complete reproducible audit record in SQLite and JSON/CSV export formats once evaluated.",
            actual_result="Pending.",
            significance="Allows full workflow inspection, auditing, and export across sessions without recomputing results.",
        )
        st.info("Stage 06 is pending until an experiment is evaluated and saved.")
    else:
        render_workflow_step_header(
            "06",
            "Final Experiment Report",
            f"Saved · {chosen_run['run_id']}",
            "ok",
            "chart",
            "Persisted audit record, remaining warnings, concise overall summary, and reproducible JSON/CSV exports.",
        )
        render_stage_narrative(
            user_did=f"Saved and opened report <code>{html.escape(str(chosen_run['run_id']))}</code> for <code>{html.escape(str(record['file_name']))}</code>.",
            system_processed="Persisted full experiment metadata, diagnosis findings, policy snapshot, and candidate metrics in SQLite and JSON.",
            actual_result=f"Report <code>{html.escape(str(chosen_run['run_id']))}</code> restored cleanly without retraining or rerunning.",
            significance="Completes the traceable end-to-end audit trail for this dataset and scenario.",
        )
        st.markdown(
            build_final_report_summary_html(record, detail_art, chosen_run, target_unit=unit_label),
            unsafe_allow_html=True,
        )

        b1, b2, b3 = st.columns(3)
        with b1:
            st.download_button(
                "Download JSON Report",
                data=export_report_json_bytes(chosen_run),
                file_name=f"{chosen_run['run_id']}.json",
                mime="application/json",
                key=f"detail_{record['dataset_id']}_dl_json_{chosen_run['run_id']}",
                width="stretch",
            )
        with b2:
            st.download_button(
                "Download CSV Summary",
                data=export_report_csv_bytes(chosen_run),
                file_name=f"{chosen_run['run_id']}.csv",
                mime="text/csv",
                key=f"detail_{record['dataset_id']}_dl_csv_{chosen_run['run_id']}",
                width="stretch",
            )
        with b3:
            if st.button(
                "Replay This Analysis Live",
                type="primary",
                key=f"detail_{record['dataset_id']}_replay_{chosen_run['run_id']}",
                width="stretch",
            ):
                try:
                    _replay_run_from_profile(record, chosen_run)
                except Exception as exc:
                    st.error(f"Could not replay analysis: {exc}")

        with st.expander("Full Reproducible Experiment Payload (JSON)", expanded=False):
            st.json(chosen_run)


def _page_profile(theme: str) -> None:
    user = _current_user()
    if user is None:
        _page_home()
        return
    uid = str(user["user_id"])

    reconcile_dataset_associations(
        db_path=DB_PATH,
        baselines_dir=BASELINES_CACHE_DIR,
        user_id=uid,
    )
    datasets, ds_err = list_uploaded_datasets(DB_PATH, limit=200, user_id=uid)
    runs, runs_err = list_runs(DB_PATH, limit=500, user_id=uid)
    if ds_err or runs_err:
        render_page_header(
            "Profile — Saved Datasets & Account",
            "Every CSV file you validate is saved privately under your login.",
            "folder",
        )
        st.error(ds_err or runs_err)
        if st.button("Reset Corrupted Profile Database", type="primary"):
            backup = reset_corrupted_db(DB_PATH)
            _set_flash(f"Reinitialized database cleanly (corrupted copy backed up to `{backup}`).")
            st.rerun()
        return

    detail_id = st.session_state.get("profile_detail_dataset_id")
    if detail_id:
        selected_record = get_uploaded_dataset(str(detail_id), db_path=DB_PATH, user_id=uid)
        if selected_record is not None:
            _render_dataset_detail_page(
                selected_record,
                uid=uid,
                theme=theme,
                all_datasets=datasets,
                all_runs=runs,
            )
            return
        st.session_state["profile_detail_dataset_id"] = None
        st.session_state["profile_detail_run_id"] = None

    render_page_header(
        "Profile — Saved Uploaded Datasets",
        "Click any validated CSV filename to open its dedicated Dataset Details page.",
        "folder",
    )

    safe_name = html.escape(str(user["display_name"]))
    safe_handle = html.escape(str(user["username"]))
    safe_email = html.escape(str(user.get("email") or "Not provided"))
    joined = str(user.get("created_at", ""))[:10]
    acc_left, acc_right = st.columns([3, 1])
    with acc_left:
        st.markdown(
            f"""
<div class="mr-auth-banner" style="margin-bottom:0.75rem;">
<strong>{safe_name}</strong> (<code>@{safe_handle}</code>) · Email: {safe_email} · Member since: {joined}
</div>
            """,
            unsafe_allow_html=True,
        )
    with acc_right:
        if st.button("Log Out", width="stretch", key="profile_logout_btn"):
            _logout_user()

    if not datasets:
        st.info(
            "Your Profile is empty right now. Validate and update a CSV file on **Dataset & Baseline** and it will appear here."
        )
        st.button("Go to Dataset & Baseline", type="primary", on_click=_navigate_to, args=("Dataset & Baseline",))
        return

    render_section_title("Uploaded & Validated Datasets", "database")
    st.caption("Select a CSV filename to open its dedicated Dataset Details page and review the complete workflow walkthrough.")

    for ds in datasets:
        matching_art = _find_matching_baseline(
            ds["dataset_id"],
            ds["dataset_hash"],
            ds["target_column"],
            user_id=uid,
            date_column=ds.get("date_column"),
            seed=int(ds["seed"]),
            strict_dataset_dir=True,
        )
        has_baseline = matching_art is not None
        val_status = str((ds.get("validation_summary") or {}).get("status") or "Validated")
        ds_runs = filter_runs_for_dataset(
            ds,
            runs,
            model_hash=matching_art.model_hash if matching_art is not None else None,
            all_user_datasets=datasets,
        )

        col_name, col_meta = st.columns([2.1, 3.9])
        with col_name:
            if st.button(ds["file_name"], key=f"profile_open_{ds['dataset_id']}", width="stretch"):
                st.session_state["profile_detail_dataset_id"] = ds["dataset_id"]
                st.session_state["profile_detail_run_id"] = None
                st.session_state["confirm_delete_profile_id"] = None
                st.rerun()
        with col_meta:
            st.markdown(
                build_profile_dataset_meta_html(
                    ds["uploaded_at"],
                    validation_status=val_status,
                    has_baseline=has_baseline,
                    experiment_count=len(ds_runs),
                ),
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="ModelReplay — ML Failure & Recovery Lab",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()
    _restore_persisted_session()
    theme = _active_theme()
    apply_custom_styles(theme)

    page = _render_sidebar()
    prev_page = st.session_state.get("last_nav_page")
    if page != prev_page:
        if prev_page == "Profile" and page != "Profile":
            st.session_state["profile_detail_dataset_id"] = None
            st.session_state["profile_detail_run_id"] = None
            st.session_state["confirm_delete_profile_id"] = None
        st.session_state["last_nav_page"] = page

    _consume_flash()
    if _current_user() is None:
        _page_home()
        if st.session_state.get("_cookie_sync_action") == ("clear", ""):
            _inject_session_cookie_sync("clear", "")
            st.session_state["_cookie_sync_action"] = None
        return

    if page == "Home":
        _page_home()
    elif page == "Dataset & Baseline":
        _page_dataset_baseline(theme)
    elif page == "Incident Simulator":
        _page_incident_simulator(theme)
    elif page == "Diagnosis & Recovery":
        _page_diagnosis_recovery(theme)
    elif page == "Experiment History":
        _page_experiment_history(theme)
    elif page == "Profile":
        _page_profile(theme)

    raw_tok = st.session_state.get("auth_session_token")
    if raw_tok:
        update_auth_session_context(
            str(raw_tok),
            active_dataset_id=st.session_state.get("active_dataset_id"),
            detail_dataset_id=st.session_state.get("profile_detail_dataset_id"),
            detail_run_id=st.session_state.get("profile_detail_run_id"),
            last_page=page,
            theme=theme,
            db_path=DB_PATH,
        )
        _inject_session_cookie_sync("set", str(raw_tok))
        st.session_state["_cookie_sync_action"] = None

    if page in ("Dataset & Baseline", "Incident Simulator"):
        _inject_csv_only_file_picker()


if __name__ == "__main__":
    main()
