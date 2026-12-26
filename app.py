"""ModelReplay — Spreadsheet prediction checks (Streamlit UI)."""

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
from modelreplay.wording import (
    METRIC_GUIDE, RECOVERY_GUIDE, cause, decimal_text, display_details, display_number,
    evidence, experiment_change,
    plain, readable_date, repair_result, run_label, saved_recovery_scope, warning_text,
)
from modelreplay.ui import (
    apply_custom_styles,
    build_diagnosis_highlights_html,
    build_final_report_summary_html,
    build_incident_details_cards_html,
    build_incident_impact_html,
    build_manual_review_warnings_html,
    build_profile_dataset_entry_html,
    build_profile_dataset_meta_html,
    build_recovery_comparison_html,
    build_recovery_scale_html,
    display_batch_label,
    friendly_batch_label,
    get_mark_icon_path,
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
    render_brand_logo_html,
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
        "home_view": "landing",
        "last_home_view": "landing",
        "auth_mode_choice": "Log In",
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
        "last_profile_detail_id": None,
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
    st.session_state["home_view"] = "landing"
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
    st.session_state["home_view"] = "landing"
    st.session_state["auth_mode_choice"] = "Log In"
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
    st.session_state["dataset_upload_version"] = st.session_state.get("dataset_upload_version", 0) + 1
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


def _open_auth_view(mode: str = "Log In") -> None:
    st.session_state["home_view"] = "auth"
    st.session_state["auth_mode_choice"] = mode


def _render_sidebar(theme: str = "light") -> str:
    user = _current_user()
    if st.session_state.get("pending_nav_page"):
        st.session_state["nav_page"] = st.session_state["pending_nav_page"]
        st.session_state["pending_nav_page"] = None

    with st.sidebar:
        logo_html = render_brand_logo_html(
            theme,
            height_px=28,
            responsive_compact=True,
        )
        st.markdown(
            f"""
<div class="mr-brand-block">
{logo_html}
<div class="mr-brand-sub">Check spreadsheet predictions</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        if user is None:
            st.markdown(
                '<div class="mr-sidebar-note">'
                "Private local lab. Sign in or create an account to upload spreadsheets and save experiments."
                "</div>",
                unsafe_allow_html=True,
            )
            if st.session_state.get("home_view") == "auth":
                if st.button("Back to Overview", width="stretch", key="sidebar_overview_btn"):
                    st.session_state["home_view"] = "landing"
                    st.rerun()
            else:
                if st.button("Sign In", type="primary", width="stretch", key="sidebar_signin_btn"):
                    _open_auth_view("Log In")
                    st.rerun()
            st.divider()
            with st.container(key="mr_theme_switch"):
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
<div class="mr-sidebar-account">
<span class="mr-sidebar-account-name">{safe_name}</span>
<span class="mr-sidebar-account-handle">@{safe_handle}</span>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mr-sidebar-nav-marker"></div>', unsafe_allow_html=True)
        selected = st.radio(
            "Navigation",
            PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        with st.container(key="mr_theme_switch"):
            st.toggle(
                "Dark mode",
                key="dark_mode_toggle",
                help="Switch the lab interface and charts between Light and Dark themes.",
            )
        if st.button("Log Out", width="stretch", key="sidebar_logout_btn"):
            _logout_user()

    return selected


def _render_auth_view(theme: str) -> None:
    if st.button("← Back to overview", key="auth_back_to_overview"):
        st.session_state["home_view"] = "landing"
        st.rerun()

    _, center_col, _ = st.columns([1.0, 1.35, 1.0])
    with center_col:
        mark_html = render_brand_logo_html(theme, icon_only=True, height_px=44)
        mode = st.session_state.get("auth_mode_choice", "Log In")
        heading = "Create your local account" if mode == "Create Account" else "Sign in to ModelReplay"
        st.markdown(
            f"""
<div class="mr-auth-header">
{mark_html}
<h1 class="mr-auth-title">{heading}</h1>
<p class="mr-auth-sub">Your spreadsheets, baseline models, and saved reports stay private on this computer.</p>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mr-auth-mode-marker"></div>', unsafe_allow_html=True)
        selected_mode = st.radio(
            "Authentication mode",
            ["Log In", "Create Account"],
            horizontal=True,
            key="auth_mode_choice",
            label_visibility="collapsed",
        )

        if selected_mode == "Log In":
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
        else:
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

        st.caption(
            "What we record: your username, account ID, name, optional email, sign-in dates, uploaded CSVs, "
            "and saved experiment summaries for authorized local review."
        )


def _page_home(theme: str | None = None, *, animate_home: bool = False) -> None:
    resolved_theme = theme or _active_theme()
    user = _current_user()

    if user is None and st.session_state.get("home_view") == "auth":
        _render_auth_view(resolved_theme)
        return

    heading_cls = "mr-anim-heading" if animate_home else ""
    stagger_cls = "mr-anim-stagger" if animate_home else ""
    enter_cls = "is-entering" if animate_home else ""

    # Minimal landing header: ModelReplay logo on left, discreet Sign In on upper right (no full navbar)
    top_left, top_right = st.columns([5.2, 1.15], vertical_alignment="center")
    with top_left:
        st.markdown(
            render_brand_logo_html(resolved_theme, height_px=34, responsive_compact=True),
            unsafe_allow_html=True,
        )
    with top_right:
        if user is None:
            if st.button("Sign In", key="landing_top_signin_btn", type="secondary", width="stretch"):
                _open_auth_view("Log In")
                st.rerun()
        else:
            safe_handle = html.escape(str(user["username"]))
            st.markdown(
                f'<div style="display:flex;justify-content:flex-end;">'
                f'<span class="mr-signed-in-chip"><span class="mr-signed-in-dot"></span>@{safe_handle}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div class="mr-landing-header-rule"></div>', unsafe_allow_html=True)

    # Introductory Hero + Safe Testing Guarantee panel
    st.markdown(
        f"""
<div class="mr-landing-hero">
<div class="{heading_cls}">
<p class="mr-hero-kicker">Local spreadsheet failure &amp; recovery lab</p>
<h1 class="mr-hero-title">See how spreadsheet mistakes affect your predictions before they cause harm</h1>
<p class="mr-hero-lead">Choose a number in your spreadsheet to predict. ModelReplay learns from past rows, tests realistic data errors on a separate copy, diagnoses what broke without peeking, and compares safe fixes while leaving your original file untouched.</p>
</div>
<div class="mr-hero-panel {stagger_cls}" style="--mr-sec-idx:1;">
<div class="mr-hero-panel-head">Built around safe replay</div>
<div class="mr-hero-panel-list">
<div class="mr-hero-panel-item">
<span class="mr-hero-panel-dot"></span>
<div>
<div class="mr-hero-panel-label">Original file never overwritten</div>
<div class="mr-hero-panel-note">Every simulated error and candidate fix runs on an isolated copy.</div>
</div>
</div>
<div class="mr-hero-panel-item">
<span class="mr-hero-panel-dot"></span>
<div>
<div class="mr-hero-panel-label">Truth-blind column diagnosis</div>
<div class="mr-hero-panel-note">Detects blanks, scale mix-ups, and extreme numbers from data patterns alone.</div>
</div>
</div>
<div class="mr-hero-panel-item">
<span class="mr-hero-panel-dot"></span>
<div>
<div class="mr-hero-panel-label">Runs locally on your computer</div>
<div class="mr-hero-panel-note">Private account storage with no external APIs or paid services.</div>
</div>
</div>
</div>
</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    hero_cta_col, _ = st.columns([1.2, 3.8])
    with hero_cta_col:
        if user is None:
            if st.button("Get Started", type="primary", width="stretch", key="landing_hero_get_started_btn"):
                _open_auth_view("Create Account")
                st.rerun()
        else:
            st.button(
                "Go to Dataset & Baseline",
                type="primary",
                width="stretch",
                key="landing_signedin_start_btn",
                on_click=_navigate_to,
                args=("Dataset & Baseline",),
            )

    features = [
        (
            "shield",
            "Safe Testing Sandbox",
            "Your original spreadsheet and trained model are never overwritten. Every test runs on a separate copy first.",
        ),
        (
            "search",
            "Automatic Problem Finder",
            "Without peeking at what you changed, ModelReplay inspects your columns and highlights values that look unusual.",
        ),
        (
            "check",
            "Compare Possible Fixes",
            "Each possible fix is tested on a copy. When actual answers are available, you can see whether the predictions got closer.",
        ),
        (
            "folder",
            "Your Saved Work",
            "Your Profile keeps the files, models and reports you save. Other website accounts cannot open your Profile.",
        ),
    ]
    pillars_html = "".join(
        f'<div class="mr-pillar-item">'
        f'<div class="mr-pillar-head">{svg_icon(icon, size=16)}<span>{title}</span></div>'
        f'<p class="mr-pillar-desc">{desc}</p>'
        f"</div>"
        for icon, title, desc in features
    )

    st.markdown(
        f"""
<div class="mr-pillars-grid {stagger_cls}" style="--mr-sec-idx:2;">{pillars_html}</div>
<div class="mr-safety-grid {stagger_cls}" style="--mr-sec-idx:3;">
<div class="mr-safety-item">
<h4>Why It Exists · The Problem</h4>
<p>Prediction tools quietly give bad answers when incoming files have blank cells, wrong units (like quintals instead of kg), or typo spikes—without showing an error message.</p>
</div>
<div class="mr-safety-item">
<h4>How It Works · The Safety Rule</h4>
<p>Your original file and trained model are never changed. Every simulated mistake and candidate fix runs on a separate copy first so bad edits are caught before causing harm.</p>
</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("How the six-step workflow works", "layers")
    st.caption("Follow one guided path from your raw CSV to a verified recovery report.")

    rail_nodes = [
        ("01", "Dataset"),
        ("02", "Baseline"),
        ("03", "Incident Simulation"),
        ("04", "Diagnosis"),
        ("05", "Recovery"),
        ("06", "History & Report"),
    ]
    rail_html = "".join(
        f'<div class="mr-wf-rail-node {enter_cls}" style="--mr-idx:{idx};">'
        f'<span class="mr-wf-rail-num">{num}</span>'
        f'<span class="mr-wf-rail-name">{name}</span>'
        f"</div>"
        for idx, (num, name) in enumerate(rail_nodes)
    )

    acts = [
        (
            "ACT 1 · PREPARE",
            "database",
            "Establish a clean reference",
            [
                (
                    "01 · Dataset",
                    "Upload and verify your CSV",
                    "Choose the number to predict. ModelReplay checks for valid types, skips unfair answer-hint columns, and groups rows for learning and testing.",
                ),
                (
                    "02 · Baseline",
                    "Learn normal patterns",
                    "Train and freeze a baseline model on clean training rows so every later test measures prediction shifts against a steady benchmark.",
                ),
            ],
        ),
        (
            "ACT 2 · TEST & SPOT",
            "search",
            "Replay and inspect mistakes",
            [
                (
                    "03 · Incident Simulation",
                    "Stress-test a safe copy",
                    "Apply controlled errors—missing entries, wrong measurement units, or sudden extreme numbers—to an isolated copy while your CSV stays untouched.",
                ),
                (
                    "04 · Diagnosis",
                    "Find what broke without peeking",
                    "Compare the messy copy against normal patterns to pinpoint affected columns, explain likely causes in plain words, and flag unclear shifts.",
                ),
            ],
        ),
        (
            "ACT 3 · RECOVER & SAVE",
            "shield",
            "Verify fixes and keep records",
            [
                (
                    "05 · Recovery",
                    "Check whether fixes actually help",
                    "Test clean repairs on separate copies, automatically block options that worsen error, and measure how much prediction error was recovered.",
                ),
                (
                    "06 · Experiment History & Report",
                    "Review and download results",
                    "Track experiments over time, export JSON or CSV reports, and revisit any dataset's full six-step trail in your Profile.",
                ),
            ],
        ),
    ]

    acts_html = []
    for act_idx, (tag, icon, act_title, steps) in enumerate(acts):
        steps_html = "".join(
            f'<div class="mr-wf-step-row">'
            f'<div class="mr-wf-step-num">{s_num}</div>'
            f'<div class="mr-wf-step-title">{s_title}</div>'
            f'<p class="mr-wf-step-desc">{s_desc}</p>'
            f"</div>"
            for s_num, s_title, s_desc in steps
        )
        acts_html.append(
            f'<div class="mr-wf-act {stagger_cls}" style="--mr-sec-idx:{act_idx + 2};">'
            f'<div class="mr-wf-act-head">'
            f'<div class="mr-wf-act-tag">{tag}</div>'
            f'<div class="mr-wf-act-title">{svg_icon(icon, size=16)}<span>{act_title}</span></div>'
            f"</div>"
            f'<div class="mr-wf-act-steps">{steps_html}</div>'
            f"</div>"
        )

    st.markdown(
        f"""
<div class="mr-wf-rail">{rail_html}</div>
<div class="mr-wf-acts">{"".join(acts_html)}</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    render_section_title("Problems you can test", "alert")
    st.caption("Compare each data quality failure mode and how ModelReplay diagnoses and tests fixes safely.")

    failure_rows = [
        (
            "Missing Entries",
            "Blank or skipped cells in an incoming spreadsheet (for example, missing mileage or weight entries).",
            "Measures missingness shift against training rows and tests grouped or global training-median fills on a copy.",
        ),
        (
            "Wrong Measurement Units",
            "Numbers entered in the wrong scale—such as quintals instead of kilograms (100x difference).",
            "Applies verified unit conversion rules when known, or flags unverified scale shifts for manual review.",
        ),
        (
            "Extreme Typo Spikes",
            "Sudden unrealistic numbers caused by extra zeros, sensor glitches, or manual typing mistakes.",
            "Highlights out-of-range tails and compares outlier replacement vs range clipping against the frozen baseline.",
        ),
    ]
    rows_html = "".join(
        f"<tr><td>{ftitle}</td><td>{fdesc}</td><td>{fhandling}</td></tr>"
        for ftitle, fdesc, fhandling in failure_rows
    )
    st.markdown(
        f"""
<div class="mr-table-wrap">
<table class="mr-data-table {enter_cls}">
<thead>
<tr>
<th>Data Problem</th>
<th>What happens in your CSV</th>
<th>How ModelReplay handles it</th>
</tr>
</thead>
<tbody>
{rows_html}
</tbody>
</table>
</div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("What kind of CSV files work with ModelReplay?"):
        st.markdown(
            "- Any standard `.csv` spreadsheet with at least **60 rows**.\n"
            "- At least one **plain number column** that you want to predict (for example, `Selling_Price`, `Sales`, or `modal_price`).\n"
            "- Everything runs **100% locally on your own computer**—no external accounts or paid services needed."
        )

    st.divider()
    st.info(
        "**What we record** — Your account stores your username, account ID, name, optional email and sign-in dates. "
        "We save your CSV, model and experiment results so you can return to them. "
        "For support and oversight, authorized staff can review usernames and IDs, file names, upload dates, "
        "dataset sizes, column names, test counts and saved analysis summaries. This review excludes CSV rows and sign-in details."
    )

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

    st.markdown(
        f"""
<div class="mr-cta-band {stagger_cls}" style="--mr-sec-idx:3;">
<h3 class="mr-cta-title">Ready to test your spreadsheet?</h3>
<p class="mr-cta-sub">Create a local account or sign in to upload a CSV, freeze your baseline model, and inspect recovery results safely.</p>
</div>
        """,
        unsafe_allow_html=True,
    )
    cta_col, _ = st.columns([1.2, 3.8])
    with cta_col:
        if st.button("Get Started", type="primary", width="stretch", key="landing_bottom_get_started_btn"):
            _open_auth_view("Create Account")
            st.rerun()


def _show_details(payload):
    st.json(display_details(payload))


def _show_table(frame, *, width, hide_index, raw=False):
    # Preserve numeric sorting and the original values behind the displayed cells.
    formats = {}
    num_cols = list(frame.select_dtypes(include="number").columns)
    text_cols = [c for c in frame.columns if c not in num_cols]
    for name in num_cols:
        if raw:
            formats[name] = decimal_text
        elif pd.api.types.is_integer_dtype(frame[name]):
            formats[name] = "{:,}"
        elif name in ("Severity", "Runtime (s)", "R2"):
            formats[name] = "{:,.4f}" if name == "R2" else "{:,.3f}"
        else:
            formats[name] = display_number

    is_dark = _active_theme() == "dark"
    even_bg = "#1B232D" if is_dark else "#F8FAFC"
    odd_bg = "#171E26" if is_dark else "#FFFFFF"

    def _stripe_rows(row):
        bg = even_bg if (row.name % 2 == 1 if isinstance(row.name, int) else False) else odd_bg
        return [f"background-color: {bg};" for _ in row]

    styled = frame.reset_index(drop=True).style.format(formats, na_rep="—").apply(_stripe_rows, axis=1)
    if num_cols:
        styled = styled.set_properties(subset=num_cols, **{"text-align": "right"})
    if text_cols:
        styled = styled.set_properties(subset=text_cols, **{"text-align": "left"})
    st.dataframe(styled, width=width, hide_index=hide_index)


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
        if show_header:
            st.warning(warning_text(w))

    if show_header:
        render_section_title(f"Dataset Profile — {source_label}", "database")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", f"{info['row_count']}")
    k2.metric("Columns", f"{info['column_count']}")
    k3.metric("Number to predict", schema.target_column)
    k4.metric("Blank cells", f"{int(clean_df.isna().sum().sum()):,}")
    with st.expander("Advanced Details · File and row groups"):
        _show_details({"SHA-256": info["dataset_hash"], "split": splits.split_metadata})
    if show_header:
        st.success("This file passed the checks. Review any warnings, then train or load a model below.")

    completeness = float(1.0 - clean_df.isna().mean().mean())
    st.caption(f"Cells filled in — **{completeness:.1%}**")
    st.progress(min(max(completeness, 0.0), 1.0))

    st.plotly_chart(plot_split_timeline(splits.split_metadata, theme=theme), theme=None, width="stretch")
    split_sum = summarize_dataset_split(splits.split_metadata)
    if split_sum["total_rows"] > 0:
        sp_parts = ", ".join(f"{s['label']} {s['rows']:,} ({s['pct']:.1f}%)" for s in split_sum["splits"])
        render_chart_oneline(
            f"<strong>{split_sum['total_rows']:,} rows</strong> grouped for different jobs — {sp_parts}. "
            "Training rows teach the model. Validation rows help check fixes. Test rows measure mistakes on new examples."
        )

    tab_prof, tab_dist, tab_prev = st.tabs(
        ["Columns and blanks", "Explore values", "Data Preview (Top 15 Rows)"]
    )
    with tab_prof:
        profile = summarize_dataframe(clean_df, schema)
        profile["role"] = profile["role"].replace({
            "feature": "Used to predict", "target": "Answer", "date (immutable)": "Date (unchanged)", "excluded": "Left out",
        })
        profile["type"] = profile["type"].replace({"numeric": "Number", "categorical": "Category"})
        profile["summary"] = (profile["summary"].str.replace("median=", "Middle value ", regex=False)
                              .str.replace("range=", "range ", regex=False))
        numeric = profile["type"] == "Number"
        profile.loc[numeric, "summary"] = profile.loc[numeric, "summary"].str.replace(
            r"-?\d+\.\d+", lambda match: decimal_text(match[0]), regex=True,
        )
        profile.columns = [name.replace("_", " ").capitalize().replace("pct", "%") for name in profile.columns]
        _show_table(profile, width="stretch", hide_index=True)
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
            exp_col = st.selectbox("Choose a number column", num_cols, key=explorer_key)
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
                    f"<strong>Values (<code>{html.escape(exp_col)}</code>):</strong> The middle value (median) is "
                    f"<strong>{med_v:,.2f}{u_sfx}</strong> (middle 50%: {q25:,.2f}–{q75:,.2f} across {len(vals_num):,} rows), "
                    "showing where normal values cluster."
                )
    with tab_prev:
        _show_table(clean_df.head(15), width="stretch", hide_index=True, raw=True)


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

    test = art.baseline_metrics["test"]
    st.markdown(
        f"On **{test['n_rows']:,}** rows kept aside for testing, predictions for "
        f"`{art.schema.target_column}` were off by **{display_number(test['mae'])} {unit_label}** on average."
    )
    st.write(METRIC_GUIDE)
    with st.expander("Advanced Details · Saved model and settings"):
        render_model_details_cards(art)
        _show_details({"SHA-256": art.model_hash, "version": art.model_version, "created_at": art.created_at,
                 "seed": art.seed, "split": art.split_metadata, "metrics": art.baseline_metrics})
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
        render_section_title("How far off were the test predictions?", "chart")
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
        "Continue with a saved file below, or upload a new CSV spreadsheet with at least 60 rows. The app uses a copy for experiments.",
        "database",
    )

    st.caption(
        "Your file stays in your account. Authorized reviewers can see your account ID, username, file details, "
        "column names and saved test summaries. They cannot view individual rows through this review."
    )
    saved_files, saved_error = list_uploaded_datasets(
        DB_PATH, limit=200, user_id=_current_user_id()
    )
    if saved_error:
        st.warning(f"Your saved files could not be listed right now. {saved_error}")
    elif saved_files:
        active_id = st.session_state.get("active_dataset_id")
        saved_ids = [str(record["dataset_id"]) for record in saved_files]
        if active_id is None and st.session_state.get("raw_df") is None:
            try:
                _activate_stored_dataset(saved_files[0], touch_db=False)
                active_id = saved_ids[0]
            except (OSError, ValueError, DataValidationError) as exc:
                st.warning(f"Could not reopen the latest saved file. {exc}")

        st.subheader("Your saved files")
        st.write("Choose a saved file to continue where you left off. Its saved model and results will appear below.")
        chosen_id = st.selectbox(
            "Saved file",
            saved_ids,
            index=saved_ids.index(str(active_id)) if str(active_id) in saved_ids else 0,
            format_func=lambda dataset_id: next(
                record["file_name"] for record in saved_files if str(record["dataset_id"]) == dataset_id
            ),
            key=f"baseline_saved_dataset_choice_{active_id}",
        )
        if st.button("Open saved file", key="baseline_open_saved_file"):
            selected_record = next(record for record in saved_files if str(record["dataset_id"]) == chosen_id)
            try:
                _, message = _activate_stored_dataset(selected_record)
                _set_flash(message)
                st.rerun()
            except (OSError, ValueError, DataValidationError) as exc:
                st.error(f"Could not open this saved file. {exc}")

    uploaded = st.file_uploader(
        "Choose a CSV spreadsheet",
        type=["csv"],
        help="Save the spreadsheet as CSV (UTF-8). Every row needs a number in the answer column.",
        key=f"dataset_upload_{st.session_state.get('dataset_upload_version', 0)}",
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
            date_choices = ["<None — group rows at random>"] + cols
            default_date_idx = date_choices.index("date") if "date" in date_choices else 0

            m1, m2, m3 = st.columns(3)
            with m1:
                target_col = st.selectbox("Number to predict (target)", target_options, index=default_target_idx)
            with m2:
                date_choice = st.selectbox("Optional date for sorting rows", date_choices, index=default_date_idx)
                date_col = None if date_choice.startswith("<None") else date_choice
            with m3.expander("Advanced Details"):
                st.caption("Keep this seed number to repeat the same random choices.")
                up_seed = int(st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="upload_seed"))

            if st.button("Check and save file", type="primary"):
                saved_profile = _validate_and_persist_dataset(
                    raw_df=raw_df,
                    raw_bytes=raw_bytes,
                    file_name=uploaded.name,
                    target_col=target_col,
                    date_col=date_col,
                    seed=up_seed,
                    restore_saved_baseline=False,
                )
                st.session_state["dataset_upload_version"] = st.session_state.get("dataset_upload_version", 0) + 1
                _set_flash(
                    f"Validated, updated, and saved '{saved_profile['file_name']}' to your Profile ({saved_profile['row_count']} rows)."
                )
                st.rerun()
        except DataValidationError as exc:
            st.error(warning_text(exc))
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

        with st.expander("Advanced Details · Change the answer, date or seed", expanded=False):
            try:
                cols = list(active_raw.columns)
                numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(active_raw[c])]
                target_options = numeric_cols if numeric_cols else cols
                t_idx = target_options.index(active_schema.target_column) if active_schema.target_column in target_options else 0
                date_choices = ["<None — group rows at random>"] + cols
                d_idx = date_choices.index(active_schema.date_column) if active_schema.date_column in date_choices else 0
                curr_seed = int(active_splits.split_metadata.get("seed", 42)) if active_splits else 42

                u1, u2, u3 = st.columns(3)
                with u1:
                    upd_target = st.selectbox("Number to predict (target)", target_options, index=t_idx, key="upd_target_col")
                with u2:
                    upd_date_choice = st.selectbox("Optional date for sorting rows", date_choices, index=d_idx, key="upd_date_col")
                    upd_date = None if upd_date_choice.startswith("<None") else upd_date_choice
                with u3:
                    st.caption("Keep this seed number to repeat the same random choices.")
                    upd_seed = int(st.number_input("Seed", min_value=0, max_value=99999, value=curr_seed, step=1, key="upd_seed"))

                if st.button("Check and save file", type="primary", key="update_active_ds_btn"):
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
                st.error(warning_text(exc))
            except Exception as exc:
                st.error(f"Could not update active dataset: {exc}")

    clean_df: pd.DataFrame | None = st.session_state.get("clean_df")
    schema: DatasetSchema | None = st.session_state.get("schema")
    splits: DatasetSplits | None = st.session_state.get("splits")

    if clean_df is None or schema is None or splits is None:
        st.info("Choose a CSV above and click Check and save file to see its columns and train a model.")
        user_b_dir = _user_baseline_dir()
        if (user_b_dir / "baseline_bundle.joblib").exists():
            if st.button("Load a saved model"):
                try:
                    art = load_baseline_artifact(user_b_dir, allowed_root=ARTIFACT_ROOT)
                    st.session_state["baseline_artifact"] = art
                    st.session_state["schema"] = art.schema
                    st.session_state["active_dataset_id"] = None
                    st.session_state["repair_policy"] = default_repair_policy()
                    st.session_state["active_experiment"] = None
                    st.session_state.pop("explorer_feature", None)
                    _set_flash("Saved model loaded. Open Incident Simulator to try a test.")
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
    render_section_title("Teach the model using this file", "cpu")
    model_seed = int(splits.split_metadata.get("seed", 42))
    st.write("The model learns to predict your chosen number from other columns. This first model is your baseline. Freezing it keeps it the same for each comparison.")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Train & Freeze Baseline Model", type="primary", width="stretch"):
            with st.spinner("Learning from your rows and checking repair rules…"):
                _train_and_freeze_baseline(seed=model_seed)
            _set_flash("Your model is saved. Review the test error, then open Incident Simulator.")
            st.rerun()
    with b2:
        if st.button("Load saved model", width="stretch"):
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
                    _set_flash("The saved model passed its file check and is ready to use.")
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
        with st.expander("Advanced Details · Repair rules"):
            _show_details(policy.to_dict())


def _page_incident_simulator(theme: str) -> None:
    render_page_header(
        "Incident Simulator",
        "Choose a problem to create on a copy, then run the experiment. Your uploaded file, actual answers and saved model stay unchanged.",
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
    st.write("Choose rows with actual answers to measure prediction error. Without answers you can still see which values and predictions changed.")
    batch_source = st.selectbox("Which rows should we test?", batch_options, format_func=lambda name: {
        "Held-Out Test Split (Labelled)": "Test rows with answers",
        "Validation Split (Labelled)": "Validation rows with answers",
        "Unlabelled Held-Out Batch (Labels Stripped)": "Test rows with answers hidden",
        "Upload Unlabelled Live CSV Batch": "Upload another CSV with or without answers",
    }[name])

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
            "Upload a CSV with the same input columns",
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
                answers = "with actual answers" if b_info["has_labels"] else "without actual answers"
                st.success(f"Loaded {b_info['row_count']:,} rows {answers}.")
            except DataValidationError as exc:
                st.error(warning_text(exc))

    if y_true is None and clean_X is not None:
        st.info("Without actual answers, we can check values but cannot measure prediction error or recovery.")

    st.divider()
    eligible_features = schema.eligible_simulation_features
    if not eligible_features:
        st.error("This file needs a number column besides the answer to run a test. Choose another file in Dataset & Baseline.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        # Selectbox 1: Problem to try
        scenario = st.selectbox(
            "Problem to try",
            ["unit_mismatch", "missing_values", "numeric_spikes", "clean"],
            format_func=lambda s: {
                "unit_mismatch": "Use the wrong units",
                "missing_values": "Leave some cells blank",
                "numeric_spikes": "Create extreme numbers",
                "clean": "Leave everything unchanged",
            }[s],
            help="Choose a mistake or check for false alarms on unchanged rows.",
        )
    with c2:
        default_feat_idx = eligible_features.index("arrivals_kg") if "arrivals_kg" in eligible_features else 0
        # Selectbox 2: Number column to change
        target_feature = st.selectbox(
            "Number column to change",
            eligible_features,
            index=default_feat_idx,
            disabled=(scenario == "clean"),
            help="Target, date, and ID columns are excluded automatically.",
        )
    with c3.expander("Advanced Details"):
        st.caption("Keep this seed number to repeat the same random choices.")
        sim_seed = int(st.number_input("Incident Random Seed", min_value=0, max_value=99999, value=42, step=1))

    missing_rate = 0.25
    unit_factor = 0.01
    unit_fraction = 1.0
    spike_rate = 0.15
    spike_mult = 10.0
    spike_dir = "high"

    if scenario == "missing_values":
        missing_pct = st.slider("Rows to leave blank (%)", min_value=5, max_value=60, value=30, step=5)
        missing_rate = missing_pct / 100.0
    elif scenario == "unit_mismatch":
        u1, u2 = st.columns(2)
        with u1:
            unit_preset = st.selectbox(
                "How to change the numbers",
                [
                    "Quintal reported instead of kg (0.01x) [Known Rule]",
                    "100x scale inflation (100.0x) [Known Rule]",
                    "Tonnes / 0.001x scale (0.001x) [Unverified/Unknown]",
                    "Custom Factor",
                ],
                format_func=lambda option: {
                    "Quintal": "Divide by 100",
                    "100x": "Multiply by 100",
                    "Tonnes": "Divide by 1,000 (check the units yourself)",
                    "Custom": "Choose a multiplier",
                }[option.split()[0]],
            )
            st.caption("A conversion can only be suggested if the column has a matching unit rule.")
            if unit_preset.startswith("Quintal"):
                unit_factor = 0.01
            elif unit_preset.startswith("100x"):
                unit_factor = 100.0
            elif unit_preset.startswith("Tonnes"):
                unit_factor = 0.001
            else:
                unit_factor = float(
                    st.number_input("Multiply by a number other than 1", min_value=0.0001, max_value=10000.0, value=0.05, format="%.4f")
                )
        with u2:
            unit_frac_pct = st.slider("Rows to change (%)", min_value=10, max_value=100, value=100, step=10)
            unit_fraction = unit_frac_pct / 100.0
    elif scenario == "numeric_spikes":
        s1, s2, s3 = st.columns(3)
        with s1:
            spike_pct = st.slider("Rows to change (%)", min_value=5, max_value=45, value=15, step=5)
            spike_rate = spike_pct / 100.0
        with s2:
            spike_mult = float(st.slider("Size of the change (multiplier)", min_value=2, max_value=25, value=10, step=1))
        with s3:
            spike_dir = st.selectbox("Make numbers high, low or both", ["high", "low", "mixed"])
    else:
        st.caption("No values will change. Check whether the app raises any false alarms.")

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
            _set_flash("Test complete. Review the changes below, then open Diagnosis & Recovery.")
            st.rerun()
        except IncidentConfigError as exc:
            st.error(warning_text(exc))

    exp = st.session_state.get("active_experiment")
    if exp is None:
        st.info("Choose the rows and test above. Click **Run Experiment** to compare predictions.")
        return

    truth = exp["truth"]
    diag = exp["diagnosis"]
    st.divider()
    render_section_title("What changed on the copy?", "chart")
    st.write(experiment_change(truth.scenario, truth.target_feature, truth.parameters))
    if exp.get("y_true") is None:
        st.info("There are no actual answers for these rows. A change in predictions alone cannot tell us if they improved.")
    p_feat = truth.target_feature or schema.eligible_simulation_features[0]
    unit = str(schema.feature_specs.get(p_feat, {}).get("unit", ""))

    n_total = len(exp["clean_X"])
    n_mutated = len(truth.affected_row_indices)
    mutated_ratio = n_mutated / max(n_total, 1)

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Test", plain(truth.scenario))
    col_b.metric("Changed column", truth.target_feature or "None (Clean)")
    col_c.metric("Affected rows", f"{n_mutated} / {n_total} ({mutated_ratio:.1%})")
    col_d.metric("Columns flagged by checks", ", ".join(diag.flagged_features) or "None")

    st.progress(min(max(mutated_ratio, 0.0), 1.0))

    clean_preds = predict_with_frozen_model(art, exp["clean_X"])
    corr_preds = predict_with_frozen_model(art, exp["corrupted_X"])

    if exp.get("y_true") is not None:
        y_arr = np.asarray(exp["y_true"], dtype=float)
        c_mae = float(np.mean(np.abs(y_arr - clean_preds)))
        k_mae = float(np.mean(np.abs(y_arr - corr_preds)))
        st.metric(
            "Average error after the test (MAE, lower is better)",
            f"{k_mae:,.2f} {schema.target_unit}",
            delta=f"{k_mae - c_mae:+,.2f} vs original ({c_mae:,.2f})",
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
            f"<strong>Values (<code>{html.escape(p_feat)}</code>):</strong> Middle value on the copy is "
            f"<strong>{k_med_txt}</strong> vs original <strong>{c_med_txt}</strong>. Taller bars mean more rows in that range."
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
            f"<strong>Prediction changes:</strong> Average prediction shifted by <strong>{mean_drift:+,.2f} "
            f"{html.escape(schema.target_unit)}</strong>. Dots on the line are unchanged."
        )

    if n_mutated > 0 and truth.target_feature:
        with st.expander("See sample rows before and after"):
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
            _show_samples(diff_df, p_feat)

    st.button(
        "Proceed to Diagnosis & Recovery",
        type="primary",
        on_click=_navigate_to,
        args=("Diagnosis & Recovery",),
    )


def _page_diagnosis_recovery(theme: str) -> None:
    render_page_header(
        "Diagnosis & Recovery",
        "Check the highlighted columns and warnings. Use Evaluate Repair to test fixes on copies and save a report. Your file and trained model stay unchanged.",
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
        "clean": ("No problem detected", "mr-pill-ok"),
        "benign_drift": ("Small changes within limits", "mr-pill-info"),
        "incident_detected": ("Incident Detected", "mr-pill-warn"),
        "manual_review_required": ("Manual Review Required", "mr-pill-err"),
        "schema_invalid": ("Required data missing or invalid", "mr-pill-err"),
    }
    label, css_cls = status_map.get(diag.overall_status, (diag.overall_status, "mr-pill-info"))
    st.markdown(
        f'<span class="mr-status-pill {css_cls}">{html.escape(label)}</span> We compared these rows with the training rows without telling the checker what changed.',
        unsafe_allow_html=True,
    )

    warnings_html = build_manual_review_warnings_html(diag.to_dict())
    if warnings_html:
        st.markdown(warnings_html, unsafe_allow_html=True)

    findings_dicts = [f.to_dict() for f in diag.feature_findings]
    row_anom = diag.row_anomaly_summary

    d_left, d_right = st.columns([2, 1])
    with d_left:
        st.plotly_chart(plot_diagnosis_severity(findings_dicts, theme=theme), theme=None, width="stretch")
        if findings_dicts:
            top_f = max(findings_dicts, key=lambda r: float(r.get("severity_score", 0.0)))
            render_chart_oneline(
                f"<strong>Column Severity Graph:</strong> Highest score is <code>{html.escape(str(top_f['feature']))}</code> "
                f"(<strong>{float(top_f['severity_score']):,.2f}</strong>, {html.escape(cause(top_f))}), "
                "compared with training rows. Higher scores mean larger differences."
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
                f"({row_anom['anomaly_count']}/{row_anom['total_rows']}) vs {float(row_anom['train_baseline_anomaly_rate']):.1%} in training"
                ". A row can look unusual even when it is correct."
            )

    _show_findings(findings_dicts)

    st.divider()
    render_section_title("Check possible fixes", "shield")
    st.write("Evaluate Repair tests possible fixes on separate copies and saves a report. Your upload and model stay unchanged.")
    with st.expander("Advanced Details · Diagnosis and repair rules"):
        _show_details(diag.to_dict())
        _show_details(policy.to_dict())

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
        with st.spinner("Checking fixes on separate copies…"):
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
            _set_flash("Results saved in Experiment History. Review the error scores and warnings below.")
            st.rerun()

    ev: EvaluationSummary | None = exp.get("evaluation")
    if ev is None:
        st.info("Click **Evaluate Repair** to save the results, even if a fix is unsafe.")
        return

    _render_outcome_banner(ev.recommendation_outcome, ev.recommended_candidate_id)
    _show_notes(ev.notes)
    st.write(repair_result({"evaluation": ev.to_dict(), "diagnosis": diag.to_dict()}, schema.target_unit))
    st.write(METRIC_GUIDE)
    st.write(RECOVERY_GUIDE)
    rec_cand = next(
        (c for c in ev.candidate_evaluations if c["candidate_id"] == ev.recommended_candidate_id),
        None,
    )

    if ev.has_labels and ev.clean_metrics and ev.corrupted_metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Original MAE", f"{ev.clean_metrics['mae']:,.2f}")
        m2.metric(
            "Test copy MAE",
            f"{ev.corrupted_metrics['mae']:,.2f}",
            delta=f"{ev.corrupted_metrics['mae'] - ev.clean_metrics['mae']:+,.2f}",
            delta_color="inverse",
        )
        if rec_cand and rec_cand["metrics"].get("mae") is not None:
            m3.metric("Suggested fix MAE", f"{rec_cand['metrics']['mae']:,.2f}")
            m4.metric("Recovery %", rec_cand["metrics"].get("recovery_display", "N/A"))
        else:
            m3.metric("Suggested fix MAE", "None")
            m4.metric("Recovery %", "N/A")


        if rec_cand:
            st.markdown(
                build_recovery_scale_html(
                    rec_cand["metrics"].get("recovery_pct"), ev.clean_metrics.get("mae"),
                    rec_cand["metrics"].get("mae"), schema.target_unit or "units",
                ),
                unsafe_allow_html=True,
            )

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
                f"<strong>Average error:</strong> Error shifted from <strong>{float(ev.clean_metrics['mae']):,.2f}</strong> "
                f"to <strong>{float(ev.corrupted_metrics['mae']):,.2f}</strong>{rep_seg} ({html.escape(schema.target_unit)}), "
                "where lower values mean smaller errors."
            )
        with m_col:
            st.plotly_chart(
                plot_metric_comparison(ev.to_dict(), target_unit=schema.target_unit, theme=theme),
                theme=None,
                width="stretch",
            )
            render_chart_oneline("Shorter bars mean smaller errors. Also check whether the option passed the safety checks.")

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
                rep_label = "Suggested fix"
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
        rep_part = f", after the fix {float(pd.to_numeric(rep_series, errors='coerce').median()):,.2f}" if rep_series is not None else ""
        render_chart_oneline(
            f"<strong>Values (<code>{html.escape(target_feat)}</code>):</strong> Original middle value {float(c_m):,.2f} vs "
            f"test copy {float(k_m):,.2f}{rep_part}. Compare the middle values before and after."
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
            f"<strong>Prediction changes:</strong> Average change from the original predictions was <strong>{drift_corr:+,.2f}</strong>{drift_rep} "
            f"{html.escape(schema.target_unit)}, where dots near the line mean little change."
        )

    render_section_title("Compare options", "check")
    cand_rows = _build_candidate_rows(ev.candidate_evaluations)
    _show_options(cand_rows)

    if ev.detector_scores.get("truth_available"):
        with st.expander("Advanced Details · Detection scores"):
            _show_details(ev.detector_scores)

    record = exp.get("saved_record")
    if record is not None:
        render_section_title("Download your saved report", "chart")
        st.write("Use CSV for a spreadsheet summary or JSON for all the settings and results. Find this test again in Experiment History.")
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
        "Filter saved tests and select one to see the result or download a report. Viewing a report leaves the file and model unchanged.",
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
    s2.metric("Repairs suggested", f"{rec_count}")
    s3.metric("Manual Review / Rejected", f"{rev_rej_count}")
    s4.metric("Best Recovery %", best_rec)
    st.write("MAE is average prediction error. Lower is better. Compare tests with the same target and units.")
    st.write(RECOVERY_GUIDE)

    scenarios = sorted({r["summary"]["scenario"] for r in runs})
    outcomes = sorted({r["summary"]["recommendation_outcome"] for r in runs})
    f1, f2 = st.columns(2)
    with f1:
        sel_scenarios = st.multiselect("Filter by Scenario", scenarios, default=scenarios, format_func=plain)
    with f2:
        sel_outcomes = st.multiselect("Filter by Outcome", outcomes, default=outcomes, format_func=plain)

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
        f"<strong>Experiment Trend Graph:</strong> Compares average error before the test, after it and after any suggested fix across <strong>{n_lbl}</strong> "
        "tests with actual answers. Lower error is better."
    )
    _show_table(pd.DataFrame(_build_history_summary_rows(filtered)), width="stretch", hide_index=True)

    st.divider()
    render_section_title("Review a saved result", "search")
    run_ids = [r["run_id"] for r in filtered]
    run_map = {r["run_id"]: r for r in filtered}
    selected_id = st.selectbox("Choose a saved experiment", run_ids,
                               format_func=lambda rid: run_label(run_map[rid], run_ids.index(rid) + 1))
    chosen = next(r for r in filtered if r["run_id"] == selected_id)

    render_saved_run_metrics(chosen)
    st.write(repair_result(chosen))
    warnings = build_manual_review_warnings_html(chosen.get("diagnosis") or {})
    if warnings:
        st.markdown(warnings, unsafe_allow_html=True)
    _show_notes((chosen.get("evaluation") or {}).get("notes", []))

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

    with st.expander("Advanced Details · Full saved report (JSON)", expanded=False):
        _show_details(chosen)


_OUTCOME_MESSAGES = {
    "recommended_recovery": ("A repair passed the checks. Compare the error before and after.", st.info),
    "no_repair_needed": ("The checks found no need for a repair.", st.info),
    "manual_review_required": ("Please review the flagged values. No automatic fix was selected.", st.warning),
    "rejected_harmful_or_no_gain": ("No safe repair was selected. Check the results below.", st.error),
    "unlabelled_diagnostics_only": ("Data checks only. Actual answers were unavailable.", st.info),
}


def _render_outcome_banner(outcome: str, recommended_candidate_id: str | None) -> None:
    msg, box_fn = _OUTCOME_MESSAGES.get(outcome, (outcome, st.info))
    box_fn(msg)


def _show_samples(frame, column):
    labels = {
        "row_index": "Row (starting at 0)",
        "clean_pred": "Original prediction",
        "corrupted_pred": "Test prediction",
        f"clean_{column}": f"{column} before",
        f"corrupted_{column}": f"{column} after",
    }
    _show_table(frame.rename(columns=labels), width="stretch", hide_index=True)


def _show_notes(notes):
    for note in notes or []:
        if note.startswith("Batch is unlabelled"):
            st.warning("Without actual answers we cannot verify a fix. Include the answer column to measure error.")
        elif "worsened MAE" in note:
            name = plain(note.split("'")[1]) if "'" in note else "This option"
            st.warning(f"{name} increased average error and was rejected. See the comparison below.")
        elif "0.0% predictive MAE change" in note:
            st.warning("The suggested fix passed the data checks but did not reduce average error.")
        else:
            st.warning(note)


def _show_findings(findings):
    st.write("Severity runs from 0 to 1. Higher scores mean a larger warning sign. The arrows compare training rows with this copy.")
    _show_table(pd.DataFrame(_build_diagnosis_rows(findings)), width="stretch", hide_index=True)
    for finding in findings:
        if finding.get("is_flagged_error") and not finding.get("requires_manual_review"):
            st.write(f"{finding['feature']} · {cause(finding)}. {evidence(finding)}")


def _show_options(rows):
    _show_table(pd.DataFrame(rows), width="stretch", hide_index=True)
    for row in rows:
        if row["Safety checks"] == "Failed":
            st.warning(f"{row['Option']} for {row['Columns']} — {row['Notes']} Check the source values before using this option.")


def _build_diagnosis_rows(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in findings:
        train_med = f.get("train_median")
        inc_med = f.get("incoming_median")

        rows.append(
            {
                "Column": f["feature"],
                "Flagged": "YES" if f.get("is_flagged_error") else "No",
                "Possible reason": cause(f),
                "Severity": round(float(f.get("severity_score", 0.0)), 3),
                "Blank % (training → copy)": f"{float(f.get('train_missing_rate', 0.0)):.1%} -> {float(f.get('incoming_missing_rate', 0.0)):.1%}",
                "Middle value (training → copy)": (
                    f"{float(train_med):,.2f} -> {float(inc_med):,.2f}"
                    if (train_med is not None and inc_med is not None)
                    else "-"
                ),
                "Outside limits or new": f"{float(f.get('schema_violation_rate', 0.0)):.1%}",
                "Evidence": evidence(f),
            }
        )
    return rows


def _build_candidate_rows(candidate_evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in candidate_evaluations:
        m = c.get("metrics", {})
        rows.append(
            {
                "Option": plain(c["candidate_id"]),
                "Columns": ", ".join(c.get("target_features") or []),
                "Status": plain(c["status"]),
                "Suggested": "Yes" if c.get("recommended") else "No",
                "Safety checks": ("Passed" if c.get("constraints_passed") else "Failed") if c.get("applied") else "Not applied",
                "Rows Modified": c.get("rows_modified"),
                "MAE": round(m["mae"], 2) if m.get("mae") is not None else None,
                "RMSE": round(m["rmse"], 2) if m.get("rmse") is not None else None,
                "R2": round(m["r2"], 4) if m.get("r2") is not None else None,
                "Recovery %": f"{m['recovery_pct']:.1f}%" if m.get("recovery_pct") is not None else "N/A",
                "Notes": ("See Diagnosis" if not c.get("applied") else "Safety checks passed" if c.get("constraints_passed")
                          else " ".join(c.get("constraint_notes", [])).replace("schema_min", "allowed minimum")
                          .replace("schema_max", "allowed maximum").replace("non-finite", "invalid")),
            }
        )
    return rows


def _build_history_summary_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in runs:
        s = r["summary"]
        rows.append(
            {
                "Experiment": len(rows) + 1,
                "Saved": readable_date(r["created_at"]),
                "Rows used": display_batch_label(r["evaluation_split"]),
                "Test": plain(s["scenario"]),
                "Column": s["target_feature"] or "None",
                "Test setting": s["severity_label"],
                "Original MAE": round(s["clean_mae"], 2) if s["clean_mae"] is not None else None,
                "Test copy MAE": round(s["corrupted_mae"], 2) if s["corrupted_mae"] is not None else None,
                "Repaired MAE": round(s["repaired_mae"], 2) if s["repaired_mae"] is not None else None,
                "Recovery %": f"{s['recovery_pct']:.1f}%" if s["recovery_pct"] is not None else "N/A",
                "Outcome": plain(s["recommendation_outcome"]),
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
        f"Loaded the saved test settings for '{ds_record['file_name']}'. "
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
        "Follow the six steps for this file. Viewing saved results leaves your model and original CSV unchanged.",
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

        render_section_title(f"Saved experiments ({len(ds_runs)})", "clock")
        if len(ds_runs) > 1:
            st.caption(
                f"Choose a test for **{record['file_name']}**. Steps 3 to 6 show its saved results."
            )
        chosen_run_id = st.selectbox(
            "Choose a test",
            run_ids,
            format_func=lambda rid: run_label(run_map[rid], run_ids.index(rid) + 1),
            key=sel_key,
        )
        chosen_run = run_map[chosen_run_id]
        st.session_state["profile_detail_run_id"] = chosen_run_id

        if len(ds_runs) > 1:
            with st.expander(f"Compare All {len(ds_runs)} Saved Experiments for {record['file_name']}", expanded=False):
                st.plotly_chart(plot_history_trends(ds_runs, theme=theme), theme=None, width="stretch")
                n_ds_lbl = sum(1 for r in ds_runs if r["summary"].get("clean_mae") is not None)
                render_chart_oneline(
                    f"<strong>Dataset MAE History Graph:</strong> Compares average error before the test, after it and after any suggested fix across <strong>{n_ds_lbl}</strong> "
                    "tests with actual answers. Lower error is better."
                )
                _show_table(pd.DataFrame(_build_history_summary_rows(ds_runs)), width="stretch", hide_index=True)
    else:
        st.session_state["profile_detail_run_id"] = None

    # Compact stage readiness strip (Steps 01-06)
    diag_status = (chosen_run.get("diagnosis") or {}).get("overall_status") if chosen_run else None
    rec_outcome = (chosen_run.get("summary") or {}).get("recommendation_outcome") if chosen_run else None
    scope = saved_recovery_scope(chosen_run or {})
    review_open = scope["review"]
    readiness_steps = [
        {"num": "01", "label": "Upload & Validation", "status": "Completed", "tone": "ok"},
        {
            "num": "02",
            "label": "Baseline Training",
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
                if diag_status in ("manual_review_required", "schema_invalid")
                else ("Completed" if chosen_run is not None else "Pending")
            ),
            "tone": (
                "warn"
                if (chosen_run is None or diag_status in ("manual_review_required", "schema_invalid"))
                else "ok"
            ),
        },
        {
            "num": "05",
            "label": "Recovery",
            "status": scope["outcome"] if chosen_run else "Pending",
            "tone": ("err" if rec_outcome == "rejected_harmful_or_no_gain" else
                     "warn" if not chosen_run or review_open else "ok"),
        },
        {
            "num": "06",
            "label": "Final Report",
            "status": "Saved · review needed" if review_open else ("Saved" if chosen_run else "Pending"),
            "tone": "ok" if chosen_run and not review_open else "warn",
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
        "We checked the column names, number of rows and answers. Your original CSV stays unchanged.",
    )
    missing_cells = int(clean_df.isna().sum().sum())
    completeness = float(1.0 - clean_df.isna().mean().mean())
    n_warnings = len(val_info.get("warnings") or [])
    render_stage_narrative(
        user_did=f"You chose <strong>{html.escape(schema.target_column)}</strong> as the number to predict.",
        system_processed="We checked for blanks and grouped the rows for learning and testing.",
        actual_result=(
            f"<strong>{len(clean_df):,} rows and {len(clean_df.columns):,} columns</strong>. "
            f"{missing_cells:,} blank cells. {completeness:.1%} of cells are filled."
        ),
        significance=("Review the warnings below, then check the model in Step 2." if n_warnings
                      else "The file is ready. Continue to Step 2."),
    )
    with st.expander("Advanced Details · Saved file"):
        _show_details({key: record.get(key) for key in (
            "dataset_id", "dataset_hash", "uploaded_at", "last_analyzed_at", "validation_summary",
            "seed", "schema", "baseline_model_hash", "baseline_model_version",
        )})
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
    # STEP 02 - Baseline Training
    # =========================================================================
    if detail_art is not None:
        render_workflow_step_header(
            "02",
            "Baseline Training",
            "Completed · Frozen",
            "ok",
            "cpu",
            "The baseline is the starting model. It stays frozen so every test uses the same model.",
        )
        tr_rows = int(detail_art.baseline_metrics["train"]["n_rows"])
        va_rows = int(detail_art.baseline_metrics["validation"]["n_rows"])
        te_rows = int(detail_art.baseline_metrics["test"]["n_rows"])
        te_mae = float(detail_art.baseline_metrics["test"]["mae"])

        render_stage_narrative(
            user_did=f"You trained a model to predict <strong>{html.escape(schema.target_column)}</strong>.",
            system_processed=(
                f"It learned patterns from <strong>{tr_rows:,}</strong> rows. Another {va_rows:,} rows helped set repair rules."
            ),
            actual_result=(
                f"Across {te_rows:,} new test rows, predictions were off by "
                f"<strong>{display_number(te_mae)} {html.escape(unit_label)}</strong> on average."
            ),
            significance="Use this starting result as a guide. In Step 3, compare the same rows before and after a change.",
        )
        _render_baseline_results_panel(art=detail_art, splits=splits, schema=schema, theme=theme)
    else:
        render_workflow_step_header(
            "02",
            "Baseline Training",
            "Pending",
            "pending",
            "cpu",
            "Train a model before testing a problem.",
        )
        rc = splits.split_metadata["row_counts"]
        render_stage_narrative(
            user_did="Your file passed the checks.",
            system_processed=f"Rows for learning — {rc['train']:,}. For checking fixes — {rc['validation']:,}. For testing — {rc['test']:,}.",
            actual_result="No matching saved model is available.",
            significance="Open Dataset & Baseline below and train a model to start a new test.",
        )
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
        st.info("Load this file and its model. In **Incident Simulator**, choose a problem and click **Run Experiment**. Only a copy will change. Use **Evaluate Repair** in **Diagnosis & Recovery** to save the results.")
    else:
        inc_cfg = chosen_run.get("incident_config") or {}
        eval_dict = chosen_run.get("evaluation") or {}
        cs = chosen_run.get("summary") or {}
        scen_raw = str(cs.get("scenario") or inc_cfg.get("scenario") or "unknown")
        t_feat = cs.get("target_feature") or inc_cfg.get("target_feature")

        batch_lbl = display_batch_label(
            chosen_run.get("evaluation_split"),
            visual_art.get("evaluation_batch_label") if visual_art else None,
        )
        n_total = int(visual_art["n_total_rows"]) if visual_art and visual_art.get("n_total_rows") is not None else int(eval_dict.get("n_rows") or 0)
        n_mutated = (
            int(visual_art["n_mutated_rows"])
            if visual_art and visual_art.get("n_mutated_rows") is not None
            else (0 if scen_raw == "clean" else (inc_cfg.get("parameters") or {}).get("n_affected"))
        )

        render_workflow_step_header(
            "03",
            "Incident Simulation",
            "Saved",
            "ok",
            "zap",
            "We tested a separate copy. Your CSV and the frozen model stayed the same.",
        )
        clean_m = eval_dict.get("clean_metrics") or {}
        corr_m = eval_dict.get("corrupted_metrics") or {}
        count = f"{n_mutated:,} of {n_total:,} rows affected." if n_mutated is not None and n_total else "Row count unavailable."
        if clean_m.get("mae") is not None and corr_m.get("mae") is not None:
            step3_result = (
                f"{count} Average error went from <strong>{display_number(clean_m['mae'])}</strong> to "
                f"<strong>{display_number(corr_m['mae'])} {html.escape(unit_label)}</strong>."
            )
        else:
            step3_result = f"{count} No error comparison was available."
        render_stage_narrative(
            user_did=html.escape(batch_lbl),
            system_processed=html.escape(experiment_change(scen_raw, t_feat, inc_cfg.get("parameters") or {})),
            actual_result=step3_result,
            significance="Check Step 4 to see what the app noticed on its own.",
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
                if len(c_arr) < n_total:
                    st.caption(f"The charts use {len(c_arr):,} saved examples from {n_total:,} rows. Error scores use the full group.")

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
                    f"<strong>Values (<code>{html.escape(p_feat)}</code>):</strong> Middle value on the copy is "
                    f"<strong>{k_med_txt}</strong> vs original <strong>{c_med_txt}</strong>. Taller bars mean more rows in that range."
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
                    f"<strong>Prediction changes:</strong> Average prediction shifted by <strong>{drift_txt} "
                    f"{html.escape(unit_label)}</strong> in the saved rows. Dots on the diagonal are unchanged."
                )

            sample_muts = visual_art.get("sample_mutated_rows") or []
            if sample_muts:
                with st.expander("See sample rows before and after"):
                    _show_samples(pd.DataFrame(sample_muts), p_feat)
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
                    f"<strong>Saved column checks (<code>{html.escape(str(t_feat or 'top feature'))}</code>):</strong> "
                    "Higher bars mean more unusual values or blanks. Only the blank rate has a training comparison."
                )
            with v2:
                st.plotly_chart(
                    plot_saved_error_impact(eval_dict, target_unit=unit_label, theme=theme),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Saved Prediction Impact Graph ({html.escape(unit_label)}):</strong> "
                    "Shorter bars mean smaller errors. Without actual answers there is no error score."
                )
            st.caption(
                "This saved test has no detailed chart samples. These charts use the saved summary."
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
            "After you run a test, the app looks for unusual values without knowing what you changed.",
        )
        st.info("Run a test in Incident Simulator. Then open Diagnosis & Recovery to see what the app found.")
    else:
        diag_dict = chosen_run.get("diagnosis") or {}
        eval_dict = chosen_run.get("evaluation") or {}
        findings = list(diag_dict.get("feature_findings") or [])
        flagged_list = list(diag_dict.get("flagged_features") or [])
        overall_diag = str(diag_dict.get("overall_status") or "unknown")
        diag_tone = "warn" if overall_diag in ("manual_review_required", "incident_detected") else ("err" if overall_diag == "schema_invalid" else "ok")
        diag_badge = "No problem detected" if overall_diag == "clean" else plain(overall_diag)

        render_workflow_step_header(
            "04",
            "Diagnosis",
            diag_badge,
            diag_tone,
            "search",
            "The checker compared the copy with training rows without knowing what you changed.",
        )
        row_anom = diag_dict.get("row_anomaly_summary") or {}
        anom_pct_txt = f"{float(row_anom['anomaly_rate']):.1%}" if row_anom.get("anomaly_rate") is not None else "N/A"
        render_stage_narrative(
            user_did="You tested a copy of the selected rows.",
            system_processed="The app looked for blanks, extreme numbers, changes in units and new categories.",
            actual_result=(
                f"Columns flagged — <strong>{html.escape(', '.join(flagged_list) or 'None')}</strong>. "
                f"Share of rows that looked unusual — <strong>{anom_pct_txt}</strong>."
            ),
            significance="Review any warnings below. Compare the suspected cause with Step 3, then check the repair results.",
        )

        status_map = {
            "clean": ("No problem detected", "mr-pill-ok"),
            "benign_drift": ("Small changes within limits", "mr-pill-info"),
            "incident_detected": ("Incident Detected", "mr-pill-warn"),
            "manual_review_required": ("Manual Review Required", "mr-pill-err"),
            "schema_invalid": ("Required data missing or invalid", "mr-pill-err"),
        }
        s_label, s_cls = status_map.get(overall_diag, (diag_badge, "mr-pill-info"))
        st.markdown(
            f'<span class="mr-status-pill {s_cls}">{html.escape(s_label)}</span>',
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
                    f"(<strong>{float(top_f['severity_score']):,.2f}</strong>, {html.escape(cause(top_f))}), "
                    "compared with training rows. Higher scores mean larger differences."
                )
        with d_right:
            if row_anom.get("anomaly_rate") is not None:
                st.plotly_chart(
                    plot_anomaly_gauge(
                        float(row_anom["anomaly_rate"]),
                        row_anom.get("train_baseline_anomaly_rate"),
                        theme=theme,
                    ),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>{anom_pct_txt}</strong> of rows looked unusual. A high share is a reason to check the rows, not proof of a mistake."
                )

        if findings:
            _show_findings(findings)
        with st.expander("Advanced Details · Diagnosis and detection scores"):
            _show_details(diag_dict)
            _show_details(eval_dict.get("detector_scores", {}))

    st.divider()

    # =========================================================================
    # STEP 05 - Recovery
    # =========================================================================
    if chosen_run is None:
        render_workflow_step_header(
            "05",
            "Recovery",
            "Pending",
            "pending",
            "shield",
            "Each possible fix is checked on a separate copy. Your original file stays unchanged.",
        )
        st.info("Click **Evaluate Repair** in Diagnosis & Recovery to check fixes and save the result.")
    else:
        ev_dict = chosen_run.get("evaluation") or {}
        cs = chosen_run.get("summary") or {}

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
            "Recovery",
            scope["outcome"],
            "warn" if review_open else outcome_tone,
            "shield",
            "The model stayed frozen. Each repair was tried on its own copy, leaving your upload unchanged.",
        )

        rec_pct_val = cs.get("recovery_pct")
        render_stage_narrative(
            user_did="You asked the app to check possible fixes.",
            system_processed="The app checked whether the values stayed within limits and whether predictions could be measured.",
            actual_result=html.escape(repair_result(chosen_run, unit_label)),
            significance="Check any warnings and compare the scores below before using a fix. Step 6 has your saved report.",
        )
        if scope["repaired"] and scope["pending"]:
            st.warning(f"Repaired on the test copy: **{', '.join(scope['repaired'])}**. "
                       f"Still needs review: **{', '.join(scope['pending'])}**. "
                       "Lower prediction error does not clear this warning.")
        else:
            _render_outcome_banner(outcome, rec_id)
        _show_notes(ev_dict.get("notes", []))
        if warnings_html:
            st.markdown(warnings_html, unsafe_allow_html=True)
        st.write(METRIC_GUIDE)

        st.markdown(build_recovery_comparison_html(ev_dict, target_unit=unit_label), unsafe_allow_html=True)

        clean_m = ev_dict.get("clean_metrics") or {}
        corr_m = ev_dict.get("corrupted_metrics") or {}
        if cs.get("has_labels") and clean_m and corr_m:
            st.markdown(
                build_recovery_scale_html(
                    rec_pct_val, clean_m.get("mae"), cs.get("repaired_mae"), unit_label,
                ),
                unsafe_allow_html=True,
            )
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
                    f"<strong>Average error:</strong> MAE moved from <strong>{float(clean_m['mae']):,.2f}</strong> to "
                    f"<strong>{float(corr_m['mae']):,.2f}</strong>{rep_s} ({html.escape(unit_label)}), where lower values mean smaller errors."
                )
            with m_col:
                st.plotly_chart(
                    plot_metric_comparison(ev_dict, target_unit=unit_label, theme=theme),
                    theme=None,
                    width="stretch",
                )
                render_chart_oneline(
                    f"<strong>Error by option:</strong> Shorter bars mean smaller mistakes "
                    f"(recommended: <code>{html.escape(plain(rec_id))}</code>) in {html.escape(unit_label)}."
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
            rep_lbl = "Suggested fix"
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
                    f"<strong>Repaired Values (<code>{html.escape(p_feat)}</code>):</strong> Compare the original, test copy and "
                    f"<code>{html.escape(rep_lbl)}</code> values. Taller bars mean more rows in that range."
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
                    "Dots close to the diagonal are close to the original predictions. Compare error scores to judge the fix.",
                )

        if cand_evals:
            render_section_title("Compare possible fixes", "check")
            _show_options(_build_candidate_rows(cand_evals))

        st.caption("The original file is unchanged. Continue to the final report to download these results.")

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
            "Your report will appear here after you evaluate repairs.",
        )
        st.info("Choose Evaluate Repair in Diagnosis & Recovery to save a report, even if no fix is recommended.")
    else:
        render_workflow_step_header(
            "06",
            "Final Experiment Report",
            "Saved · review needed" if review_open else "Saved",
            "warn" if review_open else "ok",
            "chart",
            "Review the saved result below. Download CSV for a spreadsheet summary or JSON for all settings and results.",
        )
        st.markdown(
            build_final_report_summary_html(record, detail_art, chosen_run, target_unit=unit_label),
            unsafe_allow_html=True,
        )
        _show_notes(ev_dict.get("notes", []))
        if str(chosen_run.get("evaluation_split")).startswith("uploaded_"):
            st.warning("Replay uses this dataset’s test rows. To repeat the test on the separate CSV, upload that CSV again in Incident Simulator.")
        else:
            st.caption("Replay starts a new test with the saved settings. The original report stays in Experiment History.")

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

        with st.expander("Advanced Details · Full saved report (JSON)", expanded=False):
            _show_details(chosen_run)


def _page_profile(theme: str, *, animate_library: bool = False) -> None:
    user = _current_user()
    if user is None:
        _page_home(theme)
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

    render_page_header(
        "Profile — Your saved files",
        "Select any dataset below to inspect its checks, saved baseline model, and six-step workflow.",
        "folder",
    )

    safe_name = html.escape(str(user["display_name"]))
    safe_handle = html.escape(str(user["username"]))
    safe_email = html.escape(str(user.get("email") or "Not provided"))
    joined = readable_date(user.get("created_at")).split(",")[0]
    acc_left, acc_right = st.columns([4.4, 1.0], vertical_alignment="center")
    with acc_left:
        st.markdown(
            f"""
<div class="mr-profile-head-bar" style="margin-bottom:0;">
<div class="mr-profile-ident">
<span class="mr-profile-ident-name">{safe_name} <span class="mr-mono-chip">@{safe_handle}</span></span>
<span class="mr-profile-ident-meta">Email: {safe_email} · Member since {joined}</span>
</div>
</div>
            """,
            unsafe_allow_html=True,
        )
    with acc_right:
        if st.button("Log Out", width="stretch", key="profile_logout_btn"):
            _logout_user()

    if not datasets:
        st.session_state["profile_detail_dataset_id"] = None
        st.session_state["last_profile_detail_id"] = None
        st.info(
            "Your Profile is empty right now. Check and save a CSV file on **Dataset & Baseline** and it will appear here."
        )
        st.button("Go to Dataset & Baseline", type="primary", on_click=_navigate_to, args=("Dataset & Baseline",))
        return

    detail_id = st.session_state.get("profile_detail_dataset_id")
    selected_record = (
        get_uploaded_dataset(str(detail_id), db_path=DB_PATH, user_id=uid)
        if detail_id
        else None
    )
    if detail_id and selected_record is None:
        st.session_state["profile_detail_dataset_id"] = None
        st.session_state["profile_detail_run_id"] = None
        detail_id = None

    count_label = f"{len(datasets)} dataset{'s' if len(datasets) != 1 else ''}"
    st.markdown(
        f"""
<div class="mr-ds-library-head">
<span class="mr-ds-library-title">{svg_icon("database", size=17)}<span>Dataset Library</span></span>
<span class="mr-ds-library-sub">{count_label} saved privately in your account</span>
</div>
        """,
        unsafe_allow_html=True,
    )

    for idx, ds in enumerate(datasets):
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
        raw_val_status = (ds.get("validation_summary") or {}).get("status")
        val_status = str(raw_val_status).strip() if raw_val_status else None
        ds_runs = filter_runs_for_dataset(
            ds,
            runs,
            model_hash=matching_art.model_hash if matching_art is not None else None,
            all_user_datasets=datasets,
        )
        is_selected = selected_record is not None and str(selected_record["dataset_id"]) == str(ds["dataset_id"])

        with st.container(key=f"mr_ds_entry_{ds['dataset_id']}"):
            st.markdown(
                build_profile_dataset_entry_html(
                    file_name=str(ds.get("file_name") or ""),
                    uploaded_at=ds.get("uploaded_at"),
                    validation_status=val_status,
                    has_baseline=has_baseline,
                    experiment_count=len(ds_runs),
                    is_selected=is_selected,
                    index=idx,
                    animate_enter=animate_library,
                ),
                unsafe_allow_html=True,
            )
            if st.button(ds["file_name"], key=f"profile_open_{ds['dataset_id']}", width="stretch"):
                st.session_state["profile_detail_dataset_id"] = ds["dataset_id"]
                st.session_state["profile_detail_run_id"] = None
                st.session_state["confirm_delete_profile_id"] = None
                st.rerun()

    if selected_record is None:
        st.session_state["last_profile_detail_id"] = None
        st.caption("Select any dataset above to view its validation checks, baseline performance, and six-step workflow.")
        return

    prev_detail_id = st.session_state.get("last_profile_detail_id")
    animate_detail = str(selected_record["dataset_id"]) != str(prev_detail_id or "")
    st.session_state["last_profile_detail_id"] = str(selected_record["dataset_id"])

    st.divider()
    with st.container(key=f"mr_detail_panel_{selected_record['dataset_id']}"):
        if animate_detail:
            st.markdown('<div class="mr-detail-enter-marker"></div>', unsafe_allow_html=True)
        _render_dataset_detail_page(
            selected_record,
            uid=uid,
            theme=theme,
            all_datasets=datasets,
            all_runs=runs,
        )


def main() -> None:
    mark_path = get_mark_icon_path("light")
    st.set_page_config(
        page_title="ModelReplay — Check spreadsheet predictions",
        page_icon=str(mark_path) if mark_path else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()
    _restore_persisted_session()
    theme = _active_theme()
    apply_custom_styles(theme)

    page = _render_sidebar(theme)
    prev_page = st.session_state.get("last_nav_page")
    page_changed = page != prev_page
    if page_changed:
        if prev_page == "Profile" and page != "Profile":
            st.session_state["profile_detail_dataset_id"] = None
            st.session_state["last_profile_detail_id"] = None
            st.session_state["profile_detail_run_id"] = None
            st.session_state["confirm_delete_profile_id"] = None
        st.session_state["last_nav_page"] = page

    cur_home_view = st.session_state.get("home_view", "landing")
    home_view_changed = cur_home_view != st.session_state.get("last_home_view")
    if home_view_changed:
        st.session_state["last_home_view"] = cur_home_view

    _consume_flash()
    if _current_user() is None:
        should_anim_home = page_changed or home_view_changed
        if should_anim_home:
            st.markdown('<div class="mr-page-enter-marker"></div>', unsafe_allow_html=True)
        _page_home(theme, animate_home=should_anim_home)
        if st.session_state.get("_cookie_sync_action") == ("clear", ""):
            _inject_session_cookie_sync("clear", "")
            st.session_state["_cookie_sync_action"] = None
        return

    if page_changed:
        st.markdown('<div class="mr-page-enter-marker"></div>', unsafe_allow_html=True)

    if page == "Home":
        _page_home(theme, animate_home=page_changed)
    elif page == "Dataset & Baseline":
        _page_dataset_baseline(theme)
    elif page == "Incident Simulator":
        _page_incident_simulator(theme)
    elif page == "Diagnosis & Recovery":
        _page_diagnosis_recovery(theme)
    elif page == "Experiment History":
        _page_experiment_history(theme)
    elif page == "Profile":
        _page_profile(theme, animate_library=page_changed)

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
