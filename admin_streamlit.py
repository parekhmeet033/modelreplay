"""Read-only local administrator dashboard. Run through run_admin_local.py."""

import os
from pathlib import Path
import sqlite3
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

from admin_portal import COOKIE
from modelreplay.admin_reader import read_portal, read_uploaded_csv_bytes, read_uploaded_dataset
from modelreplay.data import DataValidationError
from modelreplay.storage import StorageError
from modelreplay.wording import display_number, plain, readable_date

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("MODELREPLAY_ARTIFACT_DIR") or ROOT / "artifacts").resolve()
GATEWAY = "http://127.0.0.1:8765/review/"


def _gateway(action, token):
    if not token:
        return False
    request = Request(GATEWAY + action, data=b"", method="POST",
                      headers={"Host": "localhost:8765", "X-ModelReplay-Session": token})
    try:
        with urlopen(request, timeout=2) as response:
            return response.status == 204
    except (OSError, URLError):
        return False


def _number(value):
    return display_number(value) if value is not None else "Unavailable"


def _count(value):
    return f"{int(value):,}" if value is not None else "Unavailable"


def _percent(value):
    return f"{float(value):,.1f}%" if value is not None else "Unavailable"


def _date(value):
    return readable_date(value) if value else "Not recorded"


def _back(label, target):
    if st.button(label):
        if target == "users":
            st.session_state.admin_user = None
            st.session_state.admin_dataset = None
            st.session_state.admin_run = None
        elif target == "datasets":
            st.session_state.admin_dataset = None
            st.session_state.admin_run = None
        st.rerun()


def _dashboard(data):
    st.title("Admin overview")
    st.caption("Saved account summaries, uploaded datasets, and experiment results.")
    a, b, c = st.columns(3)
    a.metric("Registered users", _count(data["total_users"]))
    b.metric("Uploaded datasets", _count(data["total_datasets"]))
    c.metric("Saved experiments", _count(data["total_experiments"]))
    st.subheader("Users")
    term = st.text_input("Search by username or user ID", placeholder="Search users").strip().casefold()
    found = [u for u in data["users"] if term in u["username"].casefold()
             or term in u["user_id"].casefold()]
    if not found:
        st.info("No users match your search." if term else "No users are registered yet.")
    for user in found:
        with st.container(border=True):
            name, counts, action = st.columns([2, 3, 1])
            name.write(f"**{user['username']}**")
            name.caption(f"User ID {user['user_id']}")
            counts.write(f"{_count(user['dataset_count'])} datasets · {_count(user['experiment_count'])} experiments")
            counts.caption(f"Registered {_date(user['created_at'])} · Last sign-in {_date(user['last_login_at'])}")
            if action.button("Open user", key=f"user_{user['user_id']}"):
                st.session_state.admin_user = user["user_id"]
                st.rerun()


def _user_page(data):
    _back("← All users", "users")
    user = data["account"]
    st.title(user["username"])
    st.caption(f"User ID {user['user_id']} · Registered {_date(user['created_at'])} · Last sign-in {_date(user['last_login_at'])}")
    st.subheader("Uploaded datasets")
    st.caption("Click a filename to download its original CSV. Select Open dataset to view the file and saved analysis here.")
    if not data["datasets"]:
        st.info("This user has not uploaded a dataset.")
    for dataset in data["datasets"]:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            try:
                csv_bytes, _ = read_uploaded_csv_bytes(
                    DATA_ROOT, user["user_id"], dataset["dataset_id"]
                )
            except (LookupError, StorageError, sqlite3.Error, OSError, ValueError):
                left.write(f"**{dataset['file_name']}**")
                left.caption("The saved CSV is unavailable for download.")
            else:
                left.download_button(
                    dataset["file_name"], data=csv_bytes,
                    file_name=Path(str(dataset["file_name"])).name,
                    mime="text/csv", type="tertiary",
                    help="Download the original uploaded CSV to this computer",
                    on_click="ignore",
                    key=f"download_user_dataset_{dataset['dataset_id']}",
                )
            left.caption(f"Uploaded {_date(dataset['uploaded_at'])} · {_count(dataset['row_count'])} rows · {_count(dataset['column_count'])} columns")
            left.write(f"Validation {plain(dataset['validation']) if dataset['validation'] else 'Pending'} · {_count(len(dataset['runs']))} saved experiments")
            if right.button("Open dataset", key=f"dataset_{dataset['dataset_id']}"):
                st.session_state.admin_dataset = dataset["dataset_id"]
                st.session_state.admin_run = None
                st.rerun()


def _stage(number, title, pending=False):
    st.subheader(f"{number}. {title}")
    if pending:
        st.info("Pending. No saved result is available for this step.")


def _dataset_page(data):
    _back("← User datasets", "datasets")
    ds = data["dataset"]
    result = data["result"]
    st.title(ds["file_name"])
    st.caption(f"Uploaded {_date(ds['uploaded_at'])} · {_count(ds['row_count'])} rows · {_count(ds['column_count'])} columns")
    with st.expander("Original uploaded CSV file", expanded=True):
        st.caption("View every row from the user's saved CSV below. This view does not change the file or run an experiment.")
        try:
            frame, csv_bytes = read_uploaded_dataset(DATA_ROOT, data["account"]["user_id"], ds["dataset_id"])
        except (LookupError, StorageError, DataValidationError, sqlite3.Error, OSError, ValueError) as exc:
            st.warning(f"The saved CSV could not be opened. {exc}")
        else:
            summary = pd.DataFrame({
                "Column": list(frame.columns),
                "Type": ["Number" if pd.api.types.is_numeric_dtype(frame[column]) else "Text"
                         for column in frame.columns],
                "Blank cells": [int(frame[column].isna().sum()) for column in frame.columns],
                "Different values": [int(frame[column].nunique(dropna=True)) for column in frame.columns],
            })
            st.write("**Column summary**")
            st.dataframe(summary, hide_index=True, width="stretch")
            st.download_button("Download original CSV", data=csv_bytes,
                               file_name=Path(str(ds["file_name"])).name, mime="text/csv",
                               on_click="ignore",
                               key=f"download_{ds['dataset_id']}")
            st.write(f"**All {_count(len(frame))} rows**")
            shown = frame.copy()
            for column in shown.columns:
                if pd.api.types.is_numeric_dtype(shown[column]):
                    integer = pd.api.types.is_integer_dtype(shown[column])
                    year = column.casefold() in ("year", "model_year", "manufacture_year")
                    shown[column] = shown[column].map(
                        lambda value: "" if pd.isna(value) else
                        str(int(value)) if integer and year else
                        format(int(value), ",") if integer else display_number(float(value)))
            st.dataframe(shown, width="stretch", height=520)
    if ds["runs"]:
        options = [r["run_id"] for r in ds["runs"]]
        current = st.session_state.get("admin_run")
        selected = st.selectbox("Saved experiment", options,
                                index=options.index(current) if current in options else 0,
                                format_func=lambda run_id: next(
                                    f"{_date(r['created_at'])} · {plain(r['scenario'])} · {r['target_feature'] or 'No affected column'}"
                                    for r in ds["runs"] if r["run_id"] == run_id))
        if selected != current:
            st.session_state.admin_run = selected
            st.rerun()
    else:
        st.info("No saved experiments are linked to this dataset.")

    with st.container(border=True):
        _stage(1, "Dataset validation", not ds["validation"])
        if ds["validation"]:
            st.write(f"**{plain(ds['validation'])}** · Number predicted {ds['target_column']}")
            st.write(f"Blank cells {_count(ds['missing'])} · Warnings {_count(ds['warnings'])}")

    with st.container(border=True):
        _stage(2, "Baseline model performance", not data["baseline"] and not ds["baseline_model_hash"])
        if data["baseline"]:
            st.caption("MAE is the average prediction error. RMSE gives larger mistakes more weight. Lower is better for both. Higher R² is better.")
            st.table([{"Group": m["group"], "Rows": _count(m["n_rows"]),
                       "MAE": _number(m["mae"]), "RMSE": _number(m["rmse"]),
                       "R²": _number(m["r2"])} for m in data["baseline"]])
        elif data["mismatch"]:
            st.warning("The saved model scores do not match this experiment.")
        elif ds["baseline_model_hash"]:
            st.warning("A model is linked, but its saved scores are unavailable.")

    with st.container(border=True):
        _stage(3, "Incident simulation", not result or not result["scenario"])
        if result and result["scenario"]:
            st.write(f"**{plain(result['scenario'])}**" + (f" in {result['target_feature']}" if result["target_feature"] else ""))
            if result["severity_label"] and result["severity_label"] != "none":
                st.write(f"Impact level {plain(result['severity_label'])}")
            st.write(f"Affected {_count(result['affected'])} of {_count(result['total'])} rows on a test copy")
            if result["has_labels"]:
                st.write(f"Average error {_number(result['clean_mae'])} before → {_number(result['corrupted_mae'])} after")
            else:
                st.info("Actual answers were unavailable, so prediction error could not be scored.")

    with st.container(border=True):
        _stage(4, "Diagnosis findings", not result or not result["diagnosis"])
        if result and result["diagnosis"]:
            st.write(f"**{plain(result['overall_diagnosis_status'])}**")
            if result["unusual"] is not None:
                st.write(f"Unusual rows {_percent(result['unusual'] * 100)}")
            if result["issues"]:
                st.warning(f"{_count(result['issues'])} column checks need review.")
            if result["findings"]:
                st.caption("Higher severity means a stronger warning. Scores range from 0 to 1.")
                st.table([{"Column": f["feature"], "Possible reason": f["reason"],
                           "Evidence": (f"{_percent(f['missing'] * 100)} blank"
                                        if f["reason"] == "Missing values" and f["missing"] is not None else
                                        f"{_percent(f['schema_violation_rate'] * 100)} new values"
                                        if f["reason"] == "New categories" and f["schema_violation_rate"] is not None else "—"),
                           "Severity": _number(f["severity"]),
                           "Manual review": "Required" if f["review"] else "No"}
                          for f in result["findings"]])
            else:
                st.write("No flagged columns were recorded.")

    with st.container(border=True):
        _stage(5, "Recovery evaluation", not result or not result["evaluation"])
        if result and result["evaluation"]:
            st.write(f"**{result['outcome']}**")
            a, b, c, d = st.columns(4)
            a.metric("Original error", _number(result["clean_mae"]))
            b.metric("Test copy error", _number(result["corrupted_mae"]))
            c.metric("After suggested fix", _number(result["repaired_mae"]))
            d.metric("Error recovery", _percent(result["recovery_pct"]))
            st.caption("Recovery measures how much extra error the fix removed. Above 100% means error fell below its original level. It is not model accuracy.")
            if result["options"]:
                st.table([{"Repair": plain(o["strategy"]), "Columns": ", ".join(o["columns"]) or "—",
                           "Rows changed": _count(o["changed"]), "Result": plain(o["status"]),
                           "Average error": _number(o["mae"]) if o["applied"] else "—",
                           "Recovery": _percent(o["recovery"])}
                          for o in result["options"]])

    with st.container(border=True):
        _stage(6, "Final experiment summary", not result or not result["recommendation_outcome"])
        if result and result["recommendation_outcome"]:
            st.write(f"**{result['outcome']}** · {_date(result['created_at'])}")
            st.write(f"Scenario {plain(result['scenario'])}" + (f" in {result['target_feature']}" if result["target_feature"] else ""))
            if result["repaired"]:
                st.write(f"Repaired on the test copy {', '.join(result['repaired'])}")
            if result["corrupted_mae"] is not None and result["repaired_mae"] is not None:
                direction = ("fell" if result["repaired_mae"] < result["corrupted_mae"] else
                             "rose" if result["repaired_mae"] > result["corrupted_mae"] else "did not change")
                st.write(f"Average error {direction} from {_number(result['corrupted_mae'])} to {_number(result['repaired_mae'])}.")
            if result["pending"]:
                st.warning(f"Still needs review {', '.join(result['pending'])}")
            elif result["review"]:
                st.warning("Review the diagnosis warnings before relying on this result.")
            with st.expander("Advanced details"):
                st.write(f"Run reference {result['run_id']}")


def main():
    st.set_page_config(page_title="ModelReplay Admin Portal", page_icon="📊", layout="wide")
    token = st.context.cookies.get(COOKIE, "")
    if not _gateway("check", token):
        st.title("Private Admin Portal")
        st.info("Start this local portal with the separate Admin Portal launcher. This page is unavailable without a valid local session.")
        st.stop()
    title, logout = st.columns([5, 1])
    title.write("### ModelReplay Admin Portal")
    logout.write("Read only")
    if logout.button("Sign out"):
        _gateway("logout", token)
        st.session_state.clear()
        st.rerun()
    st.caption("This portal records account registration and last sign-in times. Administrators can review saved file details, original uploaded rows, and experiment summaries.")
    user = st.session_state.get("admin_user")
    dataset = st.session_state.get("admin_dataset")
    run = st.session_state.get("admin_run")
    try:
        data = read_portal(DATA_ROOT, user, dataset, run)
    except LookupError:
        st.session_state.admin_dataset = None
        st.session_state.admin_run = None
        st.warning("That selection is no longer available. Return to the user list.")
        st.stop()
    except (sqlite3.Error, OSError, ValueError, TypeError):
        st.error("Saved summaries are unavailable. Check the local data folder and try again.")
        st.stop()
    if dataset:
        _dataset_page(data)
    elif user:
        _user_page(data)
    else:
        _dashboard(data)


if __name__ == "__main__":
    main()
