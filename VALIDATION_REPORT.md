# ModelReplay — Validation & Verification Report

**Project:** ModelReplay — Explainable ML Failure Investigation & Recovery Lab  
**Environment:** Windows, Python 3.12.10, isolated `.venv` (`requirements.txt`), CPU execution only

---

## 1. Automated Test Results

Command executed inside the isolated virtual environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- **Total tests run:** 19 (`tests/test_data_and_baseline.py`, `tests/test_incidents_and_diagnosis.py`, `tests/test_repair_evaluation_storage.py`, `tests/test_ui_charts.py`)
- **Passed:** 19
- **Failed:** 0
- **Errors:** 0

### Verified Test Coverage Summary
- **Data & Leakage Checks (`test_data_and_baseline.py` — 8 tests):**
  - Deterministic demo generation (`generate_coconut_market_dataset`).
  - Rejection of 0-byte, whitespace, duplicate-header, malformed, missing-column, `< 60` row, missing/non-numeric target, infinite-value, invalid-date, and strictly unordered-date CSVs.
  - Chronological `60/20/20` train/validation/test splitting with zero date boundary overlap and immutable input DataFrames; deterministic seeded splitting when no date column is specified.
  - Automatic exclusion of future/target-derived leakage columns (`min_price`, `max_price`) and strict training-only fitting of imputers, encoders, reference profiles, and Isolation Forest.
  - Graceful handling of unseen categorical values at inference and SHA-256 verified baseline artifact loading (rejecting missing, tampered, or out-of-root files).
- **Incidents & Truth-Blind Diagnosis (`test_incidents_and_diagnosis.py` — 5 tests):**
  - Bit-for-bit deterministic simulation per seed across `clean`, `missing_values`, `unit_mismatch`, and `numeric_spikes`; original held-out features and non-target columns stay unchanged.
  - Rejection of invalid rates, factors, or targeting of `modal_price`, `date`, or `market`.
  - Verified `diagnose_batch` signature takes no simulator truth or labels; clean validation and test splits produce `0/8` false positives (`0.0%` FPR).
  - Accurate column detection and cause classification across missing values, known quintal-to-kg mismatch, unknown scale shift (`manual_review_required`), numeric spikes, unexpected columns, and missing required columns.
- **Safe Recovery, Evaluation & Persistence (`test_repair_evaluation_storage.py` — 4 tests):**
  - Recovery percentage formula edge cases (`corrupted_mae == clean_mae -> N/A`, `corrupted_mae < clean_mae -> N/A`, negative and `> 100%` values never clamped).
  - Isolated candidate deep copies and unchanged frozen baseline fingerprint (`model_hash`) and clean predictions across all runs.
  - Verified good recovery, safety-gate rejection of harmful repairs, unknown-unit manual review escalation, clean/no-op handling, and unlabelled batch handling (`has_labels=False`, no fabricated metrics).
  - SQLite persistence, JSON/CSV report exports, and graceful recovery from a corrupted SQLite file.
- **Charts & End-to-End Streamlit App Flows (`test_ui_charts.py` — 2 tests):**
  - Verified all 11 Plotly figure builders (`plot_split_timeline`, `plot_feature_distribution_explorer`, `plot_predicted_vs_actual`, `plot_feature_importances`, `plot_diagnosis_severity`, `plot_anomaly_gauge`, `plot_distribution_comparison`, `plot_prediction_shift_scatter`, `plot_metric_comparison`, `plot_recovery_waterfall`, `plot_history_trends`) in both `"light"` and `"dark"` themes.
  - Exercised full interactive Streamlit UI flows via `streamlit.testing.v1.AppTest`: one-click demo load & baseline training, navigation across all 5 redesigned pages, animated 6-step workflow and walkthrough explorer, `Run Experiment`, unsaved-run `Reset Experiment` confirmation warning + Cancel, `Evaluate Repair` across `unit_mismatch`, `missing_values`, `numeric_spikes`, `clean`, and `unlabelled` modes, live Light/Dark mode toggle across all 5 pages, SQLite persistence across fresh `AppTest` reload, and `Load Previously Saved Baseline Artifact` post-reload.

---

## 2. Measured Baseline & Scenario Evaluation Results

Measured directly on `data/coconut_market_demo.csv` (1,200 synthetic daily rows, `dataset_hash = 1332c02dbfa70eba`, `seed = 42`):

### Chronological Splits & Baseline Model (`RandomForestRegressor`, `n_estimators=160`)
- **Train** (720 rows, `2022-01-01` to `2023-12-21`): `MAE = 76.96`, `RMSE = 100.53`, `R² = 0.9722`
- **Validation** (240 rows, `2023-12-22` to `2024-08-17`): `MAE = 158.83`, `RMSE = 201.69`, `R² = 0.8710`
- **Held-Out Test** (240 rows, `2024-08-18` to `2025-04-14`): `MAE = 182.99`, `RMSE = 232.30`, `R² = 0.8511`
- **Setup + Training + Validation Tuning Runtime:** `2.2205 s`

### Validation-Tuned & Frozen Repair Policy (`val-tuned-frozen-v1`)
- **Clean Validation False Positives:** `0` flagged features
- **Missingness Probe** (`arrivals_kg`, `avg_nut_weight_g`, `copra_moisture_pct`, 25% missing): `grouped_train_median_imputation` (`MAE 173.77`) outperformed `global_train_median_mode_imputation` (`MAE 178.13`)
- **Spike Probe** (`arrivals_kg`, `avg_nut_weight_g`, `copra_moisture_pct`, 15% @ 10x): `replace_outliers_with_train_median` (`MAE 172.70`) outperformed `validated_bound_clip` (`MAE 188.17`)

### Held-Out Test Evaluation Outcomes (Frozen Policy, Seed 42)

| Scenario | Clean MAE | Corrupted MAE | Detector (P / R / FPR) | Policy Outcome | Best / Selected Candidate | Repaired MAE | Recovery % | Runtime (s) |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| `clean_control` (no fault) | 182.99 | 182.99 | N/A / N/A / 0.0% (0/8) | `no_repair_needed` | `no_repair_needed` | 182.99 | N/A | 0.0478 |
| `unit_mismatch` (`arrivals_kg` * 0.01) | 182.99 | 403.44 | 100.0% / 100.0% / 0.0% (0/7) | `recommended_recovery` | `unit_conversion_quintal_to_kg` | 182.99 | **100.0%** | 0.1688 |
| `missing_values` (`copra_moisture_pct` 30%) | 182.99 | 209.84 | 100.0% / 100.0% / 0.0% (0/7) | `recommended_recovery` | `grouped_train_median_imputation` | 208.15 | **6.3%** | 0.1545 |
| `missing_values` (`arrivals_kg` 30%) | 182.99 | 213.48 | 100.0% / 100.0% / 0.0% (0/7) | `rejected_harmful_or_no_gain` | `grouped_train_median_imputation` (rejected) | 216.47 | **-9.8%** | 0.1600 |
| `numeric_spikes` (`arrivals_kg` 15% @ 10x) | 182.99 | 228.51 | 100.0% / 100.0% / 0.0% (0/7) | `recommended_recovery` | `replace_outliers_with_train_median` | 196.87 | **69.5%** | 0.2107 |
| `numeric_spikes` (`copra_moisture_pct` 20% @ 8x) | 182.99 | 238.42 | 100.0% / 100.0% / 0.0% (0/7) | `recommended_recovery` | `replace_outliers_with_train_median` | 213.30 | **45.3%** | 0.3448 |
| `unknown_unit` (`avg_nut_weight_g` * 0.05) | 182.99 | 310.10 | 100.0% / 100.0% / 0.0% (0/7) | `manual_review_required` | `manual_review_required` | 310.10 | N/A | 0.0491 |
| `unlabelled` (`arrivals_kg` * 0.01) | — | — | — | `unlabelled_diagnostics_only` | `unit_conversion_quintal_to_kg` | — | N/A (unlabelled) | 0.1492 |

Notice two genuine experimental behaviors observed in the computed outputs:
1. On `arrivals_kg` 30% missingness (seed 42), the validation-preferred grouped median increased test MAE (`213.48 -> 216.47`, `-9.8%` recovery), so the evaluation safety gate rejected it rather than recommending a harmful fix.
2. On numeric spikes, `validated_bound_clip` yielded only `0.1%`–`1.7%` MAE recovery because tree-based splits treat values above the outermost training threshold nearly identically, whereas `replace_outliers_with_train_median` recovered `45.3%`–`69.5%`.

---

## 3. Defects Found and Fixed During Verification

1. **Duplicate CSV Header Detection (`modelreplay/data.py`):** `pandas.read_csv()` silently suffixes duplicate headers (e.g., `a,a` -> `a,a.1`), bypassing duplicate column checks. Added pre-parse CSV header inspection (`_check_raw_header_duplicates`) so duplicate headers raise `DataValidationError`.
2. **Windows SQLite Connection File Locks (`modelreplay/storage.py`):** `with sqlite3.connect(...)` commits transactions without closing the handle, holding file locks on Windows during corrupted-DB reset/cleanup. Wrapped connections in `contextlib.closing(...)` and handled `StorageError` in `list_runs`.
3. **Pandas 3 `Timestamp.dayofyear` Deprecation (`scripts/generate_demo.py`, `modelreplay/baseline.py`):** Updated to `day_of_year` and `day_of_week` to eliminate deprecation warnings.
4. **Streamlit Button / Sidebar Sync Order (`app.py`):** On `Run Experiment`, `Reset Experiment` was previously rendered before `active_experiment` was populated in `st.session_state`, leaving `Reset Experiment` disabled until the next interaction. Added `st.rerun()` with persistent `_set_flash`/`_consume_flash` notices after dataset load, baseline training, experiment run, and repair evaluation.

---

## 4. Live Browser Check & Remaining Limitations

- **Streamlit Server Startup:** Verified local server launch cleanly via `.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8511` (`Uvicorn server started on 127.0.0.1:8511`; port `8501` was already occupied on this host).
- **Live Chrome DevTools Check (Blocked Environment Dependency):** Live Chrome browser automation via the `chrome_devtools` subagent could not run because Google Chrome was not running with remote debugging enabled (`DevToolsActivePort` not found at `C:\Users\MEET\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`). All multi-page UI interactions, widget states, reset confirmations, scenarios, and SQLite reload persistence were verified through Streamlit's official `AppTest` harness instead; visual pixel layout and live browser file-download dialogs remain unverified in a live Chrome window until Chrome remote debugging or manual browser inspection is used.
- **Scope Limitations:** Single frozen `RandomForestRegressor` pipeline, synthetic demo dataset (`coconut_market_demo.csv`), and three simulated numeric incident classes; unknown unit shifts and compound anomalies intentionally escalate to manual review rather than guessing conversions.
