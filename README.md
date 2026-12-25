# ModelReplay — Explainable ML Failure Investigation & Recovery Lab

**ModelReplay** is a standalone, local-first web application built with Python, scikit-learn, SciPy, Plotly, and Streamlit. Instead of acting as a generic prediction dashboard, it lets engineers replay controlled tabular data-quality failures on held-out observations, diagnose affected columns without access to simulator ground truth, test constrained repair candidates on independent copies using a validation-tuned policy, and measure true prediction recovery on a frozen baseline Random Forest model.

## Key Features & Guardrails

- **Immutable Originals & Frozen Baseline:** Clean data, labels, and the trained `RandomForestRegressor` pipeline remain completely frozen during incident simulation and repair evaluation.
- **Leakage-Free Splitting & Preprocessing:** Chronological train/validation/test splits (60/20/20) for temporal market data, with all imputers, one-hot encoders, reference profiles, and auxiliary Isolation Forest scorers fitted strictly on training data. Future or target-derived columns (such as `min_price`, `max_price`, `next_day_price`) are excluded automatically.
- **Deterministic Incident Simulator:** Injects configurable `missing_values`, `unit_mismatch`, `numeric_spikes`, or `clean` control batches on deep copies of held-out features with a reproducible random seed. Ground truth is isolated from detection and repair.
- **Truth-Blind Explainable Diagnosis:** Combines schema/range validation, missingness shift, two-sample Kolmogorov–Smirnov statistics paired with material effect sizes (median ratio, standardized shift, Wasserstein distance, dispersion consistency), and an auxiliary Isolation Forest row-anomaly signal.
- **Validation-Frozen Safe Repair Engine:** Thresholds and preferred imputation/outlier strategies are tuned on validation data and frozen before evaluating final test runs. Candidates run on independent copies, pass schema/diversity/finite-prediction checks, and are rejected if they worsen MAE or lack verified conversion rules (unknown units trigger manual review). Unlabelled batches receive diagnostics and constraint validation only—never fabricated accuracy scores.
- **Local Persistence & Reproducible Reports:** Experiment runs are stored in SQLite (`artifacts/modelreplay.db`) with downloadable JSON and CSV reports (`artifacts/reports/`).

## Project Structure

```text
├── app.py                         # Streamlit 5-page application entry point
├── config/
│   └── schema.json                # Dataset schema, bounds, excluded columns & unit rules
├── data/
│   └── coconut_market_demo.csv    # Reproducible synthetic coconut market dataset (1,200 rows)
├── modelreplay/
│   ├── data.py                    # Ingestion, schema/CSV validation, profiling, splitting
│   ├── baseline.py                # Frozen RF pipeline, Isolation Forest & SHA-256 artifact I/O
│   ├── incidents.py               # Deterministic failure simulator & isolated ground truth
│   ├── diagnosis.py               # Truth-blind schema, KS/effect-size, and anomaly checks
│   ├── repair.py                  # Validation-tuned policy & isolated candidate repairs
│   ├── evaluation.py              # Clean/corrupted/repaired metrics, recovery % & detector scores
│   ├── storage.py                 # SQLite persistence & JSON/CSV report export
│   └── ui.py                      # White/slate/teal styling & Plotly visual builders
├── scripts/
│   └── generate_demo.py           # Deterministic synthetic dataset generator
├── tests/                         # Python unittest test suites
├── requirements.txt
├── README.md
└── VALIDATION_REPORT.md
```

## Setup & Run Instructions (Windows PowerShell / Linux / macOS)

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Regenerate the synthetic demo CSV (optional; already included)

```bash
python scripts/generate_demo.py
```

### 3. Run the automated test suite

```bash
python -m unittest discover -s tests -v
```

### 4. Launch the ModelReplay web application

```bash
python -m streamlit run app.py
```

Open the local URL displayed by Streamlit (default `http://127.0.0.1:8501`).

## Expected Workflow in the UI

1. **Overview:** Inspect the 6-stage architecture and optionally click **Load Demo & Train Baseline** for one-click setup.
2. **Dataset & Baseline:** Load the synthetic coconut market demo or upload a validated CSV, review schema profiles and chronological splits, and train/freeze (or load) the local baseline artifact.
3. **Incident Simulator:** Choose a target batch (`Held-Out Test Split`, `Validation Split`, `Unlabelled Held-Out Batch`, or uploaded unlabelled CSV), pick a failure scenario (`unit_mismatch`, `missing_values`, `numeric_spikes`, or `clean`), adjust target feature, severity, and seed, then click **Run Experiment**.
4. **Diagnosis & Recovery:** Inspect truth-blind feature rankings and evidence, click **Evaluate Repair** to test isolated candidate copies against the frozen model, review MAE/RMSE/R², Recovery %, detector precision/recall/FPR, and download JSON/CSV reports.
5. **Experiment History:** Browse persisted SQLite runs, filter by scenario or outcome, inspect saved payloads, and re-download historical reports.

## Documented Limitations

- **Synthetic Demo Data:** `data/coconut_market_demo.csv` is explicitly synthetic to ensure deterministic offline reproducibility; custom real-world CSVs can be uploaded and mapped on the Dataset & Baseline page.
- **Single-Model MVP Scope:** Evaluates one frozen `RandomForestRegressor` pipeline and three primary numeric failure classes (`missing_values`, `unit_mismatch`, `numeric_spikes`) per run.
- **Tree Boundary Sensitivity:** Because decision trees partition values monotonically past outer split thresholds, extreme-tail clipping alone may show near-zero MAE recovery on Random Forests compared with grouped training-median replacement of out-of-range spikes.
- **Heuristic Statistical Distinction:** While scale-invariant dispersion and schema unit rules distinguish known conversions (such as quintals to kg) from ordinary seasonal drift, partial or unconfigured unit errors cannot be automatically verified and are intentionally escalated for manual review.
- **Unlabelled Batches:** Without ground-truth target labels, predictive MAE/RMSE/R² and Recovery % cannot be measured and are explicitly reported as unavailable (`N/A`).
