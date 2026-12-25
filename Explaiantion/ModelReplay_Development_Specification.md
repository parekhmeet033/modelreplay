# ModelReplay — Autonomous Development Specification
Prepared for Meet Parekh | Project name: ModelReplay

## 1. Instructions for the implementing AI
Read this entire specification before writing code. Act as a responsible full-stack Python and applied machine-learning engineer. Inspect the existing project workspace first. If it is empty, create a clean project; if it already contains work, preserve useful files and make compatible changes. Do not replace unrelated files or delete user data. Implement the complete MVP, not a mockup or a partial demo. Make reasonable reversible technical decisions independently. Continue through planning, coding, running, checking, debugging, and retesting without stopping for routine questions. Ask only if a genuinely blocking prerequisite, consequential decision, required authorization or safety boundary cannot be resolved. Respect system permissions and any required approval prompts; do not bypass them. Do not purchase services, publish publicly, transmit private data or deploy to external infrastructure without separate authorization.

Start with a brief implementation plan, then execute it. After every milestone run relevant tests. After all features work, start the web application, open it in a browser, exercise every interactive control, inspect outputs and error states, fix every identified defect, and repeat tests. Do not declare success unless the acceptance criteria have been verified; clearly identify any remaining limitation or unverified check. Deliver the actual complete project files, instructions, and a truthful verification report.

## 2. Objective and scope
ModelReplay is a local-first, explainable machine learning failure investigation and recovery lab. A regression model can become unreliable when input data changes. The application establishes a clean performance baseline, creates realistic failures in held-out tabular data, diagnoses the affected features, evaluates safe candidate corrections, and produces an understandable recovery report. It is NOT a chatbot or a general-purpose AutoML platform.

MVP scope: one dataset, one Random Forest regression prediction model, three configurable data failure types (missing values, incorrect units, numerical spikes), statistical diagnosis, optional Isolation Forest anomaly signal, isolated repair experiments, visual comparison and local experiment history. No external LLM, paid API, GPU, API key, subscription, or remote database. Run on an ordinary CPU laptop. Real data error detection is uncertain: prefer explicit review over unsupported repair recommendations.

## 3. Technology stack
- Python 3; pandas, NumPy for data.
- scikit-learn for ColumnTransformer, Pipeline, RandomForestRegressor, IsolationForest and metrics.
- SciPy for statistical distribution checks.
- Streamlit for the local interface; Plotly for interactive charts.
- SQLite and JSON for experiment metadata; joblib for a trusted locally generated frozen model.
- Git and GitHub for version control. Do not require pytest; use Python's built-in unittest for automated tests.
- Use compatible versions, document dependencies in requirements.txt, and use a virtual environment. No paid dependency.

## 4. Data and training
Use a small public, licensed tabular crop-price dataset if already available in the workspace (document provenance and license). Otherwise include a reproducible, clearly labelled synthetic coconut market-price dataset generator. No internet dependency is necessary for the demo. Example fields: date, market, variety, grade, arrivals_kg, and target modal_price. Choose available-at-prediction-time feature columns; do not use target-derived or future minimum/maximum prices. Date may be used to derive past-known calendar features. Include a schema manifest with types, units, permissible ranges and required fields.

Validate CSV headers, types, finite values, target availability, row count and date ordering. Reject unreadable/empty files with a helpful message. Use chronological train/validation/test for temporal datasets; retain the original dataset unchanged. For non-temporal synthetic data use a deterministic split with a fixed random seed. Example ratio 60/20/20; verify enough rows in each. Fit preprocessors only on training features; use appropriate imputation and one-hot encoding with unknown-category handling. Train one RandomForestRegressor with a fixed random_state and reasonable CPU settings. Save the fitted pipeline, feature profile, split metadata, and clean evaluation metrics. Freeze it: never retrain during incident or repair runs. Keep clean held-out input and labels separate and unchanged.

## 5. Architecture and data flow
Clean CSV -> validate/profile -> chronological split -> fit baseline pipeline -> freeze model + reference profile.
Held-out input copy -> configurable incident simulator -> diagnosis (schema, missingness, ranges, distributions, anomalies) -> isolated candidates -> frozen model inference + validation -> report.
Keep simulator truth (fault type, row IDs, affected columns, severity, seeds) separate from detection inputs. Ground truth is for scoring, not identifying faults. Retain run IDs, dataset hash, seed, model version, timestamp and metric values. All computations must be traceable and repeatable.

## 6. Functional modules
### A. Dataset and baseline
- Demo dataset generation, optional CSV upload with target and date mapping if reasonable within scope.
- Show dataset preview, feature list, missingness, data types, distribution summaries and baseline metrics.
- Train or load the locally generated baseline; disable experiments until it is ready. Show clear status and handle errors gracefully.

### B. Incident simulator
- Use deep copies and select eligible numeric features; exclude target, identifiers and immutable date fields.
- Missing values: mask a configurable proportion of rows (e.g., 5–40%).
- Unit mismatch: multiply or divide an eligible numeric feature by a known factor (for example kg vs quintal: 1 quintal = 100 kg), using explicit schema rules. Record affected rows only in ground truth.
- Spikes: inject deterministic extreme values at configurable rate and magnitude.
- Provide scenario selector, eligible feature selector, severity controls, seed, and Run Experiment button. Show clean and corrupted feature distributions. Validate parameter ranges and no-op scenarios; never mutate clean data or labels.

### C. Detection and explainable diagnosis
- Schema/type/required-field checks, null-rate comparison, valid-range violations, and distribution shifts against training reference.
- Two-sample Kolmogorov–Smirnov test on eligible continuous features; inspect material effect size and missingness; don't equate a p-value with proof of error.
- Isolation Forest trained only on clean training features, used as an auxiliary row-level anomaly flag. Do not describe it as the prediction model or definitive root-cause detector.
- Rank likely affected features with evidence and severity; examples: missingness increased, shift in median/range, unusually many extreme values.
- Detector must not receive simulator configuration, labels, affected columns or ground-truth row flags. Distinguish likely unit error from ordinary drift; if evidence is insufficient, state uncertainty.

### D. Safe recovery engine
- Propose training-derived median/mode imputation for missing values, explicitly configured reversible unit conversion for known unit errors, and validated outlier handling (e.g., training-derived bounds or clipping only when semantically justified).
- Generate separate candidate copies, never modify original input. Apply only transformations backed by schema or justified evidence. Don't silently treat every outlier as invalid; unknown units require manual review.
- Freeze thresholds/rules on validation data before final evaluation. Do not pick an optimal repair by looking at final test labels. The final test is used for honest reporting of the selected policy.
- Use domain checks, schema and finite predictions; recommend only candidates that pass constraints and have sufficient supporting evidence. When labelled evaluation is available, report actual change; if a fix worsens performance, record failure and do not recommend it for application. For unlabelled live-style batches, show diagnostics and candidate validity only, no claimed accuracy recovery.
- In the MVP all repairs are experiments or recommendations, not automatic destructive overwrites.

### E. Evaluation and reporting
- Use identical held-out observations/labels and the same frozen model for clean, corrupted and repaired evaluation.
- MAE, RMSE (lower better) and R-squared (higher better), using consistent target units. Handle undefined metrics honestly.
- Report detector precision, recall, and false-positive rate against known injected faults with explicit row- or column-level denominator. Include clean/no-fault controls.
- Recovery percentage = (corrupted MAE - repaired MAE) / (corrupted MAE - clean MAE) * 100 only when corrupted MAE > clean MAE. Otherwise show N/A; allow negative and >100% when supported, do not clamp or fabricate results. A failure to improve is a valid outcome.
- Show original/corrupted/repaired metric cards, side-by-side feature distribution plots, detected feature evidence, repair outcomes, and run duration. Log actual results, not invented demo scores. Offer Download Report (CSV or JSON) with run configuration and results.

### F. User interface
Create a clean responsive Streamlit application with a neutral white/slate/teal palette and clear readable labels. Suggested navigation: Overview, Dataset & Baseline, Incident Simulator, Diagnosis & Recovery, Experiment History. Keep the UI minimal and functional. Help text explains model, severity, metrics and why repairs may fail. Use session state to preserve the active run when users navigate; avoid duplicate runs on rerender. Add empty/loading/success/error states. User actions include loading demo data, upload validation, Train Baseline, scenario/feature/seed/severity selections, Run Experiment, Evaluate Repair, Reset Experiment (confirm only if discarding unsaved run), View History and Download Report. Do not add decorative dead buttons or navigation placeholders.

### G. Local persistence
SQLite records run ID, created timestamp, dataset/model fingerprints, scenario metadata, detection summaries, candidate outcomes, and metrics. JSON export stores reproducible metadata. Store local artifacts under a dedicated generated directory excluded from Git where appropriate. Never expose secrets or personal records. Do not load arbitrary user-provided pickles or joblib artifacts. Handle missing/corrupted database and absent model gracefully.

## 7. Suggested repository structure
- app.py — Streamlit entry point
- modelreplay/data.py — ingestion, schema, profiling and splitting
- modelreplay/baseline.py — pipeline fit/predict/save
- modelreplay/incidents.py — deterministic corruption and ground truth
- modelreplay/diagnosis.py — diagnostic checks and evidence
- modelreplay/repair.py — repair candidates and validity policy
- modelreplay/evaluation.py — metrics and recovery calculations
- modelreplay/storage.py — experiment database and export
- modelreplay/ui.py — UI helpers, charts and state if needed
- data/ or scripts/generate_demo.py — documented demo dataset
- config/schema.json — schema and units
- tests/ — unittest suites
- requirements.txt, .gitignore, README.md, VALIDATION_REPORT.md
Adjust filenames only when necessary; keep modules small, typed where helpful, readable and independently testable.

## 8. Autonomous implementation sequence
1. Inspect workspace and runtime; create scoped repository and dependency file. Verify imports.
2. Build deterministic sample CSV and schema; validate and profile it. Implement split, baseline pipeline, and model serialization with leakage checks.
3. Implement three simulators, including boundary conditions and reproducibility.
4. Implement diagnosis and candidate rules. Ensure detector does not access simulation ground truth. Keep data copies immutable.
5. Implement evaluation, storage and exports; validate formulas and edge cases with actual computed metrics.
6. Implement all Streamlit pages, controls, state and charts. Connect to real module outputs.
7. Run automated tests. Resolve errors, warnings that indicate real problems, and broken interactions.
8. Launch the app locally and review it in the browser. Exercise each major workflow and every visible control, using both valid data and intentionally invalid input.
9. Fix every reproducible issue; run the complete tests and all affected browser flows again. Repeat until acceptance criteria pass.
10. Produce clean final files with README setup/run commands, architecture, methods, limitations, and actual verification evidence. Do not stop at a plan.

## 9. Acceptance criteria and required end-to-end tests
Use unittest and a browser automation tool or manual browser interaction if available. Record the precise commands and results. Do not claim browser checks that were not performed.
- Fresh install in an isolated environment: dependencies import; app starts without crash.
- Demo dataset loads, preview/profile renders, model trains and saves; invalid/empty CSV displays clear errors.
- Training/validation/test are disjoint; no leakage from labels, future features or fitting preprocessing on held-out data.
- Same seed yields identical splits and incidents; each of three simulators changes intended feature only, leaves target and original unchanged.
- Every incident's diagnosis renders real evidence, no simulator-truth leakage. Clean-control batch false positives measured.
- Evaluate recovery for each scenario: candidates are independent copies; original untouched; frozen model identical across all runs; metrics correct. Verify good, bad, unknown-unit and no-improvement outcomes; unlabelled batch must not claim accuracy.
- Test nulls, unexpected columns, invalid severity, missing required columns, unseen categories, zero denominator, absent baseline, and repeated runs.
- Browser: click each sidebar page and visible control; change dropdowns/sliders/seed, run each failure type, inspect plots and tables, evaluate repair, check history, reload/reopen and confirm persistence, download report and inspect its contents, reset and rerun. Check responsive sizing, legibility, no clipping, no placeholder controls, useful errors and consistent state.
- Confirm no external API calls or credentials needed. Check no sensitive data committed; no unnecessary binaries/dependencies.
- Run all automated tests again after fixes. Re-run the app and repeat impacted and full happy-path checks. If any required check cannot be executed, state exactly why; don't claim passed. Never fabricate metrics or screenshots.

## 10. Final delivery
Deliver the actual complete runnable project directory and README, not just code excerpts. Include demo dataset or generator; documented run commands (e.g. python -m venv .venv, activate, pip install -r requirements.txt, python -m unittest discover -s tests, python -m streamlit run app.py). Include model, dataset, scenario and report setup steps, and expected UI flow. Provide a short validation report with test counts and pass/fail, fixes made, actual measured metrics per scenario, browser checks and any limitations. If useful, provide a local screenshot or demo instructions. Do not silently expand scope to other model types, paid services, cloud deployment or public sharing. Stop only when the specified deliverable is complete or a genuine permission/environment blocker prevents completion, then explain that blocker and the remaining required work.

Reference: [ModelReplay technical proposal](https://chatgpt.com/space/page_2f4b8ebdf564819184a52936cf6e727b). Project name is ModelReplay. The classroom presentation is separate; this document governs implementation.
