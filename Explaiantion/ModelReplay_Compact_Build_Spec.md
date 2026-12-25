# ModelReplay — Compact Build Specification

## Mission and autonomy
Build the complete local-first ModelReplay web application: an explainable machine-learning failure investigation and recovery lab. Inspect the workspace first; preserve unrelated files. Plan, implement, test, debug and retest autonomously. Do not pause for routine reversible decisions. Respect mandatory permissions; ask only for genuine blockers or consequential actions. No purchases, external publishing, data sharing or paid APIs. Deliver actual runnable source, not a plan/mockup.

## Scope and stack
One frozen Random Forest regression model, one tabular crop-price dataset, three configurable data failures, explainable diagnosis, safe repair, comparison dashboard and local experiment history. Python, pandas, NumPy, scikit-learn, SciPy, Streamlit, Plotly, SQLite/JSON, Git. Use built-in unittest (no pytest). CPU laptop; no LLM, paid service, API keys, GPU or remote DB.

## Architecture
Clean CSV -> schema/profile -> train/validation/test split -> frozen preprocessing/model + baseline.
Held-out copy -> incident simulation -> diagnosis -> candidate repair copies -> validation with frozen model -> before/after report.
Separate simulator truth from detector input; retain ground truth only for scoring. Never alter original data, labels or model.

## Build modules
1. **Data and baseline:** Include a reproducible explicitly synthetic coconut-market price dataset generator or documented licensed dataset already available. Example: date, market, variety, grade, arrivals_kg, target modal_price. Validate CSV, types, required columns, units and ranges; reject empty/invalid files. Chronological splits for temporal data, seeded splits otherwise. Fit transformations only on training data; one-hot categorical features, impute missing values; exclude future/target-derived features (including unavailable min/max prices). Train seeded RandomForestRegressor, save trusted local pipeline/profile/metrics, freeze it. Never load user-supplied pickle/model files.
2. **Simulator:** Deep-copy held-out features; mask missing values, introduce known unit mismatch (1 quintal = 100 kg), or inject numeric spikes. Feature, rate/magnitude and random seed adjustable. Exclude label, ID and date fields. Store incident ground truth separately; never feed it to diagnosis.
3. **Diagnosis:** Validate schema, compare null rate/ranges and feature distributions with training reference using KS tests and material effect sizes. Fit Isolation Forest on clean training data as auxiliary row-anomaly signal. Rank features with clear evidence; avoid treating all drift or anomalies as errors. Unknown causes need review.
4. **Recovery:** Test imputation using training median/mode; known unit conversion only with evidence; validated outlier handling only when justified. Work on independent copies. Check domain/schema, finite predictions and impact. Tune thresholds and repair policy on validation, then evaluate frozen policy on final test; never select fixes by final test labels. Reject harmful or uncertain repairs; no automatic overwrite.
5. **Evaluation:** Compare clean, corrupted and repaired MAE/RMSE/R² on identical labelled rows with same model. Score detection precision/recall/false-positive rate against injected truth, with clear denominator and clean controls. Recovery % = (corrupted MAE - repaired MAE)/(corrupted MAE - clean MAE)*100, only if corruption worsens MAE; otherwise N/A. Report negative or failed recovery honestly. Unlabelled data gets diagnostics, not claimed accuracy.
6. **UI:** Clean white/slate/teal Streamlit app. Pages: Overview, Dataset & Baseline, Incident Simulator, Diagnosis & Recovery, Experiment History. Include demo load/CSV upload, train/load baseline, feature/scenario/severity/seed controls, Run Experiment, Evaluate Repair, reset, history and report download. Plot actual distributions and metric comparisons; show alerts, failure evidence and repair outcomes. Persist state with helpful loading, empty, success and error states. No dead buttons.
7. **Storage:** SQLite/JSON records run ID, dataset/model hash, seed, timestamp, incident config, diagnosis, repairs, metrics and runtime. Export actual reproducible JSON/CSV report.

## Build and verify
Use modular code: app.py, modelreplay/{data,baseline,incidents,diagnosis,repair,evaluation,storage}.py, sample generator, schema config, tests/, requirements.txt, README.md, .gitignore and VALIDATION_REPORT.md.

Implement in dependency order; test each stage. After implementation, install dependencies in an isolated environment, run python -m unittest discover -s tests, and launch python -m streamlit run app.py. Open the app in a browser and test every page, button, dropdown, slider, upload, validation message, chart, repair result, reset, history persistence and download. Run all three scenarios plus clean/no-op and invalid cases. Verify deterministic seeds, disjoint splits, no leakage, immutable originals, frozen model, no detector access to truth, independent repairs, formula edge cases, unknown units, absent baseline, unexpected/empty CSV and unlabelled inputs. Confirm results are computed, not fabricated; failing recovery is valid. Inspect responsive UI, console/runtime errors and actual report contents.

For every defect: diagnose, fix, rerun affected tests, then rerun the complete automated suite and browser flows. Continue until all acceptance criteria pass or a genuine blocker prevents it. Do not claim checks that were not performed.

## Final delivery
Deliver complete working project files; setup/run instructions, reproducible demo data, dependencies, architecture, documented limitations, actual evaluation results and test/verification report with pass/fail counts. No unrequested scope expansion or public deployment. Report any genuinely blocked verification explicitly.
