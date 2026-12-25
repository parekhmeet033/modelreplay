**Proposed project:** ModelReplay — Explainable Machine Learning Failure Investigation & Recovery Lab

**Domain:** Applied ML · Data Engineering · MLOps

**Project type:** Standalone, local-first web application | **Prepared by:** Meet Parekh

# 1. Executive summary

ModelReplay is a proposed machine learning reliability platform that simulates realistic data-quality incidents, investigates their impact on a trained model, tests candidate repairs, and produces an evidence-based recovery report. Unlike a traditional prediction dashboard, its primary purpose is to understand why predictions fail and show whether a correction genuinely improves reliability. The initial version will run locally using open-source Python libraries without paid API dependencies.

# 2. Problem statement

A model that performs well during development can become unreliable when incoming data changes. Missing values, inconsistent measurement units, extreme values and changing distributions may alter predictions without an obvious system error. Manual debugging is time-consuming, and blindly correcting data can introduce new errors. ModelReplay provides a controlled environment for investigating these issues and comparing corrective actions before they are applied.

# 3. Objectives

- Establish a reproducible baseline model and record its predictive performance.

- Simulate realistic data failures at configurable severity levels without modifying original data.

- Detect affected columns and diagnose likely causes using statistical and ML-based checks.

- Test candidate repairs in an isolated copy of the dataset and reject repairs that fail validation.

- Measure the effects on prediction performance and generate an interpretable recovery report.

# 4. Proposed use case

A coconut-market price prediction model uses historical market information, variety, grade and input quantities. A new data batch accidentally delivers arrival quantities in quintals instead of kilograms. The input distribution shifts, causing unreliable price predictions. ModelReplay compares this batch against the expected feature profile, flags the affected column and tests a known unit-conversion correction. A labelled test batch allows it to measure whether the correction improves predictions. If the expected units are not known or the evidence is insufficient, the system reports uncertainty instead of automatically applying a correction.

The first prototype will use a public or synthetic tabular dataset. It will not depend on live company data or access a production system.

# 5. Technical architecture

```mermaid
flowchart TD
 A[Clean training data] --> B[Preprocessing and baseline model]
 B --> C[Baseline profile and metrics]
 D[Labelled held-out evaluation data] --> E[Create incident copy]
 E --> F[Detection and diagnosis]
 C --> F
 F --> G[Candidate repairs on separate copies]
 G --> H[Frozen model and validation checks]
 H --> I{Evidence of safe recovery?}
 I -->|Yes| J[Recommend repair]
 I -->|No| K[Flag for manual review]
 J --> L[Metrics dashboard and report]
 K --> L
```

# 6. Functional modules

**Data ingestion and profiling:** Load CSV data, infer feature types, record missingness and distributions, and preserve an immutable copy and dataset version.

**Baseline model:** Build a preprocessing pipeline and train a Random Forest regressor. Use chronological splits for market-price data; fit preprocessing only on training data. Save the model and baseline MAE, RMSE and R². Exclude unavailable-at-prediction-time features to prevent leakage.

**Incident simulator:** Generate controlled missing values, unit conversion errors and unusual numerical spikes on evaluation copies. Store scenario, severity, seed and affected columns as ground truth for scoring. The detector must not read the simulator's ground-truth metadata.

**Detection and diagnosis:** Check schema, null rate and valid ranges; compare incoming distributions with the baseline using statistics such as the Kolmogorov–Smirnov test for continuous features. Use Isolation Forest as an additional anomaly signal. Rank suspected features and show the supporting evidence, distinguishing a data error from a legitimate distribution change where possible.

**Recovery engine:** Try constrained repair candidates, including training-derived median/mode imputation, explicitly defined unit conversion and validated outlier handling. Never overwrite original data. Compare candidate changes with domain constraints; do not assume every outlier is wrong.

**Evaluation and reporting:** Record the original, corrupted and repaired prediction metrics using the same labelled evaluation observations. Display before/after charts, detected features, candidate fixes and their validation results. Real-world batches without labels receive data-quality diagnostics only; actual prediction accuracy cannot be measured until true outcomes arrive.

# 7. Technology stack

| Component | Technology |
| - | - |
| Programming | Python |
| Data processing | pandas, NumPy |
| ML and evaluation | scikit-learn |
| Statistical tests | SciPy |
| Visualization and UI | Plotly, Streamlit |
| Experiment metadata | SQLite, JSON |
| Version control and testing | Git, GitHub, pytest |

**Deployment approach:** Start on a CPU-based laptop using small datasets. No external LLM, paid API, GPU or subscription is required for the MVP. Optional cloud hosting is a later decision.

# 8. Evaluation strategy

The system will be tested on clean, intentionally corrupted and repaired versions of identical held-out observations. Choose thresholds and repair rules on a validation set before final testing. Freeze the baseline model for comparisons.

| Measure | Purpose |
| - | - |
| MAE / RMSE | Compare original, corrupted and repaired predictions; lower is better. |
| Detection precision / recall | Measure how accurately known injected failures are identified. |
| False-positive rate | Test whether clean batches are incorrectly flagged. |
| Recovery percentage | Calculate the fraction of error increase reversed by the proposed repair (when corruption worsens the metric). |
| Processing time | Check feasibility on an ordinary laptop. |

Results are measured after development; the proposal does not claim a target accuracy or guaranteed recovery. A failed or harmful repair is a valid experimental outcome and must be reported.

# 9. Development roadmap (proposed six-week MVP)

| Week | Milestone | Deliverable |
| - | - | - |
| 1 | Dataset and baseline | Reproducible preprocessing, model and baseline metrics |
| 2 | Incident simulator | Three failure scenarios with configurable severity |
| 3 | Detection and diagnosis | Column-level alerts, evidence and clean-data checks |
| 4 | Repair experiments | Isolated candidates, recovery validation and uncertainty handling |
| 5 | Dashboard | Interactive scenario selector and before/after charts |
| 6 | Testing and documentation | Reproducible results, README, demo and technical report |

The six-week schedule is an estimate, not a fixed commitment. Begin with one numeric prediction model and three data problems before adding new datasets or models.

# 10. Expected deliverables

- Working local web application and reproducible Python code.

- Dataset profile, failure simulator and versioned experiment records.

- Anomaly detection and diagnosis engine with documented limitations.

- Repair evaluation dashboard with before/after metrics.

- A technical README, architecture diagram, automated tests and demonstration video or screenshots.

# 11. Differentiation and scope

Data-quality monitoring, automated cleaning and ML robustness research already exist. ModelReplay's proposed differentiation is an understandable, reproducible **failure-replay workflow** that connects a specific incident to model-performance degradation and compares corrective actions in a local sandbox. It makes a practical model-reliability demonstration rather than claiming a globally novel invention.

Future extensions may include classification models, concept drift, recurring data validation, additional datasets, experiment tracking and safe human-approved repair recommendations. These are outside the first MVP.

# 12. Career and learning value

The project demonstrates applied ML beyond model training: statistical reasoning, data pipelines, model validation, anomaly detection, reproducibility, software testing and clear reporting. It is relevant to ML engineering, data science, MLOps and data engineering roles.

# References for further research

- [Stress-Testing ML Pipelines with Adversarial Data Corruption](https://arxiv.org/abs/2506.01230): structured corruption and robustness testing.

- [From Data Imputation to Data Cleaning — Automated Cleaning of Tabular Data Improves Downstream Predictive Performance](https://proceedings.mlr.press/v238/jager24a.html): evaluating data cleaning in downstream ML.

These sources establish related work; ModelReplay is proposed as an independent student implementation.
