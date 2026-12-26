"""Tests for UI chart builders, light/dark themes, and end-to-end Streamlit AppTest workflows."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from modelreplay.baseline import predict_with_frozen_model, train_baseline_model
from modelreplay.data import DEFAULT_SCHEMA_PATH, load_schema, split_dataset
from modelreplay.diagnosis import diagnose_batch
from modelreplay.evaluation import evaluate_experiment
from modelreplay.incidents import simulate_incident
from modelreplay.repair import generate_and_check_repairs, tune_repair_policy_on_validation
from modelreplay.storage import build_run_record, list_runs
from modelreplay.ui import (
    build_baseline_chart_note_html,
    build_baseline_metrics_html,
    build_dataset_split_summary_html,
    build_final_report_summary_html,
    build_frozen_baseline_banner_html,
    build_generalization_analysis_html,
    build_recovery_comparison_html,
    build_recovery_explanation_html,
    build_residual_analysis_note_html,
    build_saved_run_metrics_html,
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
    plot_split_timeline,
    summarize_dataset_split,
    summarize_feature_importance_insights,
    summarize_generalization_analysis,
    summarize_predicted_vs_actual_insights,
    summarize_residual_error_insights,
)
from scripts.generate_demo import generate_coconut_market_dataset


APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _register_and_login(
    at: AppTest,
    *,
    username: str = "alice",
    display_name: str = "Alice",
    password: str = "secret123",
    email: str = "alice@example.com",
) -> None:
    at.text_input(key="reg_display_name").set_value(display_name)
    at.text_input(key="reg_username").set_value(username)
    at.text_input(key="reg_email").set_value(email)
    at.text_input(key="reg_password").set_value(password)
    at.text_input(key="reg_password_confirm").set_value(password)
    next(b for b in at.button if b.label == "Create Account & Enter Lab").click().run()


def _login_user(at: AppTest, *, username: str = "alice", password: str = "secret123") -> None:
    at.text_input(key="login_username").set_value(username)
    at.text_input(key="login_password").set_value(password)
    next(b for b in at.button if b.label == "Log In & Enter Lab").click().run()


class TestUiChartsAndApp(unittest.TestCase):
    def test_plotly_chart_builders_return_valid_figures_in_light_and_dark_themes(self) -> None:
        schema = load_schema(DEFAULT_SCHEMA_PATH)
        df = generate_coconut_market_dataset(n_rows=180, seed=42)
        splits = split_dataset(df, schema, seed=42)
        art = train_baseline_model(splits, schema, seed=42, n_estimators=40)
        policy = tune_repair_policy_on_validation(splits.X_val, splits.y_val, art, seed=42)

        inc = simulate_incident(
            splits.X_test, schema, scenario="unit_mismatch", feature="arrivals_kg", unit_factor=0.01, seed=42
        )
        diag = diagnose_batch(inc.corrupted_X, art, thresholds=policy.diagnosis_thresholds)
        cands = generate_and_check_repairs(inc.corrupted_X, diag, art, policy=policy)
        ev = evaluate_experiment(
            art, splits.X_test, inc.corrupted_X, diag, cands, y_true=splits.y_test, truth=inc.truth
        )

        clean_preds = predict_with_frozen_model(art, splits.X_test)
        corr_preds = predict_with_frozen_model(art, inc.corrupted_X)
        rep_preds = predict_with_frozen_model(art, cands[0].repaired_X)
        record = build_run_record(
            dataset_hash=splits.split_metadata["dataset_hash"],
            model_hash=art.model_hash,
            model_version=art.model_version,
            evaluation_split="test",
            seed=42,
            incident_config={"scenario": "unit_mismatch", "target_feature": "arrivals_kg", "severity_label": "0.01x"},
            diagnosis_dict=diag.to_dict(),
            policy_dict=policy.to_dict(),
            evaluation_dict=ev.to_dict(),
        )

        for theme in ("light", "dark"):
            self.assertGreater(len(plot_split_timeline(splits.split_metadata, theme=theme).data), 0)
            self.assertGreater(len(plot_feature_distribution_explorer(df, "arrivals_kg", "kg", theme=theme).data), 0)
            self.assertGreater(len(plot_predicted_vs_actual(splits.y_test, clean_preds, theme=theme).data), 0)
            self.assertGreater(len(plot_feature_importances(art.feature_importances, theme=theme).data), 0)
            self.assertGreater(len(plot_diagnosis_severity([f.to_dict() for f in diag.feature_findings], theme=theme).data), 0)
            self.assertGreater(len(plot_anomaly_gauge(0.12, 0.03, theme=theme).data), 0)
            self.assertGreaterEqual(
                len(
                    plot_distribution_comparison(
                        splits.X_test["arrivals_kg"],
                        inc.corrupted_X["arrivals_kg"],
                        feature_name="arrivals_kg",
                        unit="kg",
                        repaired_series=cands[0].repaired_X["arrivals_kg"],
                        theme=theme,
                    ).data
                ),
                4,
            )
            self.assertGreater(len(plot_prediction_shift_scatter(clean_preds, corr_preds, rep_preds, theme=theme).data), 0)
            self.assertEqual(len(plot_metric_comparison(ev.to_dict(), target_unit=schema.target_unit, theme=theme).data), 2)
            self.assertGreater(
                len(plot_recovery_waterfall(ev.clean_metrics["mae"], ev.corrupted_metrics["mae"], 180.0, "unit", theme=theme).data),
                0,
            )
            self.assertGreater(len(plot_history_trends([record], theme=theme).data), 0)

    def test_streamlit_end_to_end_pages_scenarios_reset_themes_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(any("--mr-bg: #F6F8F9;" in m.value for m in at.markdown))

                # 1. Unauthenticated Home page: shows website info + login gate, hides gated sidebar pages
                self.assertIsNone(at.session_state["auth_user"])
                self.assertEqual(len(at.sidebar.radio), 0)
                self.assertTrue(any("ModelReplay" in m.value for m in at.markdown))
                self.assertTrue(any("Types of Data Mistakes" in m.value or "Sign In" in m.value for m in at.markdown))

                # Invalid login shows friendly error without granting access
                _login_user(at, username="alice", password="wrong")
                self.assertIsNone(at.session_state["auth_user"])
                self.assertGreater(len(at.error), 0)

                # Create account & log in to enter the lab
                _register_and_login(at, username="alice", display_name="Alice", password="secret123")
                self.assertFalse(at.exception)
                self.assertIsNotNone(at.session_state["auth_user"])
                self.assertEqual(at.sidebar.radio[0].value, "Dataset & Baseline")

                # 2. Dataset & Baseline: only uploaded CSV flow is shown (no synthetic demo button/radio)
                self.assertEqual(len(at.main.radio), 0)
                self.assertFalse(any("Synthetic" in b.label or "Demo" in b.label for b in at.button))
                csv_bytes = generate_coconut_market_dataset(n_rows=1200, seed=42).to_csv(index=False).encode("utf-8")
                at.file_uploader[0].upload("uploaded_market.csv", csv_bytes, "text/csv").run()
                self.assertFalse(at.exception)
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["dataset_source_label"], "Uploaded CSV (uploaded_market.csv)")
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                self.assertFalse(at.exception)
                self.assertIsNotNone(at.session_state["baseline_artifact"])
                self.assertTrue(any("Frozen Model Fingerprint" in m.value for m in at.markdown))

                # 3. Incident Simulator: run unit_mismatch + verify unsaved Reset confirmation
                at.sidebar.radio[0].set_value("Incident Simulator").run()
                self.assertFalse(at.exception)
                next(b for b in at.button if b.label == "Run Experiment").click().run()
                self.assertFalse(at.exception)
                self.assertIsNotNone(at.session_state["active_experiment"])
                self.assertFalse(at.session_state["active_experiment"]["is_saved"])

                # Click Reset Experiment while unsaved -> must show confirmation warning
                next(b for b in at.button if b.label == "Reset Experiment").click().run()
                self.assertTrue(any("not been evaluated and saved yet" in w.value for w in at.warning))
                next(b for b in at.button if b.label == "Cancel").click().run()
                self.assertIsNotNone(at.session_state["active_experiment"])

                # 4. Diagnosis & Recovery: Evaluate Repair on unit_mismatch
                at.sidebar.radio[0].set_value("Diagnosis & Recovery").run()
                self.assertFalse(at.exception)
                next(b for b in at.button if b.label == "Evaluate Repair").click().run()
                self.assertFalse(at.exception)
                exp = at.session_state["active_experiment"]
                self.assertTrue(exp["is_saved"])
                self.assertEqual(exp["evaluation"].recommendation_outcome, "recommended_recovery")
                self.assertEqual(exp["evaluation"].recommended_candidate_id, "unit_conversion_quintal_to_kg")

                # Verify additional scenarios through the UI controls
                scenario_runs = [
                    ("missing_values", "arrivals_kg", "Held-Out Test Split (Labelled)", "rejected_harmful_or_no_gain"),
                    ("numeric_spikes", "copra_moisture_pct", "Held-Out Test Split (Labelled)", "recommended_recovery"),
                    ("clean", "arrivals_kg", "Held-Out Test Split (Labelled)", "no_repair_needed"),
                    ("unit_mismatch", "arrivals_kg", "Unlabelled Held-Out Batch (Labels Stripped)", "unlabelled_diagnostics_only"),
                ]
                for scen, feat, batch_src, expected_outcome in scenario_runs:
                    at.sidebar.radio[0].set_value("Incident Simulator").run()
                    at.selectbox[0].set_value(batch_src).run()
                    at.selectbox[1].set_value(scen).run()
                    if scen != "clean":
                        at.selectbox[2].set_value(feat).run()
                    next(b for b in at.button if b.label == "Run Experiment").click().run()
                    self.assertFalse(at.exception)

                    at.sidebar.radio[0].set_value("Diagnosis & Recovery").run()
                    next(b for b in at.button if b.label == "Evaluate Repair").click().run()
                    self.assertFalse(at.exception)
                    self.assertEqual(
                        at.session_state["active_experiment"]["evaluation"].recommendation_outcome,
                        expected_outcome,
                    )

                # 5. Switch to Dark mode and verify every page renders cleanly with dark theme tokens
                at.sidebar.toggle[0].set_value(True).run()
                self.assertFalse(at.exception)
                for page_name in [
                    "Home",
                    "Dataset & Baseline",
                    "Incident Simulator",
                    "Diagnosis & Recovery",
                    "Experiment History",
                    "Profile",
                ]:
                    at.sidebar.radio[0].set_value(page_name).run()
                    self.assertFalse(at.exception, msg=f"Dark mode exception on {page_name}: {at.exception}")
                    self.assertTrue(any("--mr-bg: #0B1215;" in m.value for m in at.markdown))

                # Switch back to Light mode cleanly
                at.sidebar.toggle[0].set_value(False).run()
                self.assertFalse(at.exception)

                runs, err = list_runs(Path(tmp) / "modelreplay.db", limit=50)
                self.assertIsNone(err)
                self.assertEqual(len(runs), 5)

                # 6. Fresh AppTest simulating page/session reload (must log in again to enter)
                at_reloaded = AppTest.from_file(APP_PATH, default_timeout=30)
                at_reloaded.run()
                self.assertIsNone(at_reloaded.session_state["auth_user"])
                self.assertEqual(len(at_reloaded.sidebar.radio), 0)
                _login_user(at_reloaded, username="alice", password="secret123")
                at_reloaded.sidebar.radio[0].set_value("Experiment History").run()
                self.assertFalse(at_reloaded.exception)
                self.assertEqual(len(at_reloaded.selectbox[0].options), 5)

                # Load Previously Saved Baseline Artifact after reload (no hidden demo splits restored)
                at_reloaded.sidebar.radio[0].set_value("Dataset & Baseline").run()
                next(b for b in at_reloaded.button if b.label == "Load Previously Saved Baseline Artifact").click().run()
                self.assertFalse(at_reloaded.exception)
                self.assertIsNotNone(at_reloaded.session_state["baseline_artifact"])
                self.assertIsNone(at_reloaded.session_state["splits"])

    def test_switching_to_different_csv_does_not_raise_stale_explorer_keyerror(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                _register_and_login(at, username="alice", display_name="Alice", password="secret123")
                at.sidebar.radio[0].set_value("Dataset & Baseline").run()

                # First load and train coconut dataset (saves baseline artifact with arrivals_kg)
                coco_bytes = generate_coconut_market_dataset(n_rows=180, seed=42).to_csv(index=False).encode("utf-8")
                at.file_uploader[0].upload("coco.csv", coco_bytes, "text/csv").run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                self.assertFalse(at.exception)

                # Now upload a completely different car dataset
                car_rows = [
                    {
                        "Brand": "Maruti" if i % 2 == 0 else "Hyundai",
                        "Model": f"Car Model {i % 5}",
                        "Year": 2010 + (i % 10),
                        "Selling_Price": 200000 + (i % 10) * 50000,
                        "KM_Driven": 20000 + i * 500,
                        "Fuel": "Petrol" if i % 3 else "Diesel",
                        "Seller_Type": "Individual",
                        "Transmission": "Manual",
                        "Owner": "First Owner",
                    }
                    for i in range(90)
                ]
                car_bytes = pd.DataFrame(car_rows).to_csv(index=False).encode("utf-8")
                at.file_uploader[0].upload("cars.csv", car_bytes, "text/csv").run()
                self.assertFalse(at.exception)

                # Target selector should offer numeric columns only and default to Selling_Price
                target_sb = next(sb for sb in at.selectbox if sb.label == "Target Column (numeric)")
                self.assertNotIn("Model", target_sb.options)
                self.assertEqual(target_sb.value, "Selling_Price")

                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["schema"].target_column, "Selling_Price")

                # Clicking Load Saved Baseline Artifact (for coco.csv) must not overwrite car schema or crash
                next(b for b in at.button if b.label == "Load Saved Baseline Artifact").click().run()
                self.assertFalse(at.exception)
                self.assertIsNone(at.session_state["baseline_artifact"])
                self.assertEqual(at.session_state["schema"].target_column, "Selling_Price")
                self.assertTrue(any("different dataset" in err.value for err in at.error))

                # Training a new baseline on the car dataset succeeds cleanly
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                self.assertFalse(at.exception)
                self.assertIsNotNone(at.session_state["baseline_artifact"])

    def test_profile_stores_uploads_and_analyzes_previous_data(self) -> None:
        import pandas as pd
        from modelreplay.storage import list_uploaded_datasets

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                _register_and_login(at, username="alice", display_name="Alice", password="secret123")

                # 1. Upload & analyze coconut market dataset
                at.sidebar.radio[0].set_value("Dataset & Baseline").run()
                coco_bytes = generate_coconut_market_dataset(n_rows=180, seed=42).to_csv(index=False).encode("utf-8")
                at.file_uploader[0].upload("coco_saved.csv", coco_bytes, "text/csv").run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()

                at.sidebar.radio[0].set_value("Incident Simulator").run()
                next(b for b in at.button if b.label == "Run Experiment").click().run()
                at.sidebar.radio[0].set_value("Diagnosis & Recovery").run()
                next(b for b in at.button if b.label == "Evaluate Repair").click().run()
                self.assertFalse(at.exception)

                # 2. Upload & analyze a second car dataset
                at.sidebar.radio[0].set_value("Dataset & Baseline").run()
                car_rows = [
                    {
                        "Brand": "Maruti" if i % 2 == 0 else "Hyundai",
                        "Model": f"Car Model {i % 5}",
                        "Year": 2010 + (i % 10),
                        "Selling_Price": 200000 + (i % 10) * 50000,
                        "KM_Driven": 20000 + i * 500,
                        "Fuel": "Petrol" if i % 3 else "Diesel",
                        "Seller_Type": "Individual",
                        "Transmission": "Manual",
                        "Owner": "First Owner",
                    }
                    for i in range(90)
                ]
                car_bytes = pd.DataFrame(car_rows).to_csv(index=False).encode("utf-8")
                at.file_uploader[0].upload("cars_saved.csv", car_bytes, "text/csv").run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()

                at.sidebar.radio[0].set_value("Incident Simulator").run()
                at.selectbox[1].set_value("missing_values").run()
                at.selectbox[2].set_value("KM_Driven").run()
                next(b for b in at.button if b.label == "Run Experiment").click().run()
                at.sidebar.radio[0].set_value("Diagnosis & Recovery").run()
                next(b for b in at.button if b.label == "Evaluate Repair").click().run()
                self.assertFalse(at.exception)

                # 3. Open Profile clean list in Light & Dark modes and verify both files are listed
                at.sidebar.radio[0].set_value("Profile").run()
                self.assertFalse(at.exception)
                stored, err = list_uploaded_datasets(Path(tmp) / "modelreplay.db")
                self.assertIsNone(err)
                self.assertEqual({d["file_name"] for d in stored}, {"coco_saved.csv", "cars_saved.csv"})
                # List view must NOT inline full dataframe tables or charts
                self.assertEqual(len(at.dataframe), 0)

                # Dark mode check on Profile clean list
                at.sidebar.toggle[0].set_value(True).run()
                self.assertFalse(at.exception)
                at.sidebar.toggle[0].set_value(False).run()
                self.assertFalse(at.exception)

                # 4. Click coco_saved.csv filename -> opens dedicated detail page -> restore it + its cached baseline
                next(b for b in at.button if b.label == "coco_saved.csv").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any("Dataset Profile — coco_saved.csv" in m.value for m in at.markdown))
                next(b for b in at.button if b.label == "Load File & Restore Analysis").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["schema"].target_column, "modal_price")
                self.assertIsNotNone(at.session_state["baseline_artifact"])

                # 5. Replay coco_saved.csv's previous analysis live into Diagnosis & Recovery
                next(b for b in at.button if b.label == "Replay This Analysis Live").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.sidebar.radio[0].value, "Diagnosis & Recovery")
                self.assertIsNotNone(at.session_state["active_experiment"])
                next(b for b in at.button if b.label == "Evaluate Repair").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(at.session_state["active_experiment"]["is_saved"])

                # 6. Return to Profile, open cars_saved.csv detail page, and remove cars_saved.csv
                at.sidebar.radio[0].set_value("Profile").run()
                next(b for b in at.button if b.label == "cars_saved.csv").click().run()
                self.assertFalse(at.exception)
                next(b for b in at.button if b.label == "Remove File from Profile").click().run()
                next(b for b in at.button if b.label == "Confirm Remove File").click().run()
                self.assertFalse(at.exception)

                stored_after, _ = list_uploaded_datasets(Path(tmp) / "modelreplay.db")
                self.assertEqual([d["file_name"] for d in stored_after], ["coco_saved.csv"])

                # 7. Simulate full browser page refresh, log back in, and confirm Profile retains saved file & model
                at_refresh = AppTest.from_file(APP_PATH, default_timeout=30)
                at_refresh.run()
                self.assertIsNone(at_refresh.session_state["auth_user"])
                _login_user(at_refresh, username="alice", password="secret123")
                at_refresh.sidebar.radio[0].set_value("Profile").run()
                self.assertFalse(at_refresh.exception)
                next(b for b in at_refresh.button if b.label == "coco_saved.csv").click().run()
                self.assertFalse(at_refresh.exception)
                next(b for b in at_refresh.button if b.label == "Load File & Restore Analysis").click().run()
                self.assertFalse(at_refresh.exception)
                self.assertEqual(at_refresh.session_state["schema"].target_column, "modal_price")
                self.assertIsNotNone(at_refresh.session_state["baseline_artifact"])

                # 8. Log out -> back to locked Home; create second user Bob -> sees isolated empty Profile
                next(b for b in at_refresh.button if b.label == "Log Out").click().run()
                self.assertIsNone(at_refresh.session_state["auth_user"])
                self.assertEqual(len(at_refresh.sidebar.radio), 0)

                _register_and_login(at_refresh, username="bob", display_name="Bob", password="bobpass123")
                at_refresh.sidebar.radio[0].set_value("Profile").run()
                self.assertFalse(at_refresh.exception)
                bob_id = at_refresh.session_state["auth_user"]["user_id"]
                bob_stored, _ = list_uploaded_datasets(Path(tmp) / "modelreplay.db", user_id=bob_id)
                self.assertEqual(bob_stored, [])
                self.assertTrue(any("Profile is empty" in info.value for info in at_refresh.info))

    def test_baseline_metric_cards_formatting_units_and_exact_calculations(self) -> None:
        from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

        # 1. Verify formatting of large numbers with thousands separators, target units, and R2 explained variation
        sample_metrics = {
            "train": {"mae": 1234.567, "rmse": 2345.678, "r2": 0.9724, "n_rows": 720},
            "validation": {"mae": 15800.123, "rmse": 24100.999, "r2": 0.8712, "n_rows": 240},
            "test": {"mae": 18299.4, "rmse": 32100.004, "r2": 0.8506, "n_rows": 240},
        }
        rendered_html = build_baseline_metrics_html(
            sample_metrics,
            target_unit="INR/quintal",
            target_column="modal_price",
        )
        self.assertEqual(rendered_html.count('class="mr-bm-card"'), 9)
        for expected_fragment in [
            "Training Dataset · Mean Absolute Error (MAE)",
            "Training Dataset · Root Mean Squared Error (RMSE)",
            "Training Dataset · R² (Explained Variation)",
            "Validation Dataset · Mean Absolute Error (MAE)",
            "Held-Out Test Dataset · R² (Explained Variation)",
            "1,234.57",
            "2,345.68",
            "15,800.12",
            "24,101.00",
            "18,299.40",
            "32,100.00",
            "INR/quintal",
            "0.972",
            "97.2% explained variation",
            "0.871",
            "87.1% explained variation",
            "0.851",
            "85.1% explained variation",
        ]:
            self.assertIn(expected_fragment, rendered_html)
        self.assertNotIn("accuracy", rendered_html.lower())

        # 2. Verify live Dataset & Baseline UI renders exact calculated Train/Val/Test metrics
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                _register_and_login(at, username="metrics_user", display_name="Metrics User", password="secret123")
                csv_bytes = generate_coconut_market_dataset(n_rows=180, seed=42).to_csv(index=False).encode("utf-8")
                at.file_uploader[0].upload("coco_metrics.csv", csv_bytes, "text/csv").run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                self.assertFalse(at.exception)

                art = at.session_state["baseline_artifact"]
                splits = at.session_state["splits"]
                # Duplicate separate 9-card grid removed; unified Generalization table holds all split metrics
                self.assertFalse(any('<div class="mr-bm-section">' in m.value for m in at.markdown))
                gen_markdown = next(m.value for m in at.markdown if '<div class="mr-gen-wrap">' in m.value)

                for split_key, X_df, y_series in [
                    ("train", splits.X_train, splits.y_train),
                    ("validation", splits.X_val, splits.y_val),
                    ("test", splits.X_test, splits.y_test),
                ]:
                    preds = predict_with_frozen_model(art, X_df)
                    calc_mae = float(mean_absolute_error(y_series, preds))
                    calc_rmse = float(root_mean_squared_error(y_series, preds))
                    calc_r2 = float(r2_score(y_series, preds))

                    self.assertAlmostEqual(art.baseline_metrics[split_key]["mae"], calc_mae, places=6)
                    self.assertAlmostEqual(art.baseline_metrics[split_key]["rmse"], calc_rmse, places=6)
                    self.assertAlmostEqual(art.baseline_metrics[split_key]["r2"], calc_r2, places=6)
                    self.assertIn(f"{calc_mae:,.2f}", gen_markdown)
                    self.assertIn(f"{calc_rmse:,.2f}", gen_markdown)
                    self.assertIn(f"{calc_r2:.3f}", gen_markdown)
                    self.assertIn(f"{calc_r2 * 100.0:.1f}% explained variation", gen_markdown)
                    self.assertIn("INR/quintal", gen_markdown)

                # 3. Verify concise single-line summaries below every baseline graph (no multi-bullet lists)
                fi_note = next(m.value for m in at.markdown if "Feature Importance Graph" in m.value)
                pva_note = next(m.value for m in at.markdown if "Predicted vs Actual Graph" in m.value)
                gen_note = next(m.value for m in at.markdown if "MAE, RMSE &amp; R² Chart" in m.value)
                self.assertNotIn("<ul", fi_note)
                self.assertNotIn("<ul", pva_note)
                self.assertIn("does not establish causation", fi_note)
                self.assertIn("modal_price", fi_note)
                top_3 = sorted(art.feature_importances, key=lambda r: float(r["importance"]), reverse=True)[:3]
                for row in top_3:
                    self.assertIn(row["feature"], fi_note)
                    self.assertIn(f"{float(row['importance']) * 100.0:.1f}%", fi_note)

                test_preds = predict_with_frozen_model(art, splits.X_test)
                pva_stats = summarize_predicted_vs_actual_insights(splits.y_test, test_preds)
                self.assertIn("diagonal line", pva_note)
                self.assertIn("INR/quintal", pva_note)
                self.assertIn(f"#{pva_stats['worst_obs']['obs_num']}", pva_note)
                self.assertIn(f"{pva_stats['worst_obs']['abs_error']:,.2f}", pva_note)
                self.assertIn(f"{pva_stats['median_abs_err']:,.2f}", pva_note)
                self.assertIn(f"{art.baseline_metrics['test']['mae']:,.2f}", gen_note)
                self.assertIn(f"{art.baseline_metrics['test']['rmse']:,.2f}", gen_note)

                # Hover tooltips include rank on Feature Importance and residual details on Predicted vs Actual
                fi_fig = plot_feature_importances(art.feature_importances, theme="light")
                self.assertIn("Rank:", fi_fig.data[0].hovertemplate)
                self.assertEqual(fi_fig.data[0].customdata[-1], 1)

                pva_fig = plot_predicted_vs_actual(splits.y_test, test_preds, target_unit="INR/quintal", theme="dark")
                self.assertIn("Residual", pva_fig.data[0].hovertemplate)
                self.assertIn("INR/quintal", pva_fig.data[0].hovertemplate)
                self.assertEqual(len(pva_fig.data[0].customdata), len(splits.y_test))

                # 4. Verify dynamic insights generalize cleanly to arbitrary custom datasets and residual directions
                custom_fi = build_baseline_chart_note_html(
                    "feature_importance",
                    target_column="Selling_Price",
                    target_unit="units",
                    importances=[
                        {"feature": "Year", "importance": 0.55},
                        {"feature": "KM_Driven", "importance": 0.30},
                        {"feature": "Fuel", "importance": 0.10},
                        {"feature": "Owner", "importance": 0.05},
                    ],
                )
                self.assertEqual(summarize_feature_importance_insights([
                    {"feature": "Year", "importance": 0.55},
                    {"feature": "KM_Driven", "importance": 0.30},
                    {"feature": "Fuel", "importance": 0.10},
                    {"feature": "Owner", "importance": 0.05},
                ])["top_3_total_pct"], 95.0)
                self.assertIn("Selling_Price", custom_fi)
                self.assertIn("55.0%", custom_fi)
                self.assertIn("95.0%", custom_fi)

                import numpy as np

                over_html = build_baseline_chart_note_html(
                    "predicted_vs_actual",
                    target_column="Selling_Price",
                    target_unit="INR",
                    y_true=np.array([1000.0, 2000.0, 3000.0, 4000.0]),
                    y_pred=np.array([1250.0, 2300.0, 3200.0, 4500.0]),
                )
                self.assertIn("overpredict", over_html.lower())
                self.assertIn("#4", over_html)
                self.assertIn("500.00 INR", over_html)

                under_html = build_baseline_chart_note_html(
                    "predicted_vs_actual",
                    target_column="Selling_Price",
                    target_unit="INR",
                    y_true=np.array([1000.0, 2000.0, 3000.0, 4000.0]),
                    y_pred=np.array([800.0, 1750.0, 2700.0, 3300.0]),
                )
                self.assertIn("underpredict", under_html.lower())
                self.assertIn("700.00 INR", under_html)

    def test_split_summary_generalization_and_residual_analysis_multi_dataset(self) -> None:
        import numpy as np
        import pandas as pd

        # 1. Unit tests for Dataset Split Summary (non-uniform split counts & actual percentages)
        split_meta = {
            "split_method": "chronological",
            "seed": 42,
            "row_counts": {"train": 110, "validation": 35, "test": 35},
            "date_ranges": {
                "train": ["2024-01-01", "2024-05-10"],
                "validation": ["2024-05-11", "2024-07-01"],
                "test": ["2024-07-02", "2024-08-30"],
            },
        }
        split_summary = summarize_dataset_split(split_meta)
        self.assertEqual(split_summary["total_rows"], 180)
        self.assertAlmostEqual(split_summary["splits"][0]["pct"], 110.0 / 180.0 * 100.0, places=4)
        self.assertAlmostEqual(split_summary["splits"][1]["pct"], 35.0 / 180.0 * 100.0, places=4)
        split_html = build_dataset_split_summary_html(split_meta)
        for token in [
            "180 rows",
            "110 rows",
            "61.1%",
            "35 rows",
            "19.4%",
            "Fits the Random Forest",
            "Tunes repair acceptance",
            "Remains strictly untouched",
        ]:
            self.assertIn(token, split_html)

        # 2. Unit tests for Model Generalization Analysis across overfitting, underfitting, balanced regimes
        overfit_metrics = {
            "train": {"mae": 1000.0, "rmse": 1500.0, "r2": 0.96, "n_rows": 300},
            "validation": {"mae": 3200.0, "rmse": 4400.0, "r2": 0.77, "n_rows": 100},
            "test": {"mae": 3600.0, "rmse": 5100.0, "r2": 0.72, "n_rows": 100},
        }
        overfit_stats = summarize_generalization_analysis(overfit_metrics, target_unit="INR", target_column="Price")
        self.assertEqual(overfit_stats["status"], "overfitting")
        self.assertAlmostEqual(overfit_stats["mae_gap"], 2600.0, places=4)
        self.assertAlmostEqual(overfit_stats["r2_drop"], 0.24, places=4)
        overfit_html = build_generalization_analysis_html(overfit_metrics, target_unit="INR", target_column="Price")
        self.assertIn("Potential Overfitting", overfit_html)
        self.assertIn("+2,600.00 INR", overfit_html)
        self.assertIn("not a definitive diagnosis", overfit_html)

        underfit_metrics = {
            "train": {"mae": 420.0, "rmse": 550.0, "r2": 0.36, "n_rows": 180},
            "validation": {"mae": 445.0, "rmse": 580.0, "r2": 0.31, "n_rows": 60},
            "test": {"mae": 450.0, "rmse": 590.0, "r2": 0.29, "n_rows": 60},
        }
        underfit_stats = summarize_generalization_analysis(underfit_metrics, target_unit="kWh", target_column="Usage")
        self.assertEqual(underfit_stats["status"], "underfitting")
        self.assertIn("Potential Underfitting", build_generalization_analysis_html(underfit_metrics, target_unit="kWh", target_column="Usage"))

        balanced_metrics = {
            "train": {"mae": 100.0, "rmse": 135.0, "r2": 0.93, "n_rows": 180},
            "validation": {"mae": 110.0, "rmse": 145.0, "r2": 0.91, "n_rows": 60},
            "test": {"mae": 112.0, "rmse": 148.0, "r2": 0.90, "n_rows": 60},
        }
        self.assertEqual(summarize_generalization_analysis(balanced_metrics)["status"], "balanced")

        # 3. Unit tests for Residual Error Analysis (actual - predicted) & charts in Light + Dark themes
        yt = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0])
        # Actual > Predicted (+ residual = underprediction) at higher values, and negative residual (overprediction) at low values
        yp = np.array([130.0, 220.0, 310.0, 405.0, 500.0, 585.0, 660.0, 730.0, 790.0, 850.0])
        res_stats = summarize_residual_error_insights(yt, yp)
        self.assertEqual(res_stats["under_count"], 5)  # +15, +40, +70, +110, +150
        self.assertEqual(res_stats["over_count"], 4)   # -30, -20, -10, -5
        self.assertEqual(res_stats["exact_count"], 1)  # 0 at obs #5
        self.assertEqual(res_stats["max_underprediction"]["obs_num"], 10)
        self.assertAlmostEqual(res_stats["max_underprediction"]["residual"], 150.0, places=4)
        self.assertEqual(res_stats["max_overprediction"]["obs_num"], 1)
        self.assertAlmostEqual(res_stats["max_overprediction"]["residual"], -30.0, places=4)
        self.assertEqual(res_stats["spread_pattern"], "widening")

        res_note_html = build_residual_analysis_note_html(yt, yp, target_column="Demand", target_unit="MW")
        self.assertIn("underprediction", res_note_html.lower())
        self.assertIn("overprediction", res_note_html.lower())
        self.assertIn("#10", res_note_html)
        self.assertIn("+150.00 MW", res_note_html)
        self.assertIn("#1", res_note_html)
        self.assertIn("-30.00 MW", res_note_html)

        for theme in ("light", "dark"):
            gen_fig = plot_generalization_comparison(overfit_metrics, target_unit="INR", theme=theme)
            self.assertEqual(len(gen_fig.data), 3)
            res_fig = plot_residual_errors(yt, yp, target_unit="MW", theme=theme)
            zero_trace = next(tr for tr in res_fig.data if "Zero Error Line" in tr.name)
            self.assertEqual(list(zero_trace.y), [0.0, 0.0])
            pos_trace = next(tr for tr in res_fig.data if "Positive Residual" in tr.name)
            self.assertIn("Residual (Actual", pos_trace.hovertemplate)
            self.assertIn("MW", pos_trace.hovertemplate)

        frozen_html = build_frozen_baseline_banner_html("abc123def456", "rf-baseline-v1", "INR")
        self.assertIn("will not be retrained or updated during incident replay", frozen_html)

        # 4. End-to-end AppTest with three distinct uploaded datasets in Light and Dark themes
        datasets = [
            (
                "coco_dataset.csv",
                generate_coconut_market_dataset(n_rows=180, seed=42).to_csv(index=False).encode("utf-8"),
                "modal_price",
                "INR/quintal",
            ),
            (
                "car_prices.csv",
                pd.DataFrame(
                    [
                        {
                            "Brand": "Maruti" if i % 2 == 0 else "Hyundai",
                            "Model": f"Model_{i % 4}",
                            "Year": 2012 + (i % 10),
                            "Selling_Price": 250000 + (i % 10) * 45000 + (i % 3) * 12000,
                            "KM_Driven": 18000 + i * 420,
                            "Fuel": "Petrol" if i % 3 else "Diesel",
                            "Transmission": "Manual" if i % 4 else "Automatic",
                        }
                        for i in range(120)
                    ]
                ).to_csv(index=False).encode("utf-8"),
                "Selling_Price",
                "units",
            ),
            (
                "building_energy.csv",
                pd.DataFrame(
                    [
                        {
                            "Floor_Area_SqFt": 800 + (i % 15) * 120,
                            "Occupancy": 5 + (i % 25),
                            "Outdoor_Temp_C": 18.0 + (i % 18),
                            "HVAC_Mode": "Eco" if i % 2 == 0 else "Boost",
                            "Energy_kWh": 140.0 + (i % 15) * 18.5 + (i % 25) * 3.2 + (i % 7) * 4.0,
                        }
                        for i in range(150)
                    ]
                ).to_csv(index=False).encode("utf-8"),
                "Energy_kWh",
                "units",
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                _register_and_login(at, username="qa_user", display_name="QA User", password="secret123")

                for idx, (filename, csv_bytes, expected_target, expected_unit) in enumerate(datasets):
                    at.sidebar.toggle[0].set_value(idx % 2 == 1).run()  # Alternate Light and Dark themes
                    at.file_uploader[0].upload(filename, csv_bytes, "text/csv").run()
                    target_sb = next(sb for sb in at.selectbox if sb.label == "Target Column (numeric)")
                    target_sb.set_value(expected_target).run()
                    next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                    self.assertFalse(at.exception, msg=f"Upload error on {filename}: {at.exception}")

                    # Pre-training Split Summary must reflect actual split row counts
                    splits = at.session_state["splits"]
                    total_rows = (
                        splits.split_metadata["row_counts"]["train"]
                        + splits.split_metadata["row_counts"]["validation"]
                        + splits.split_metadata["row_counts"]["test"]
                    )
                    self.assertTrue(any('class="mr-split-wrap"' in m.value and f"{total_rows:,} rows" in m.value for m in at.markdown))

                    next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                    self.assertFalse(at.exception, msg=f"Train error on {filename}: {at.exception}")

                    art = at.session_state["baseline_artifact"]
                    test_preds = predict_with_frozen_model(art, splits.X_test)
                    res_stats = summarize_residual_error_insights(splits.y_test, test_preds)

                    self.assertTrue(any('class="mr-frozen-banner"' in m.value and art.model_hash in m.value for m in at.markdown))
                    self.assertTrue(any('class="mr-split-wrap"' in m.value and f"{total_rows:,} rows" in m.value for m in at.markdown))
                    self.assertTrue(any('class="mr-gen-wrap"' in m.value and expected_unit in m.value for m in at.markdown))

                    res_notes = [m.value for m in at.markdown if '<div class="mr-residual-note">' in m.value]
                    self.assertEqual(len(res_notes), 1)
                    self.assertIn(expected_target, res_notes[0])
                    self.assertIn(expected_unit, res_notes[0])
                    if res_stats["max_underprediction"] is not None:
                        self.assertIn(f"#{res_stats['max_underprediction']['obs_num']}", res_notes[0])
                    if res_stats["max_overprediction"] is not None:
                        self.assertIn(f"#{res_stats['max_overprediction']['obs_num']}", res_notes[0])

    def test_profile_clean_list_detail_page_and_switching_multiple_datasets(self) -> None:
        import pandas as pd

        coco_bytes = generate_coconut_market_dataset(n_rows=180, seed=42).to_csv(index=False).encode("utf-8")
        car_bytes = (
            pd.DataFrame(
                [
                    {
                        "Brand": "Maruti" if i % 2 == 0 else "Hyundai",
                        "Year": 2012 + (i % 10),
                        "Selling_Price": 250000 + (i % 10) * 45000,
                        "KM_Driven": 18000 + i * 420 if i % 10 != 0 else None,
                        "Fuel": "Petrol" if i % 3 else "Diesel",
                    }
                    for i in range(120)
                ]
            )
            .to_csv(index=False)
            .encode("utf-8")
        )
        energy_bytes = (
            pd.DataFrame(
                [
                    {
                        "Floor_Area_SqFt": 800 + (i % 15) * 120,
                        "Occupancy": 5 + (i % 25),
                        "Outdoor_Temp_C": 18.0 + (i % 18),
                        "Energy_kWh": 140.0 + (i % 15) * 18.5 + (i % 25) * 3.2,
                    }
                    for i in range(150)
                ]
            )
            .to_csv(index=False)
            .encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                _register_and_login(at, username="detailqa", display_name="Detail QA", password="secret123")

                # 1. Validate & train coco_trained.csv (seed 42)
                at.file_uploader[0].upload("coco_trained.csv", coco_bytes, "text/csv").run()
                at.number_input(key="upload_seed").set_value(42).run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                coco_art = at.session_state["baseline_artifact"]
                coco_test_mae = coco_art.baseline_metrics["test"]["mae"]

                # 2. Validate car_untrained.csv ONLY (do NOT train baseline!)
                at.file_uploader[0].upload("car_untrained.csv", car_bytes, "text/csv").run()
                target_sb = next(sb for sb in at.selectbox if sb.label == "Target Column (numeric)")
                target_sb.set_value("Selling_Price").run()
                at.number_input(key="upload_seed").set_value(77).run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                self.assertFalse(at.exception)

                # 3. Validate & train energy_trained.csv (seed 11)
                at.file_uploader[0].upload("energy_trained.csv", energy_bytes, "text/csv").run()
                target_sb = next(sb for sb in at.selectbox if sb.label == "Target Column (numeric)")
                target_sb.set_value("Energy_kWh").run()
                at.number_input(key="upload_seed").set_value(11).run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                energy_art = at.session_state["baseline_artifact"]
                energy_test_mae = energy_art.baseline_metrics["test"]["mae"]

                # 4. Visit Profile clean list view: only filenames, upload date, validation & baseline status badges
                at.sidebar.radio[0].set_value("Profile").run()
                self.assertFalse(at.exception)
                button_labels = [b.label for b in at.button]
                for fname in ("coco_trained.csv", "car_untrained.csv", "energy_trained.csv"):
                    self.assertIn(fname, button_labels)
                self.assertEqual(len(at.dataframe), 0)
                self.assertFalse(any('class="mr-detail-grid"' in m.value for m in at.markdown))
                self.assertFalse(any('class="mr-bm-section"' in m.value for m in at.markdown))
                self.assertTrue(any("Baseline Not Trained" in m.value for m in at.markdown))
                self.assertTrue(any("Frozen Baseline" in m.value for m in at.markdown))

                # 5. Switch between all three saved datasets strictly WITHOUT retraining!
                with patch("modelreplay.baseline.train_baseline_model", side_effect=AssertionError("Must not retrain!")) as _guard:
                    # Open untrained dataset detail page
                    next(b for b in at.button if b.label == "car_untrained.csv").click().run()
                    self.assertFalse(at.exception)
                    self.assertTrue(any("Dataset Profile — car_untrained.csv" in m.value for m in at.markdown))
                    self.assertTrue(any("120 rows" in m.value and "5 columns" in m.value for m in at.markdown))
                    self.assertTrue(any("Selling_Price" in m.value and "Seed: <strong>77</strong>" in m.value for m in at.markdown))
                    self.assertGreaterEqual(len(at.dataframe), 1)  # Schema / data types & missing values table
                    self.assertTrue(any("Baseline not trained yet." in info.value for info in at.info))
                    self.assertFalse(any('class="mr-gen-wrap"' in m.value for m in at.markdown))

                    # Back to Profile -> open coco_trained.csv -> saved metrics & charts loaded cleanly
                    next(b for b in at.button if b.label == "Back to Profile").click().run()
                    self.assertFalse(at.exception)
                    self.assertEqual(len(at.dataframe), 0)

                    next(b for b in at.button if b.label == "coco_trained.csv").click().run()
                    self.assertFalse(at.exception)
                    self.assertTrue(any("Dataset Profile — coco_trained.csv" in m.value for m in at.markdown))
                    self.assertTrue(any("modal_price" in m.value and "Seed: <strong>42</strong>" in m.value for m in at.markdown))
                    self.assertTrue(any(f"{coco_test_mae:,.2f}" in m.value for m in at.markdown if '<div class="mr-gen-wrap">' in m.value))
                    self.assertTrue(any(coco_art.model_hash in m.value for m in at.markdown))

                    # Switch to Dark mode, Back to Profile -> open energy_trained.csv -> saved metrics & dark theme render cleanly
                    at.sidebar.toggle[0].set_value(True).run()
                    next(b for b in at.button if b.label == "Back to Profile").click().run()
                    next(b for b in at.button if b.label == "energy_trained.csv").click().run()
                    self.assertFalse(at.exception)
                    self.assertTrue(any("--mr-bg: #0B1215;" in m.value for m in at.markdown))
                    self.assertTrue(any("Dataset Profile — energy_trained.csv" in m.value for m in at.markdown))
                    self.assertTrue(any("Energy_kWh" in m.value and "Seed: <strong>11</strong>" in m.value for m in at.markdown))
                    self.assertTrue(any(f"{energy_test_mae:,.2f}" in m.value for m in at.markdown if '<div class="mr-gen-wrap">' in m.value))
                    self.assertTrue(any(energy_art.model_hash in m.value for m in at.markdown))
                    self.assertFalse(any(coco_art.model_hash in m.value for m in at.markdown))

                    # Switch back again to car_untrained.csv -> still shows Baseline not trained yet (no cross-bleed)
                    next(b for b in at.button if b.label == "Back to Profile").click().run()
                    next(b for b in at.button if b.label == "car_untrained.csv").click().run()
                    self.assertTrue(any("Baseline not trained yet." in info.value for info in at.info))
                    self.assertEqual(_guard.call_count, 0)

    def test_persisted_login_session_restores_account_and_workspace_across_refresh(self) -> None:
        from unittest.mock import PropertyMock
        import streamlit as st

        coco_bytes = generate_coconut_market_dataset(n_rows=180, seed=42).to_csv(index=False).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                _register_and_login(at, username="alice", display_name="Alice", password="secret123")
                session_tok = at.session_state["auth_session_token"]
                self.assertTrue(session_tok)

                at.file_uploader[0].upload("coco_sess.csv", coco_bytes, "text/csv").run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()
                saved_ds_id = at.session_state["active_dataset_id"]
                saved_model_hash = at.session_state["baseline_artifact"].model_hash

                # Simulated browser refresh / leaving and re-entering with mr_session cookie
                with patch.object(
                    type(st.context),
                    "cookies",
                    new_callable=PropertyMock,
                    return_value={"mr_session": session_tok},
                ):
                    at_refreshed = AppTest.from_file(APP_PATH, default_timeout=30)
                    at_refreshed.run()
                    self.assertFalse(at_refreshed.exception)
                    self.assertIsNotNone(at_refreshed.session_state["auth_user"])
                    self.assertEqual(at_refreshed.session_state["auth_user"]["username"], "alice")
                    self.assertEqual(at_refreshed.session_state["active_dataset_id"], saved_ds_id)
                    self.assertIsNotNone(at_refreshed.session_state["clean_df"])
                    self.assertEqual(at_refreshed.session_state["baseline_artifact"].model_hash, saved_model_hash)

                    # Clicking Log Out revokes the persisted session so a refresh stays signed out
                    next(b for b in at_refreshed.button if b.label == "Log Out").click().run()
                    self.assertIsNone(at_refreshed.session_state["auth_user"])

                    at_logged_out = AppTest.from_file(APP_PATH, default_timeout=30)
                    at_logged_out.run()
                    self.assertIsNone(at_logged_out.session_state["auth_user"])

    def test_saved_run_metrics_html_displays_readable_outcome_and_formatted_mae(self) -> None:
        rec_run = {
            "evaluation_split": "test",
            "seed": 42,
            "summary": {
                "scenario": "unit_mismatch",
                "target_feature": "arrivals_kg",
                "severity_label": "high (10x)",
                "clean_mae": 12345.678,
                "corrupted_mae": 98765.432,
                "repaired_mae": 14210.5,
                "recovery_pct": 97.84,
                "recommended_candidate_id": "scale_rescale_0_1",
                "recommendation_outcome": "recommended_recovery",
            },
        }
        html_out = build_saved_run_metrics_html(rec_run)
        self.assertIn("Unit Mismatch", html_out)
        self.assertIn("Recommended Recovery", html_out)
        self.assertIn("12,345.68", html_out)
        self.assertIn("98,765.43", html_out)
        self.assertIn("14,210.50", html_out)
        self.assertIn("97.8%", html_out)
        self.assertIn("mr-report-grid", html_out)

        unlabelled_run = {
            "evaluation_split": "test",
            "seed": 7,
            "summary": {
                "scenario": "missing_values",
                "target_feature": "price",
                "severity_label": "medium",
                "clean_mae": None,
                "corrupted_mae": None,
                "repaired_mae": None,
                "recovery_pct": None,
                "recommended_candidate_id": None,
                "recommendation_outcome": "unlabelled_diagnostics_only",
            },
        }
        unlbl_out = build_saved_run_metrics_html(unlabelled_run)
        self.assertIn("Missing Values", unlbl_out)
        self.assertIn("Unlabelled Diagnostics Only", unlbl_out)
        self.assertIn("Unlabelled", unlbl_out)
        self.assertIn("N/A", unlbl_out)

    def test_dataset_details_complete_workflow_walkthrough_and_persistence(self) -> None:
        from unittest.mock import PropertyMock
        import pandas as pd
        import streamlit as st

        coco_bytes = generate_coconut_market_dataset(n_rows=180, seed=42).to_csv(index=False).encode("utf-8")
        car_bytes = (
            pd.DataFrame(
                [
                    {
                        "Brand": "Maruti" if i % 2 == 0 else "Hyundai",
                        "Year": 2012 + (i % 10),
                        "Selling_Price": 250000 + (i % 10) * 45000,
                        "KM_Driven": 18000 + i * 420 if i % 10 != 0 else None,
                        "Fuel": "Petrol" if i % 3 else "Diesel",
                    }
                    for i in range(120)
                ]
            )
            .to_csv(index=False)
            .encode("utf-8")
        )

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MODELREPLAY_ARTIFACT_DIR": tmp}):
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                _register_and_login(at, username="wf_qa", display_name="Workflow QA", password="secret123")
                session_tok = at.session_state["auth_session_token"]

                # 1. Validate, train, and run TWO different experiments on coco_wf.csv
                at.file_uploader[0].upload("coco_wf.csv", coco_bytes, "text/csv").run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                next(b for b in at.button if b.label == "Train & Freeze Baseline Model").click().run()

                # Experiment A: unit_mismatch on arrivals_kg
                at.sidebar.radio[0].set_value("Incident Simulator").run()
                next(b for b in at.button if b.label == "Run Experiment").click().run()
                at.sidebar.radio[0].set_value("Diagnosis & Recovery").run()
                next(b for b in at.button if b.label == "Evaluate Repair").click().run()
                run_id_a = at.session_state["active_experiment"]["saved_record"]["run_id"]

                # Experiment B: numeric_spikes on copra_moisture_pct
                at.sidebar.radio[0].set_value("Incident Simulator").run()
                at.selectbox[1].set_value("numeric_spikes").run()
                at.selectbox[2].set_value("copra_moisture_pct").run()
                next(b for b in at.button if b.label == "Run Experiment").click().run()
                at.sidebar.radio[0].set_value("Diagnosis & Recovery").run()
                next(b for b in at.button if b.label == "Evaluate Repair").click().run()
                run_id_b = at.session_state["active_experiment"]["saved_record"]["run_id"]

                # 2. Validate car_pending.csv ONLY (baseline & experiments stay Pending)
                at.sidebar.radio[0].set_value("Dataset & Baseline").run()
                at.file_uploader[0].upload("car_pending.csv", car_bytes, "text/csv").run()
                next(b for b in at.button if b.label == "Validate & Update Dataset").click().run()
                self.assertFalse(at.exception)

                # 3. Profile clean list shows filenames, dates, and status only
                at.sidebar.radio[0].set_value("Profile").run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.dataframe), 0)
                self.assertFalse(any("STEP 01" in m.value for m in at.markdown))

                # 4. Inspect car_pending.csv -> Step 01 completed, Steps 02-06 clearly marked Pending
                next(b for b in at.button if b.label == "car_pending.csv").click().run()
                self.assertFalse(at.exception)
                md_joined_pending = "\n".join(m.value for m in at.markdown)
                for step_lbl in (
                    "STEP 01",
                    "STEP 02",
                    "STEP 03",
                    "STEP 04",
                    "STEP 05",
                    "STEP 06",
                    "Dataset Upload &amp; Validation",
                    "Baseline Training &amp; Freeze",
                    "Incident Simulation",
                    "Diagnosis",
                    "Recovery &amp; Evaluation",
                    "Final Experiment Report",
                ):
                    self.assertIn(step_lbl, md_joined_pending)
                self.assertTrue(any("Baseline not trained yet." in i.value for i in at.info))
                self.assertTrue(any("Stage 03 is pending" in i.value for i in at.info))

                # 5. Return to Profile, open coco_wf.csv strictly WITHOUT retraining or rerunning experiments
                next(b for b in at.button if b.label == "Back to Profile").click().run()
                with (
                    patch("modelreplay.baseline.train_baseline_model", side_effect=AssertionError("No retrain!")),
                    patch("modelreplay.incidents.simulate_incident", side_effect=AssertionError("No rerun incident!")),
                    patch("modelreplay.diagnosis.diagnose_batch", side_effect=AssertionError("No rerun diagnosis!")),
                    patch("modelreplay.repair.generate_and_check_repairs", side_effect=AssertionError("No rerun repairs!")),
                    patch("modelreplay.evaluation.evaluate_experiment", side_effect=AssertionError("No rerun eval!")),
                ):
                    next(b for b in at.button if b.label == "coco_wf.csv").click().run()
                    self.assertFalse(at.exception)
                    md_b = "\n".join(m.value for m in at.markdown)
                    self.assertIn(run_id_b, md_b)
                    self.assertIn("numeric_spikes", md_b)
                    self.assertIn("copra_moisture_pct", md_b)
                    self.assertIn("What You Did", md_b)
                    self.assertIn("What ModelReplay Processed", md_b)
                    self.assertIn("Actual Result", md_b)
                    self.assertIn("Why It Matters", md_b)
                    self.assertIn("What Improved, What Did Not, and Why", md_b)
                    self.assertIn("Overall Workflow Summary", md_b)
                    self.assertIn("Remaining Warnings", md_b)
                    self.assertNotIn("recovery percentage is model accuracy", md_b.lower())

                    # Switch Experiment Selector to Experiment A and check Dark mode
                    exp_sb = next(sb for sb in at.selectbox if sb.label == "Select Saved Experiment Workflow")
                    self.assertEqual(len(exp_sb.options), 2)
                    opt_a = next(opt for opt in exp_sb.options if run_id_a in opt)
                    opt_b = next(opt for opt in exp_sb.options if run_id_b in opt)
                    self.assertNotEqual(opt_a, opt_b)
                    exp_sb.set_value(opt_a).run()
                    at.sidebar.toggle[0].set_value(True).run()
                    self.assertFalse(at.exception)
                    md_a_dark = "\n".join(m.value for m in at.markdown)
                    self.assertIn("--mr-bg: #0B1215;", md_a_dark)
                    self.assertIn(run_id_a, md_a_dark)
                    self.assertIn("unit_mismatch", md_a_dark)
                    self.assertIn("arrivals_kg", md_a_dark)
                    self.assertIn("unit_conversion_quintal_to_kg", md_a_dark)
                    self.assertNotIn(run_id_b, md_a_dark)

                    # Simulated browser refresh restores the exact Dataset Details + selected experiment A + dark mode
                    with patch.object(
                        type(st.context),
                        "cookies",
                        new_callable=PropertyMock,
                        return_value={"mr_session": session_tok},
                    ):
                        at_ref = AppTest.from_file(APP_PATH, default_timeout=30)
                        at_ref.run()
                        self.assertFalse(at_ref.exception)
                        self.assertEqual(at_ref.sidebar.radio[0].value, "Profile")
                        self.assertTrue(at_ref.sidebar.toggle[0].value)
                        md_ref = "\n".join(m.value for m in at_ref.markdown)
                        self.assertIn("Dataset Profile — coco_wf.csv", md_ref)
                        self.assertIn(run_id_a, md_ref)
                        self.assertIn("unit_mismatch", md_ref)

                # Direct unit check on recovery comparison & final report HTML helpers
                rec_dict = next(
                    r for r in list_runs(Path(tmp) / "modelreplay.db")[0] if r["run_id"] == run_id_a
                )
                comp_html = build_recovery_comparison_html(rec_dict["evaluation"], target_unit="INR/quintal")
                self.assertIn("RMSE", comp_html)
                self.assertIn("R²", comp_html)
                self.assertIn("Error Recovery %", comp_html)
                self.assertNotIn("model accuracy", comp_html.lower())
                expl_html = build_recovery_explanation_html(rec_dict, target_unit="INR/quintal")
                self.assertIn("What Improved", expl_html)
                self.assertIn("What Did Not Improve", expl_html)
                rep_html = build_final_report_summary_html(
                    {"file_name": "coco_wf.csv", "row_count": 180, "column_count": 9, "target_column": "modal_price", "seed": 42},
                    None,
                    rec_dict,
                    target_unit="INR/quintal",
                )
                self.assertIn(run_id_a, rep_html)
                self.assertIn("Overall Workflow Summary", rep_html)


if __name__ == "__main__":
    unittest.main()
