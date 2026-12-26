"""Unit tests for safe repair policy, evaluation formulas, unlabelled batches, and SQLite/export persistence."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from modelreplay.baseline import predict_with_frozen_model, train_baseline_model
from modelreplay.data import DEFAULT_SCHEMA_PATH, DatasetSchema, load_schema, split_dataset
from modelreplay.diagnosis import diagnose_batch
from modelreplay.evaluation import (
    compute_recovery_percentage,
    evaluate_experiment,
    score_detector_against_truth,
)
from modelreplay.incidents import simulate_incident
from modelreplay.repair import (
    RepairPolicy,
    generate_and_check_repairs,
    tune_repair_policy_on_validation,
)
from modelreplay.storage import (
    AuthError,
    StorageError,
    authenticate_user,
    build_run_record,
    create_auth_session,
    delete_auth_session,
    delete_uploaded_dataset,
    export_report_csv_bytes,
    export_report_json_bytes,
    filter_runs_for_dataset,
    get_auth_session,
    get_run,
    get_run_visual_artifacts,
    link_dataset_baseline,
    reconcile_dataset_associations,
    save_run_visual_artifacts,
    update_auth_session_context,
    get_uploaded_dataset,
    get_user_by_id,
    list_runs,
    list_uploaded_datasets,
    load_uploaded_dataset_bytes,
    register_user,
    reset_corrupted_db,
    save_run,
    save_uploaded_dataset,
    touch_uploaded_dataset,
)
from scripts.generate_demo import generate_coconut_market_dataset


class TestRepairEvaluationStorage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = load_schema(DEFAULT_SCHEMA_PATH)
        cls.df = generate_coconut_market_dataset(n_rows=600, seed=42)
        cls.splits = split_dataset(cls.df, cls.schema, seed=42)
        cls.artifact = train_baseline_model(cls.splits, cls.schema, seed=42, n_estimators=80)
        cls.policy = tune_repair_policy_on_validation(
            cls.splits.X_val, cls.splits.y_val, cls.artifact, seed=42
        )

    def test_recovery_percentage_formula_edge_cases(self) -> None:
        # Normal positive recovery
        pct, disp = compute_recovery_percentage(100.0, 200.0, 120.0)
        self.assertAlmostEqual(pct, 80.0)
        self.assertEqual(disp, "80.0%")

        # Over-100% recovery (not clamped)
        pct_over, _ = compute_recovery_percentage(100.0, 200.0, 90.0)
        self.assertAlmostEqual(pct_over, 110.0)

        # Negative recovery (harmful repair, not clamped)
        pct_neg, _ = compute_recovery_percentage(100.0, 150.0, 175.0)
        self.assertAlmostEqual(pct_neg, -50.0)

        # Zero denominator -> N/A
        pct_zero, disp_zero = compute_recovery_percentage(100.0, 100.0, 100.0)
        self.assertIsNone(pct_zero)
        self.assertEqual(disp_zero, "N/A")

        # Corruption improved MAE -> N/A
        pct_better, disp_better = compute_recovery_percentage(120.0, 100.0, 95.0)
        self.assertIsNone(pct_better)
        self.assertEqual(disp_better, "N/A")

    def test_unit_recovery_isolated_copies_and_frozen_model(self) -> None:
        clean_preds_before = predict_with_frozen_model(self.artifact, self.splits.X_test)
        model_hash_before = self.artifact.model_hash

        inc = simulate_incident(
            self.splits.X_test,
            self.schema,
            scenario="unit_mismatch",
            feature="arrivals_kg",
            unit_factor=0.01,
            seed=42,
        )
        corrupted_snapshot = inc.corrupted_X.copy(deep=True)

        diag = diagnose_batch(inc.corrupted_X, self.artifact, thresholds=self.policy.diagnosis_thresholds)
        cands = generate_and_check_repairs(inc.corrupted_X, diag, self.artifact, policy=self.policy)
        ev = evaluate_experiment(
            self.artifact,
            self.splits.X_test,
            inc.corrupted_X,
            diag,
            cands,
            y_true=self.splits.y_test,
            truth=inc.truth,
            runtime_seconds=0.1,
        )

        # Corrupted input and frozen model remained completely untouched
        pd.testing.assert_frame_equal(inc.corrupted_X, corrupted_snapshot)
        self.assertEqual(self.artifact.model_hash, model_hash_before)
        np.testing.assert_allclose(
            predict_with_frozen_model(self.artifact, self.splits.X_test),
            clean_preds_before,
        )

        self.assertEqual(ev.recommendation_outcome, "recommended_recovery")
        self.assertEqual(ev.recommended_candidate_id, "unit_conversion_quintal_to_kg")
        rec_entry = next(
            c for c in ev.candidate_evaluations if c["candidate_id"] == "unit_conversion_quintal_to_kg"
        )
        self.assertAlmostEqual(rec_entry["metrics"]["recovery_pct"], 100.0, places=4)
        self.assertEqual(ev.detector_scores["column_level"]["precision"], 1.0)
        self.assertEqual(ev.detector_scores["column_level"]["recall"], 1.0)
        self.assertEqual(ev.detector_scores["column_level"]["false_positive_rate"], 0.0)

    def test_unknown_unit_and_harmful_repair_and_unlabelled_outcomes(self) -> None:
        # 1. Unknown unit -> blocked/manual review
        inc_unk = simulate_incident(
            self.splits.X_test,
            self.schema,
            scenario="unit_mismatch",
            feature="avg_nut_weight_g",
            unit_factor=0.05,
            seed=42,
        )
        d_unk = diagnose_batch(inc_unk.corrupted_X, self.artifact, thresholds=self.policy.diagnosis_thresholds)
        c_unk = generate_and_check_repairs(inc_unk.corrupted_X, d_unk, self.artifact, policy=self.policy)
        ev_unk = evaluate_experiment(
            self.artifact, self.splits.X_test, inc_unk.corrupted_X, d_unk, c_unk, y_true=self.splits.y_test, truth=inc_unk.truth
        )
        self.assertEqual(ev_unk.recommendation_outcome, "manual_review_required")
        self.assertIsNone(ev_unk.recommended_candidate_id)

        # 2. Clean control -> no_repair_needed + 0% FPR
        inc_clean = simulate_incident(self.splits.X_test, self.schema, scenario="clean", seed=42)
        d_clean = diagnose_batch(inc_clean.corrupted_X, self.artifact, thresholds=self.policy.diagnosis_thresholds)
        c_clean = generate_and_check_repairs(inc_clean.corrupted_X, d_clean, self.artifact, policy=self.policy)
        ev_clean = evaluate_experiment(
            self.artifact, self.splits.X_test, inc_clean.corrupted_X, d_clean, c_clean, y_true=self.splits.y_test, truth=inc_clean.truth
        )
        self.assertEqual(ev_clean.recommendation_outcome, "no_repair_needed")
        self.assertEqual(ev_clean.detector_scores["column_level"]["false_positive_rate"], 0.0)
        self.assertIsNone(ev_clean.detector_scores["column_level"]["recall"])

        # 3. Unlabelled batch -> never claims accuracy or recovery %
        inc_unit = simulate_incident(
            self.splits.X_test, self.schema, scenario="unit_mismatch", feature="arrivals_kg", unit_factor=0.01, seed=42
        )
        d_u = diagnose_batch(inc_unit.corrupted_X, self.artifact, thresholds=self.policy.diagnosis_thresholds)
        c_u = generate_and_check_repairs(inc_unit.corrupted_X, d_u, self.artifact, policy=self.policy)
        ev_unlabelled = evaluate_experiment(
            self.artifact, self.splits.X_test, inc_unit.corrupted_X, d_u, c_u, y_true=None, truth=None
        )
        self.assertFalse(ev_unlabelled.has_labels)
        self.assertIsNone(ev_unlabelled.clean_metrics)
        self.assertIsNone(ev_unlabelled.corrupted_metrics)
        self.assertEqual(ev_unlabelled.recommendation_outcome, "unlabelled_diagnostics_only")
        for cand in ev_unlabelled.candidate_evaluations:
            self.assertIsNone(cand["metrics"]["mae"])
            self.assertIsNone(cand["metrics"]["recovery_pct"])

        # 4. Harmful policy candidate gets rejected by safety gate (never recommended)
        # Force an unfavorable spike strategy or verify harmful check on missing values if MAE rises
        inc_spk = simulate_incident(
            self.splits.X_test,
            self.schema,
            scenario="numeric_spikes",
            feature="rainfall_7d_mm",
            spike_rate=0.20,
            spike_multiplier=5.0,
            seed=7,
        )
        d_spk = diagnose_batch(inc_spk.corrupted_X, self.artifact, thresholds=self.policy.diagnosis_thresholds)
        c_spk = generate_and_check_repairs(inc_spk.corrupted_X, d_spk, self.artifact, policy=self.policy)
        ev_spk = evaluate_experiment(
            self.artifact, self.splits.X_test, inc_spk.corrupted_X, d_spk, c_spk, y_true=self.splits.y_test, truth=inc_spk.truth
        )
        if ev_spk.recommended_candidate_id is not None:
            rec_c = next(c for c in ev_spk.candidate_evaluations if c["candidate_id"] == ev_spk.recommended_candidate_id)
            self.assertLessEqual(rec_c["metrics"]["mae"], ev_spk.corrupted_metrics["mae"] + 1e-9)

    def test_storage_persistence_exports_and_corrupted_db_recovery(self) -> None:
        inc = simulate_incident(
            self.splits.X_test, self.schema, scenario="unit_mismatch", feature="arrivals_kg", unit_factor=0.01, seed=42
        )
        diag = diagnose_batch(inc.corrupted_X, self.artifact, thresholds=self.policy.diagnosis_thresholds)
        cands = generate_and_check_repairs(inc.corrupted_X, diag, self.artifact, policy=self.policy)
        ev = evaluate_experiment(
            self.artifact, self.splits.X_test, inc.corrupted_X, diag, cands, y_true=self.splits.y_test, truth=inc.truth
        )
        record = build_run_record(
            dataset_hash=self.splits.split_metadata["dataset_hash"],
            model_hash=self.artifact.model_hash,
            model_version=self.artifact.model_version,
            evaluation_split="test",
            seed=42,
            incident_config={"scenario": "unit_mismatch", "target_feature": "arrivals_kg", "severity_label": "0.01x"},
            diagnosis_dict=diag.to_dict(),
            policy_dict=self.policy.to_dict(),
            evaluation_dict=ev.to_dict(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "modelreplay.db"
            rep_dir = tmp_dir / "reports"
            json_path = save_run(record, db_path=db_path, reports_dir=rep_dir)
            self.assertTrue(json_path.exists())

            runs, err = list_runs(db_path=db_path)
            self.assertIsNone(err)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["run_id"], record["run_id"])
            fetched = get_run(record["run_id"], db_path=db_path)
            self.assertIsNotNone(fetched)

            # JSON and CSV exports contain real computed metrics
            json_bytes = export_report_json_bytes(record)
            parsed = json.loads(json_bytes.decode("utf-8"))
            self.assertEqual(parsed["summary"]["recommended_candidate_id"], "unit_conversion_quintal_to_kg")

            csv_bytes = export_report_csv_bytes(record)
            csv_text = csv_bytes.decode("utf-8")
            self.assertIn("unit_conversion_quintal_to_kg", csv_text)

            # Corrupted SQLite file handled gracefully and can be reset
            db_path.write_bytes(b"NOT A SQLITE FILE")
            runs_bad, err_bad = list_runs(db_path=db_path)
            self.assertEqual(runs_bad, [])
            self.assertIsNotNone(err_bad)

            backup = reset_corrupted_db(db_path=db_path)
            self.assertIsNotNone(backup)
            self.assertTrue(backup.exists())
            runs_reset, err_reset = list_runs(db_path=db_path)
            self.assertIsNone(err_reset)
            self.assertEqual(runs_reset, [])

    def test_uploaded_dataset_profile_storage_and_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "modelreplay.db"
            uploads_dir = tmp_dir / "uploads"
            csv_bytes = b"a,b,target\n1,2,3\n4,5,6\n"
            schema_dict_a = self.schema.to_dict()
            schema_dict_b = dict(schema_dict_a, target_column="arrivals_kg")

            rec_a = save_uploaded_dataset(
                file_name="../unsafe/demo.csv",
                csv_bytes=csv_bytes,
                dataset_hash="abcdef0123456789",
                row_count=200,
                column_count=10,
                schema_dict=schema_dict_a,
                seed=42,
                validation_summary={
                    "status": "validated",
                    "completeness": 0.995,
                    "warnings": ["Notice: test warning"],
                },
                db_path=db_path,
                uploads_dir=uploads_dir,
            )
            self.assertEqual(rec_a["file_name"], "demo.csv")
            self.assertEqual(rec_a["validation_summary"]["status"], "validated")
            self.assertEqual(rec_a["validation_summary"]["warnings"], ["Notice: test warning"])
            self.assertEqual(DatasetSchema.from_dict(rec_a["schema"]).target_column, self.schema.target_column)
            self.assertEqual(load_uploaded_dataset_bytes(rec_a, uploads_dir=uploads_dir), csv_bytes)

            rec_b = save_uploaded_dataset(
                file_name="demo_alt_target.csv",
                csv_bytes=csv_bytes,
                dataset_hash="abcdef0123456789",
                row_count=200,
                column_count=10,
                schema_dict=schema_dict_b,
                seed=42,
                db_path=db_path,
                uploads_dir=uploads_dir,
            )
            self.assertNotEqual(rec_a["dataset_id"], rec_b["dataset_id"])
            stored_list, err = list_uploaded_datasets(db_path=db_path)
            self.assertIsNone(err)
            self.assertEqual(len(stored_list), 2)

            touch_uploaded_dataset(rec_a["dataset_id"], db_path=db_path)
            fetched = get_uploaded_dataset(rec_a["dataset_id"], db_path=db_path)
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched["validation_summary"]["completeness"], 0.995)

            # Deleting one profile entry preserves the shared CSV file while the second still references it
            self.assertTrue(delete_uploaded_dataset(rec_b["dataset_id"], db_path=db_path, uploads_dir=uploads_dir))
            self.assertTrue((uploads_dir / "abcdef0123456789.csv").exists())

            # Deleting the last entry removes the CSV file cleanly
            self.assertTrue(delete_uploaded_dataset(rec_a["dataset_id"], db_path=db_path, uploads_dir=uploads_dir))
            self.assertFalse((uploads_dir / "abcdef0123456789.csv").exists())

            with self.assertRaises(StorageError):
                load_uploaded_dataset_bytes({"file_path": "../escape.csv", "file_name": "escape.csv"}, uploads_dir=uploads_dir)

    def test_user_registration_authentication_and_per_user_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "modelreplay.db"
            uploads_dir = tmp_dir / "uploads"
            rep_dir = tmp_dir / "reports"

            with self.assertRaises(AuthError):
                register_user(username="ab", display_name="Short", password="password123", db_path=db_path)
            with self.assertRaises(AuthError):
                register_user(username="alice", display_name="Alice", password="123", db_path=db_path)

            alice = register_user(
                username="Alice",
                display_name="Alice Patel",
                password="secret_alice",
                email="alice@example.com",
                db_path=db_path,
            )
            bob = register_user(
                username="bob",
                display_name="Bob Shah",
                password="secret_bob",
                db_path=db_path,
            )
            self.assertEqual(alice["username"], "alice")
            self.assertNotIn("password_hash", alice)

            with self.assertRaises(AuthError):
                register_user(username="alice", display_name="Duplicate", password="secret_alice", db_path=db_path)
            with self.assertRaises(AuthError):
                authenticate_user(username="alice", password="wrong_password", db_path=db_path)

            authed_alice = authenticate_user(username="ALICE", password="secret_alice", db_path=db_path)
            self.assertEqual(authed_alice["user_id"], alice["user_id"])
            self.assertEqual(get_user_by_id(alice["user_id"], db_path=db_path)["username"], "alice")

            # Scope uploads and runs strictly by user_id
            csv_bytes = b"a,b,target\n1,2,3\n"
            rec_a = save_uploaded_dataset(
                file_name="alice.csv",
                csv_bytes=csv_bytes,
                dataset_hash="1111222233334444",
                row_count=100,
                column_count=3,
                schema_dict=self.schema.to_dict(),
                seed=42,
                user_id=alice["user_id"],
                db_path=db_path,
                uploads_dir=uploads_dir,
            )
            rec_b = save_uploaded_dataset(
                file_name="bob.csv",
                csv_bytes=csv_bytes,
                dataset_hash="1111222233334444",
                row_count=100,
                column_count=3,
                schema_dict=self.schema.to_dict(),
                seed=42,
                user_id=bob["user_id"],
                db_path=db_path,
                uploads_dir=uploads_dir,
            )
            self.assertNotEqual(rec_a["dataset_id"], rec_b["dataset_id"])
            alice_ds, _ = list_uploaded_datasets(db_path=db_path, user_id=alice["user_id"])
            bob_ds, _ = list_uploaded_datasets(db_path=db_path, user_id=bob["user_id"])
            self.assertEqual([d["file_name"] for d in alice_ds], ["alice.csv"])
            self.assertEqual([d["file_name"] for d in bob_ds], ["bob.csv"])
            # Bob cannot delete Alice's profile entry
            self.assertFalse(delete_uploaded_dataset(rec_a["dataset_id"], db_path=db_path, uploads_dir=uploads_dir, user_id=bob["user_id"]))
            self.assertIsNotNone(get_uploaded_dataset(rec_a["dataset_id"], db_path=db_path, user_id=alice["user_id"]))

            # Runs scoped by user_id
            run_a = build_run_record(
                dataset_hash="1111222233334444",
                model_hash="aaaa",
                model_version="v1",
                evaluation_split="test",
                seed=42,
                incident_config={"scenario": "clean", "target_feature": None, "severity_label": "none"},
                diagnosis_dict={"overall_status": "clean"},
                policy_dict={},
                evaluation_dict={"has_labels": False, "recommendation_outcome": "no_repair_needed"},
                user_id=alice["user_id"],
            )
            save_run(run_a, db_path=db_path, reports_dir=rep_dir)
            alice_runs, _ = list_runs(db_path=db_path, user_id=alice["user_id"])
            bob_runs, _ = list_runs(db_path=db_path, user_id=bob["user_id"])
            self.assertEqual(len(alice_runs), 1)
            self.assertEqual(len(bob_runs), 0)

            # Persistent auth session tokens & workspace context survive refresh until explicit logout
            tok = create_auth_session(user_id=alice["user_id"], last_page="Dataset & Baseline", theme="light", db_path=db_path)
            sess = get_auth_session(tok, db_path=db_path)
            self.assertIsNotNone(sess)
            self.assertEqual(sess["user_id"], alice["user_id"])
            update_auth_session_context(
                tok,
                active_dataset_id=rec_a["dataset_id"],
                detail_dataset_id=rec_a["dataset_id"],
                last_page="Profile",
                theme="dark",
                db_path=db_path,
            )
            sess_upd = get_auth_session(tok, db_path=db_path)
            self.assertEqual(sess_upd["active_dataset_id"], rec_a["dataset_id"])
            self.assertEqual(sess_upd["last_page"], "Profile")
            self.assertEqual(sess_upd["theme"], "dark")
            delete_auth_session(tok, db_path=db_path)
            self.assertIsNone(get_auth_session(tok, db_path=db_path))
            self.assertIsNone(get_run(run_a["run_id"], db_path=db_path, user_id=bob["user_id"]))

    def test_dataset_associations_reconciliation_visual_artifacts_and_isolation(self) -> None:
        from contextlib import closing
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "modelreplay.db"
            uploads_dir = tmp_dir / "uploads"
            baselines_dir = tmp_dir / "baselines"
            rep_dir = tmp_dir / "reports"

            user = register_user(username="assoc_user", display_name="Assoc", password="secret123", db_path=db_path)
            uid = user["user_id"]
            csv_bytes = b"a,b,target\n1,2,3\n"
            schema_a = self.schema.to_dict()
            schema_b = dict(schema_a, target_column="arrivals_kg")

            ds1 = save_uploaded_dataset(
                file_name="same_file.csv",
                csv_bytes=csv_bytes,
                dataset_hash="deadbeefcafebabe",
                row_count=200,
                column_count=8,
                schema_dict=schema_a,
                seed=42,
                user_id=uid,
                db_path=db_path,
                uploads_dir=uploads_dir,
            )
            ds2 = save_uploaded_dataset(
                file_name="same_file_alt.csv",
                csv_bytes=csv_bytes,
                dataset_hash="deadbeefcafebabe",
                row_count=200,
                column_count=8,
                schema_dict=schema_b,
                seed=77,
                user_id=uid,
                db_path=db_path,
                uploads_dir=uploads_dir,
            )

            # Create baseline manifest on disk for ds1 without SQLite baseline link yet
            ds1_bdir = baselines_dir / ds1["dataset_id"]
            ds1_bdir.mkdir(parents=True, exist_ok=True)
            (ds1_bdir / "baseline_manifest.json").write_text(
                json.dumps(
                    {
                        "model_hash": "hash_ds1_model",
                        "model_version": "rf-baseline-v1",
                        "created_at": "2026-12-26T01:00:00+00:00",
                        "dataset_hash": "deadbeefcafebabe",
                    }
                ),
                encoding="utf-8",
            )
            link_dataset_baseline(
                ds2["dataset_id"],
                model_hash="hash_ds2_model",
                model_version="rf-baseline-v1",
                created_at="2026-12-26T01:05:00+00:00",
                db_path=db_path,
                user_id=uid,
            )

            # Legacy unlinked run for ds1 (dataset_id="") + explicitly linked run for ds2
            legacy_run_1 = build_run_record(
                dataset_hash="deadbeefcafebabe",
                model_hash="hash_ds1_model",
                model_version="rf-baseline-v1",
                evaluation_split="test",
                seed=42,
                incident_config={"scenario": "unit_mismatch", "target_feature": "arrivals_kg", "severity_label": "0.01x"},
                diagnosis_dict={"overall_status": "incident_detected"},
                policy_dict={},
                evaluation_dict={"has_labels": True, "recommendation_outcome": "recommended_recovery"},
                user_id=uid,
            )
            linked_run_2 = build_run_record(
                dataset_hash="deadbeefcafebabe",
                model_hash="hash_ds2_model",
                model_version="rf-baseline-v1",
                evaluation_split="test",
                seed=77,
                incident_config={"scenario": "missing_values", "target_feature": "Year", "severity_label": "20% missing"},
                diagnosis_dict={"overall_status": "incident_detected"},
                policy_dict={},
                evaluation_dict={"has_labels": True, "recommendation_outcome": "rejected_harmful_or_no_gain"},
                user_id=uid,
                dataset_id=ds2["dataset_id"],
            )
            save_run(legacy_run_1, db_path=db_path, reports_dir=rep_dir)
            save_run(linked_run_2, db_path=db_path, reports_dir=rep_dir)

            res1 = reconcile_dataset_associations(db_path=db_path, baselines_dir=baselines_dir, user_id=uid)
            self.assertEqual(res1["baselines_linked"], 1)
            self.assertEqual(res1["runs_linked"], 1)

            # Re-running reconciliation is idempotent and never duplicates or deletes records
            res2 = reconcile_dataset_associations(db_path=db_path, baselines_dir=baselines_dir, user_id=uid)
            self.assertEqual(res2["baselines_linked"], 0)
            self.assertEqual(res2["runs_linked"], 0)

            with closing(sqlite3.connect(db_path)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM uploaded_datasets").fetchone()[0], 2)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM experiment_runs").fetchone()[0], 2)

            ds1_refreshed = get_uploaded_dataset(ds1["dataset_id"], db_path=db_path, user_id=uid)
            ds2_refreshed = get_uploaded_dataset(ds2["dataset_id"], db_path=db_path, user_id=uid)
            self.assertEqual(ds1_refreshed["baseline_model_hash"], "hash_ds1_model")

            all_ds, _ = list_uploaded_datasets(db_path=db_path, user_id=uid)
            all_runs, _ = list_runs(db_path=db_path, user_id=uid)
            ds1_runs = filter_runs_for_dataset(ds1_refreshed, all_runs, all_user_datasets=all_ds)
            ds2_runs = filter_runs_for_dataset(ds2_refreshed, all_runs, all_user_datasets=all_ds)
            self.assertEqual([r["run_id"] for r in ds1_runs], [legacy_run_1["run_id"]])
            self.assertEqual([r["run_id"] for r in ds2_runs], [linked_run_2["run_id"]])

            # Re-saving ds1 metadata preserves baseline association
            ds1_resaved = save_uploaded_dataset(
                file_name="same_file.csv",
                csv_bytes=csv_bytes,
                dataset_hash="deadbeefcafebabe",
                row_count=200,
                column_count=8,
                schema_dict=schema_a,
                seed=42,
                user_id=uid,
                db_path=db_path,
                uploads_dir=uploads_dir,
            )
            self.assertEqual(ds1_resaved["baseline_model_hash"], "hash_ds1_model")

            # Visual artifacts persistence
            save_run_visual_artifacts(
                legacy_run_1["run_id"],
                {"n_total_rows": 40, "n_mutated_rows": 10, "clean_predictions": [100.0, 200.0]},
                user_id=uid,
                dataset_id=ds1["dataset_id"],
                db_path=db_path,
            )
            vis = get_run_visual_artifacts(legacy_run_1["run_id"], db_path=db_path, user_id=uid)
            self.assertIsNotNone(vis)
            self.assertEqual(vis["n_mutated_rows"], 10)

            # Session persists detail_dataset_id and detail_run_id cleanly
            tok = create_auth_session(user_id=uid, last_page="Profile", theme="light", db_path=db_path)
            update_auth_session_context(
                tok,
                active_dataset_id=ds1["dataset_id"],
                detail_dataset_id=ds1["dataset_id"],
                detail_run_id=legacy_run_1["run_id"],
                last_page="Profile",
                theme="dark",
                db_path=db_path,
            )
            sess = get_auth_session(tok, db_path=db_path)
            self.assertEqual(sess["detail_dataset_id"], ds1["dataset_id"])
            self.assertEqual(sess["detail_run_id"], legacy_run_1["run_id"])


if __name__ == "__main__":
    unittest.main()
