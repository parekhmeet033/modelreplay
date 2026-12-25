"""Unit tests for deterministic incident simulation and truth-blind diagnosis."""

from __future__ import annotations

import inspect
import unittest

import numpy as np
import pandas as pd

from modelreplay.baseline import train_baseline_model
from modelreplay.data import DEFAULT_SCHEMA_PATH, load_schema, split_dataset
from modelreplay.diagnosis import diagnose_batch
from modelreplay.incidents import IncidentConfigError, simulate_incident
from scripts.generate_demo import generate_coconut_market_dataset


class TestIncidentsAndDiagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = load_schema(DEFAULT_SCHEMA_PATH)
        cls.df = generate_coconut_market_dataset(n_rows=400, seed=42)
        cls.splits = split_dataset(cls.df, cls.schema, seed=42)
        cls.artifact = train_baseline_model(cls.splits, cls.schema, seed=42, n_estimators=60)

    def test_simulator_determinism_and_immutability(self) -> None:
        orig_X = self.splits.X_test.copy(deep=True)
        for scenario, kwargs in [
            ("clean", {}),
            ("missing_values", {"feature": "arrivals_kg", "missing_rate": 0.25}),
            ("unit_mismatch", {"feature": "arrivals_kg", "unit_factor": 0.01}),
            ("numeric_spikes", {"feature": "copra_moisture_pct", "spike_rate": 0.15, "spike_multiplier": 8.0}),
        ]:
            r1 = simulate_incident(self.splits.X_test, self.schema, scenario=scenario, seed=99, **kwargs)
            r2 = simulate_incident(self.splits.X_test, self.schema, scenario=scenario, seed=99, **kwargs)
            pd.testing.assert_frame_equal(r1.corrupted_X, r2.corrupted_X)
            self.assertEqual(r1.truth, r2.truth)
            # Clean original untouched
            pd.testing.assert_frame_equal(self.splits.X_test, orig_X)

            # Non-target columns untouched
            target_feat = r1.truth.target_feature
            for col in orig_X.columns:
                if col != target_feat:
                    pd.testing.assert_series_equal(r1.corrupted_X[col], orig_X[col], check_index=False)

    def test_simulator_rejects_invalid_configs_and_immutable_fields(self) -> None:
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="missing_values", feature="modal_price")
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="missing_values", feature="date")
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="missing_values", feature="market")
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="unknown_scenario", feature="arrivals_kg")
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="missing_values", feature="arrivals_kg", missing_rate=0.0)
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="unit_mismatch", feature="arrivals_kg", unit_factor=1.0)
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="unit_mismatch", feature="arrivals_kg", unit_factor=-5.0)
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test, self.schema, scenario="numeric_spikes", feature="arrivals_kg", spike_multiplier=1.2)
        with self.assertRaises(IncidentConfigError):
            simulate_incident(self.splits.X_test.iloc[:0], self.schema, scenario="clean")

    def test_detector_has_no_truth_parameter_and_clean_control_has_zero_fp(self) -> None:
        sig = inspect.signature(diagnose_batch)
        self.assertNotIn("truth", sig.parameters)
        self.assertNotIn("incident_truth", sig.parameters)
        self.assertNotIn("y_true", sig.parameters)

        clean_val = diagnose_batch(self.splits.X_val, self.artifact)
        self.assertEqual(clean_val.flagged_features, [])
        self.assertIn(clean_val.overall_status, ("clean", "benign_drift"))

        clean_test = diagnose_batch(self.splits.X_test, self.artifact)
        self.assertEqual(clean_test.flagged_features, [])
        self.assertIn(clean_test.overall_status, ("clean", "benign_drift"))

    def test_diagnosis_identifies_all_three_failures_and_unknown_units(self) -> None:
        # 1. Missing values
        inc_miss = simulate_incident(
            self.splits.X_test, self.schema, scenario="missing_values", feature="arrivals_kg", missing_rate=0.30, seed=42
        )
        d_miss = diagnose_batch(inc_miss.corrupted_X, self.artifact)
        self.assertIn("arrivals_kg", d_miss.flagged_features)
        f_miss = next(f for f in d_miss.feature_findings if f.feature == "arrivals_kg")
        self.assertEqual(f_miss.suspected_cause, "missing_values")

        # 2. Known unit mismatch (quintal -> kg)
        inc_unit = simulate_incident(
            self.splits.X_test, self.schema, scenario="unit_mismatch", feature="arrivals_kg", unit_factor=0.01, seed=42
        )
        d_unit = diagnose_batch(inc_unit.corrupted_X, self.artifact)
        self.assertIn("arrivals_kg", d_unit.flagged_features)
        f_unit = next(f for f in d_unit.feature_findings if f.feature == "arrivals_kg")
        self.assertEqual(f_unit.suspected_cause, "known_unit_mismatch")
        self.assertIsNotNone(f_unit.matched_unit_rule)
        self.assertEqual(f_unit.matched_unit_rule["name"], "quintal_to_kg")

        # 3. Unknown unit mismatch (unverified factor on avg_nut_weight_g)
        inc_unk = simulate_incident(
            self.splits.X_test, self.schema, scenario="unit_mismatch", feature="avg_nut_weight_g", unit_factor=0.05, seed=42
        )
        d_unk = diagnose_batch(inc_unk.corrupted_X, self.artifact)
        self.assertEqual(d_unk.overall_status, "manual_review_required")
        f_unk = next(f for f in d_unk.feature_findings if f.feature == "avg_nut_weight_g")
        self.assertEqual(f_unk.suspected_cause, "unknown_unit_or_major_shift")
        self.assertTrue(f_unk.requires_manual_review)

        # 4. Numeric spikes
        inc_spk = simulate_incident(
            self.splits.X_test, self.schema, scenario="numeric_spikes", feature="copra_moisture_pct", spike_rate=0.20, spike_multiplier=8.0, seed=42
        )
        d_spk = diagnose_batch(inc_spk.corrupted_X, self.artifact)
        self.assertIn("copra_moisture_pct", d_spk.flagged_features)
        f_spk = next(f for f in d_spk.feature_findings if f.feature == "copra_moisture_pct")
        self.assertEqual(f_spk.suspected_cause, "numeric_spikes")

    def test_diagnosis_handles_unexpected_and_missing_columns(self) -> None:
        modified = self.splits.X_test.copy(deep=True)
        modified["unexpected_extra_col"] = 123
        d_extra = diagnose_batch(modified, self.artifact)
        self.assertIn("unexpected_extra_col", d_extra.unexpected_columns)

        broken = self.splits.X_test.drop(columns=["arrivals_kg"]).copy(deep=True)
        d_missing = diagnose_batch(broken, self.artifact)
        self.assertEqual(d_missing.overall_status, "schema_invalid")
        self.assertIn("arrivals_kg", d_missing.missing_required_columns)


if __name__ == "__main__":
    unittest.main()
