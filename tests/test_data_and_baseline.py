"""Unit tests for data validation, leakage prevention, splits, and baseline persistence."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from modelreplay.baseline import (
    BaselineArtifactError,
    load_baseline_artifact,
    predict_with_frozen_model,
    save_baseline_artifact,
    train_baseline_model,
)
from modelreplay.data import (
    DEFAULT_SCHEMA_PATH,
    DataValidationError,
    build_runtime_schema_from_df,
    load_csv_source,
    load_schema,
    split_dataset,
    validate_dataset,
    validate_unlabelled_batch,
)
from scripts.generate_demo import generate_coconut_market_dataset


class TestDataAndBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = load_schema(DEFAULT_SCHEMA_PATH)
        cls.demo_df = generate_coconut_market_dataset(n_rows=200, seed=42)

    def test_demo_generator_determinism(self) -> None:
        df1 = generate_coconut_market_dataset(n_rows=120, seed=7)
        df2 = generate_coconut_market_dataset(n_rows=120, seed=7)
        pd.testing.assert_frame_equal(df1, df2)

    def test_invalid_csv_sources_rejected(self) -> None:
        with self.assertRaises(DataValidationError):
            load_csv_source(b"")
        with self.assertRaises(DataValidationError):
            load_csv_source(b"   \n  ")
        with self.assertRaises(DataValidationError):
            load_csv_source(b"a,a,b\n1,2,3\n")
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = Path(tmp) / "empty.csv"
            empty_path.write_bytes(b"")
            with self.assertRaises(DataValidationError):
                load_csv_source(empty_path)
            missing_path = Path(tmp) / "does_not_exist.csv"
            with self.assertRaises(DataValidationError):
                load_csv_source(missing_path)

    def test_validation_rejects_bad_rows_columns_types_and_inf(self) -> None:
        # Missing required column
        bad = self.demo_df.drop(columns=["arrivals_kg"])
        with self.assertRaises(DataValidationError):
            validate_dataset(bad, self.schema)

        # Too few rows
        with self.assertRaises(DataValidationError):
            validate_dataset(self.demo_df.iloc[:20], self.schema, min_rows=60)

        # Non-numeric target
        bad_target = self.demo_df.copy(deep=True)
        bad_target.loc[5, "modal_price"] = np.nan
        with self.assertRaises(DataValidationError):
            validate_dataset(bad_target, self.schema)

        # Infinite numeric feature
        bad_inf = self.demo_df.copy(deep=True)
        bad_inf.loc[2, "arrivals_kg"] = np.inf
        with self.assertRaises(DataValidationError):
            validate_dataset(bad_inf, self.schema)

        # Non-numeric value in numeric column
        bad_str = self.demo_df.copy(deep=True)
        bad_str["arrivals_kg"] = bad_str["arrivals_kg"].astype(object)
        bad_str.loc[3, "arrivals_kg"] = "invalid_number"
        with self.assertRaises(DataValidationError):
            validate_dataset(bad_str, self.schema)

        # Invalid date
        bad_date = self.demo_df.copy(deep=True)
        bad_date.loc[4, "date"] = "not-a-date"
        with self.assertRaises(DataValidationError):
            validate_dataset(bad_date, self.schema)

    def test_date_ordering_and_chronological_disjoint_split(self) -> None:
        shuffled = self.demo_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
        with self.assertRaises(DataValidationError):
            validate_dataset(shuffled, self.schema, strict_date_order=True)

        orig_copy = shuffled.copy(deep=True)
        splits = split_dataset(shuffled, self.schema, seed=42)
        # Original input DataFrame was never mutated
        pd.testing.assert_frame_equal(shuffled, orig_copy)

        self.assertEqual(splits.split_metadata["split_method"], "chronological")
        self.assertEqual(
            len(splits.train_df) + len(splits.val_df) + len(splits.test_df),
            len(self.demo_df),
        )
        max_train_date = pd.to_datetime(splits.train_df["date"]).max()
        min_val_date = pd.to_datetime(splits.val_df["date"]).min()
        max_val_date = pd.to_datetime(splits.val_df["date"]).max()
        min_test_date = pd.to_datetime(splits.test_df["date"]).min()
        self.assertLess(max_train_date, min_val_date)
        self.assertLess(max_val_date, min_test_date)

    def test_non_temporal_seeded_split_determinism(self) -> None:
        no_date_df = self.demo_df.drop(columns=["date"]).copy(deep=True)
        custom_schema = build_runtime_schema_from_df(no_date_df, target_column="modal_price", date_column=None)
        s1 = split_dataset(no_date_df, custom_schema, seed=123)
        s2 = split_dataset(no_date_df, custom_schema, seed=123)
        pd.testing.assert_frame_equal(s1.train_df, s2.train_df)
        pd.testing.assert_frame_equal(s1.test_df, s2.test_df)
        self.assertEqual(s1.split_metadata["split_method"], "seeded_random")

    def test_leakage_columns_excluded_and_training_only_fitting(self) -> None:
        df_with_leak = self.demo_df.copy(deep=True)
        # Future/target-derived columns listed in schema.excluded_leakage_columns
        df_with_leak["min_price"] = df_with_leak["modal_price"] - 50.0
        df_with_leak["max_price"] = df_with_leak["modal_price"] + 50.0

        splits = split_dataset(df_with_leak, self.schema, seed=42)
        self.assertNotIn("min_price", splits.X_train.columns)
        self.assertNotIn("max_price", splits.X_train.columns)
        self.assertNotIn("modal_price", splits.X_train.columns)

        # Verify preprocessing/profile does not depend on validation or test distributions
        art1 = train_baseline_model(splits, self.schema, seed=42, n_estimators=40)
        altered_splits = split_dataset(df_with_leak, self.schema, seed=42)
        altered_splits.X_val["arrivals_kg"] = altered_splits.X_val["arrivals_kg"] * 100.0
        altered_splits.X_test["arrivals_kg"] = altered_splits.X_test["arrivals_kg"] * 100.0
        art2 = train_baseline_model(altered_splits, self.schema, seed=42, n_estimators=40)

        self.assertEqual(art1.reference_profile["numeric"]["arrivals_kg"]["median"], art2.reference_profile["numeric"]["arrivals_kg"]["median"])
        np.testing.assert_allclose(
            predict_with_frozen_model(art1, splits.X_test),
            predict_with_frozen_model(art2, splits.X_test),
        )

    def test_unseen_categories_and_trusted_artifact_persistence(self) -> None:
        splits = split_dataset(self.demo_df, self.schema, seed=42)
        art = train_baseline_model(splits, self.schema, seed=42, n_estimators=40)

        # Unseen category should be handled without crashing
        unseen_X = splits.X_test.copy(deep=True)
        unseen_X.loc[0, "market"] = "NeverSeenMarket"
        preds = predict_with_frozen_model(art, unseen_X)
        self.assertTrue(np.isfinite(preds).all())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            art_dir = tmp_dir / "artifacts" / "baseline"
            save_baseline_artifact(art, art_dir)
            loaded = load_baseline_artifact(art_dir, allowed_root=tmp_dir / "artifacts")
            np.testing.assert_allclose(
                predict_with_frozen_model(art, splits.X_test),
                predict_with_frozen_model(loaded, splits.X_test),
            )

            # Tamper bundle -> checksum verification must refuse loading
            bundle = art_dir / "baseline_bundle.joblib"
            bundle.write_bytes(bundle.read_bytes() + b"corrupt")
            with self.assertRaises(BaselineArtifactError):
                load_baseline_artifact(art_dir, allowed_root=tmp_dir / "artifacts")

            # Missing artifact directory
            with self.assertRaises(BaselineArtifactError):
                load_baseline_artifact(tmp_dir / "artifacts" / "missing")

            # Untrusted root outside allowed_root
            with self.assertRaises(BaselineArtifactError):
                load_baseline_artifact(art_dir, allowed_root=tmp_dir / "other_dir")

    def test_unlabelled_batch_validation(self) -> None:
        unlabelled = self.demo_df.drop(columns=["modal_price"]).iloc[:25].copy(deep=True)
        checked, info = validate_unlabelled_batch(unlabelled, self.schema)
        self.assertFalse(info["has_labels"])
        self.assertEqual(info["row_count"], 25)
        self.assertEqual(len(checked), 25)


if __name__ == "__main__":
    unittest.main()
