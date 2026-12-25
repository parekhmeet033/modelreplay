"""Data ingestion, schema validation, profiling, and leakage-free splitting."""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "config" / "schema.json"


class DataValidationError(ValueError):
    """Raised when an input CSV or DataFrame fails schema or integrity checks."""


@dataclass
class DatasetSchema:
    dataset_name: str
    target_column: str
    target_unit: str
    date_column: str | None
    id_columns: list[str]
    excluded_leakage_columns: list[str]
    group_imputation_keys: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    feature_specs: dict[str, dict[str, Any]]
    target_spec: dict[str, Any]
    is_custom_inferred: bool = False

    @property
    def model_input_columns(self) -> list[str]:
        cols = list(self.numeric_features) + list(self.categorical_features)
        if self.date_column and self.date_column not in cols:
            cols = [self.date_column] + cols
        return cols

    @property
    def eligible_simulation_features(self) -> list[str]:
        """Numeric features eligible for incident simulation (excludes target, ID, date)."""
        excluded = {self.target_column} | set(self.id_columns)
        if self.date_column:
            excluded.add(self.date_column)
        return [
            col
            for col in self.numeric_features
            if col not in excluded and not self.feature_specs.get(col, {}).get("immutable", False)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "target_column": self.target_column,
            "target_unit": self.target_unit,
            "date_column": self.date_column,
            "id_columns": list(self.id_columns),
            "excluded_leakage_columns": list(self.excluded_leakage_columns),
            "group_imputation_keys": list(self.group_imputation_keys),
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "feature_specs": self.feature_specs,
            "target_spec": self.target_spec,
            "is_custom_inferred": self.is_custom_inferred,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DatasetSchema":
        """Reconstruct a DatasetSchema from a serialized dictionary."""
        return cls(
            dataset_name=str(raw["dataset_name"]),
            target_column=str(raw["target_column"]),
            target_unit=str(raw.get("target_unit", "units")),
            date_column=raw.get("date_column"),
            id_columns=list(raw.get("id_columns", [])),
            excluded_leakage_columns=list(raw.get("excluded_leakage_columns", [])),
            group_imputation_keys=list(raw.get("group_imputation_keys", [])),
            numeric_features=list(raw.get("numeric_features", [])),
            categorical_features=list(raw.get("categorical_features", [])),
            feature_specs=dict(raw.get("feature_specs", {})),
            target_spec=dict(raw.get("target_spec", {})),
            is_custom_inferred=bool(raw.get("is_custom_inferred", False)),
        )


@dataclass
class DatasetSplits:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    split_metadata: dict[str, Any] = field(default_factory=dict)


def load_schema(schema_path: Path | str = DEFAULT_SCHEMA_PATH) -> DatasetSchema:
    """Load the structured schema manifest from JSON."""
    path = Path(schema_path)
    if not path.exists():
        raise FileNotFoundError(f"Schema manifest not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    features = raw.get("features", {})
    date_col = raw.get("date_column")
    numeric_features = [
        name
        for name, spec in features.items()
        if spec.get("dtype") == "numeric" and name != date_col
    ]
    categorical_features = [
        name
        for name, spec in features.items()
        if spec.get("dtype") == "categorical" and name != date_col
    ]
    return DatasetSchema(
        dataset_name=raw.get("dataset_name", "dataset"),
        target_column=raw["target_column"],
        target_unit=raw.get("target_unit", "units"),
        date_column=date_col,
        id_columns=list(raw.get("id_columns", [])),
        excluded_leakage_columns=list(raw.get("excluded_leakage_columns", [])),
        group_imputation_keys=list(raw.get("group_imputation_keys", [])),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        feature_specs=features,
        target_spec=dict(raw.get("target", {})),
        is_custom_inferred=False,
    )


def compute_dataframe_hash(df: pd.DataFrame) -> str:
    """Compute a stable SHA-256 fingerprint for a DataFrame."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()[:16]


def _check_raw_header_duplicates(text_head: str) -> None:
    first_line = text_head.splitlines()[0] if text_head.splitlines() else ""
    if not first_line.strip():
        return
    headers = next(csv.reader([first_line]), [])
    seen: set[str] = set()
    dups: list[str] = []
    for h in headers:
        if h in seen and h not in dups:
            dups.append(h)
        seen.add(h)
    if dups:
        raise DataValidationError(f"CSV contains duplicate column names: {dups}")


def load_csv_source(source: Path | str | bytes | io.IOBase) -> pd.DataFrame:
    """Safely read CSV bytes, stream, or path into a DataFrame."""
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise DataValidationError(f"CSV file does not exist: {path}")
            if path.stat().st_size == 0:
                raise DataValidationError("Uploaded CSV file is empty (0 bytes).")
            raw_bytes = path.read_bytes()
        elif isinstance(source, bytes):
            raw_bytes = source
        else:
            pos = source.tell() if hasattr(source, "tell") else None
            raw = source.read()
            raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
            if pos is not None and hasattr(source, "seek"):
                source.seek(pos)

        if not raw_bytes or len(raw_bytes.strip()) == 0:
            raise DataValidationError("Uploaded CSV file is empty.")
        text = raw_bytes.decode("utf-8")
        _check_raw_header_duplicates(text)
        df = pd.read_csv(io.StringIO(text))
    except DataValidationError:
        raise
    except UnicodeDecodeError as exc:
        raise DataValidationError(f"CSV file could not be decoded as UTF-8 text: {exc}") from exc
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("CSV file contains no columns or rows.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"CSV file could not be parsed: {exc}") from exc
    except Exception as exc:
        raise DataValidationError(f"Failed to read CSV file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DataValidationError("CSV file contains zero data rows or columns.")
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        raise DataValidationError(f"CSV contains duplicate column names: {dups}")
    return df


def build_runtime_schema_from_df(
    df: pd.DataFrame,
    target_column: str,
    date_column: str | None = None,
    base_schema: DatasetSchema | None = None,
    dataset_name: str = "uploaded_dataset",
) -> DatasetSchema:
    """Resolve coconut schema or infer a clean runtime schema for uploaded CSVs."""
    if base_schema is not None:
        required_features = set(base_schema.numeric_features) | set(base_schema.categorical_features)
        if (
            target_column == base_schema.target_column
            and required_features.issubset(set(df.columns))
            and (base_schema.date_column is None or base_schema.date_column in df.columns)
        ):
            return base_schema

    if target_column not in df.columns:
        raise DataValidationError(f"Selected target column '{target_column}' was not found in CSV.")

    excluded = set(base_schema.excluded_leakage_columns) if base_schema else set()
    id_cols = [c for c in ["record_id", "id", "row_id"] if c in df.columns and c != target_column]
    excluded.update(id_cols)

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    feature_specs: dict[str, dict[str, Any]] = {}

    if date_column:
        if date_column not in df.columns:
            raise DataValidationError(f"Selected date column '{date_column}' was not found in CSV.")
        if date_column == target_column:
            raise DataValidationError("Date column cannot be the same as the target column.")
        feature_specs[date_column] = {
            "dtype": "date",
            "required": True,
            "immutable": True,
            "unit": "ISO-8601",
            "description": "Uploaded dataset date column.",
        }

    for col in df.columns:
        if col == target_column or col == date_column or col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_features.append(col)
            feature_specs[col] = {
                "dtype": "numeric",
                "required": True,
                "immutable": False,
                "unit": "units",
                "known_unit_conversions": [],
                "description": f"Numeric feature '{col}' inferred from uploaded CSV.",
            }
        else:
            categorical_features.append(col)
            allowed = sorted(df[col].dropna().astype(str).unique().tolist())[:50]
            feature_specs[col] = {
                "dtype": "categorical",
                "required": True,
                "immutable": False,
                "allowed_values": allowed,
                "description": f"Categorical feature '{col}' inferred from uploaded CSV.",
            }

    if not numeric_features and not categorical_features:
        raise DataValidationError("Dataset must contain at least one usable feature column.")

    group_keys = [c for c in categorical_features[:2]]
    return DatasetSchema(
        dataset_name=dataset_name,
        target_column=target_column,
        target_unit="units",
        date_column=date_column,
        id_columns=id_cols,
        excluded_leakage_columns=sorted(excluded - set(id_cols)),
        group_imputation_keys=group_keys,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        feature_specs=feature_specs,
        target_spec={"name": target_column, "dtype": "numeric"},
        is_custom_inferred=True,
    )


def validate_dataset(
    df: pd.DataFrame,
    schema: DatasetSchema,
    min_rows: int = 60,
    require_target: bool = True,
    strict_date_order: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate headers, types, finiteness, target, date ordering, and return clean copy."""
    if df is None or df.empty:
        raise DataValidationError("Dataset is empty.")

    working = df.copy(deep=True)
    warnings: list[str] = []

    required_cols = list(schema.numeric_features) + list(schema.categorical_features)
    if schema.date_column:
        required_cols.append(schema.date_column)
    if require_target:
        required_cols.append(schema.target_column)

    missing_cols = [c for c in required_cols if c not in working.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required columns for schema '{schema.dataset_name}': {missing_cols}"
        )

    if len(working) < min_rows:
        raise DataValidationError(
            f"Dataset has {len(working)} rows; at least {min_rows} rows are required for reliable train/val/test splitting."
        )

    excluded_found = [
        c for c in schema.excluded_leakage_columns + schema.id_columns if c in working.columns
    ]
    if excluded_found:
        warnings.append(
            f"Excluded non-model/leakage columns from features: {excluded_found}"
        )

    # Validate target column
    if require_target:
        target_series = pd.to_numeric(working[schema.target_column], errors="coerce")
        if target_series.isna().any():
            n_bad = int(target_series.isna().sum())
            raise DataValidationError(
                f"Target column '{schema.target_column}' has {n_bad} missing or non-numeric values."
            )
        if not np.isfinite(target_series.to_numpy(dtype=float)).all():
            raise DataValidationError(
                f"Target column '{schema.target_column}' contains infinite values."
            )
        working[schema.target_column] = target_series.astype(float)

    # Validate numeric features
    for col in schema.numeric_features:
        raw_non_null = working[col].notna().sum()
        coerced = pd.to_numeric(working[col], errors="coerce")
        coerced_non_null = coerced.notna().sum()
        if coerced_non_null < raw_non_null:
            n_bad = int(raw_non_null - coerced_non_null)
            raise DataValidationError(
                f"Numeric column '{col}' contains {n_bad} non-numeric entries."
            )
        non_na_vals = coerced.dropna().to_numpy(dtype=float)
        if len(non_na_vals) == 0:
            raise DataValidationError(f"Numeric column '{col}' is entirely missing.")
        if not np.isfinite(non_na_vals).all():
            raise DataValidationError(f"Numeric column '{col}' contains +/-inf values.")
        working[col] = coerced.astype(float)

    # Validate categorical features
    for col in schema.categorical_features:
        if working[col].dropna().empty:
            raise DataValidationError(f"Categorical column '{col}' is entirely missing.")
        non_null_mask = working[col].notna()
        working.loc[non_null_mask, col] = working.loc[non_null_mask, col].astype(str).str.strip()

    # Validate date column & chronological order
    date_ordered = True
    if schema.date_column:
        parsed_dates = pd.to_datetime(working[schema.date_column], errors="coerce")
        if parsed_dates.isna().any():
            n_bad = int(parsed_dates.isna().sum())
            raise DataValidationError(
                f"Date column '{schema.date_column}' has {n_bad} invalid or missing date values."
            )
        date_ordered = bool(parsed_dates.is_monotonic_increasing)
        if not date_ordered:
            if strict_date_order:
                raise DataValidationError(
                    f"Date column '{schema.date_column}' is not chronologically ordered."
                )
            warnings.append(
                f"Rows in '{schema.date_column}' were not chronologically sorted; working copy sorted for temporal splitting without modifying source."
            )
            working["_parsed_date_sort"] = parsed_dates
            working = working.sort_values("_parsed_date_sort", kind="mergesort").drop(
                columns=["_parsed_date_sort"]
            ).reset_index(drop=True)
        else:
            working = working.reset_index(drop=True)
        # Normalize date representation cleanly to ISO YYYY-MM-DD strings when date-like
        working[schema.date_column] = pd.to_datetime(working[schema.date_column]).dt.strftime("%Y-%m-%d")
    else:
        working = working.reset_index(drop=True)

    info = {
        "row_count": int(len(working)),
        "column_count": int(len(working.columns)),
        "dataset_hash": compute_dataframe_hash(df),
        "excluded_columns_detected": excluded_found,
        "date_was_already_ordered": date_ordered,
        "warnings": warnings,
    }
    return working, info


def split_dataset(
    df: pd.DataFrame,
    schema: DatasetSchema,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    seed: int = 42,
    min_split_rows: int = 10,
) -> DatasetSplits:
    """Split clean validated dataset into disjoint train, validation, and test sets."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0.")

    n = len(df)
    if n < min_split_rows * 3:
        raise DataValidationError(
            f"Need at least {min_split_rows * 3} rows for train/val/test splits, got {n}."
        )

    clean_df, val_info = validate_dataset(df, schema, min_rows=min_split_rows * 3, require_target=True)

    if schema.date_column:
        dates = pd.to_datetime(clean_df[schema.date_column])
        train_end = int(round(n * train_ratio))
        val_end = int(round(n * (train_ratio + val_ratio)))

        # Avoid splitting identical dates across boundaries where possible
        while train_end < n - 2 * min_split_rows and dates.iloc[train_end] == dates.iloc[train_end - 1]:
            train_end += 1
        while val_end < n - min_split_rows and dates.iloc[val_end] == dates.iloc[val_end - 1]:
            val_end += 1

        train_df = clean_df.iloc[:train_end].copy(deep=True).reset_index(drop=True)
        val_df = clean_df.iloc[train_end:val_end].copy(deep=True).reset_index(drop=True)
        test_df = clean_df.iloc[val_end:].copy(deep=True).reset_index(drop=True)
        split_method = "chronological"
        split_dates = {
            "train": [str(train_df[schema.date_column].iloc[0]), str(train_df[schema.date_column].iloc[-1])],
            "validation": [str(val_df[schema.date_column].iloc[0]), str(val_df[schema.date_column].iloc[-1])],
            "test": [str(test_df[schema.date_column].iloc[0]), str(test_df[schema.date_column].iloc[-1])],
        }
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        train_end = int(round(n * train_ratio))
        val_end = int(round(n * (train_ratio + val_ratio)))
        train_df = clean_df.iloc[perm[:train_end]].copy(deep=True).reset_index(drop=True)
        val_df = clean_df.iloc[perm[train_end:val_end]].copy(deep=True).reset_index(drop=True)
        test_df = clean_df.iloc[perm[val_end:]].copy(deep=True).reset_index(drop=True)
        split_method = "seeded_random"
        split_dates = {}

    if min(len(train_df), len(val_df), len(test_df)) < min_split_rows:
        raise DataValidationError(
            f"Split produced too few rows (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})."
        )

    feature_cols = schema.model_input_columns
    target_col = schema.target_column

    return DatasetSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        X_train=train_df[feature_cols].copy(deep=True),
        y_train=train_df[target_col].copy(deep=True),
        X_val=val_df[feature_cols].copy(deep=True),
        y_val=val_df[target_col].copy(deep=True),
        X_test=test_df[feature_cols].copy(deep=True),
        y_test=test_df[target_col].copy(deep=True),
        split_metadata={
            "split_method": split_method,
            "seed": seed,
            "ratios": {"train": train_ratio, "validation": val_ratio, "test": test_ratio},
            "row_counts": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
            "date_ranges": split_dates,
            "dataset_hash": val_info["dataset_hash"],
            "warnings": val_info["warnings"],
        },
    )


def summarize_dataframe(df: pd.DataFrame, schema: DatasetSchema | None = None) -> pd.DataFrame:
    """Create a human-readable column summary table for UI preview."""
    rows = []
    for col in df.columns:
        series = df[col]
        missing_cnt = int(series.isna().sum())
        missing_pct = round(100.0 * missing_cnt / max(len(df), 1), 2)
        role = "feature"
        unit = ""
        if schema is not None:
            if col == schema.target_column:
                role = "target"
                unit = schema.target_unit
            elif col == schema.date_column:
                role = "date (immutable)"
                unit = "ISO-8601"
            elif col in schema.excluded_leakage_columns or col in schema.id_columns:
                role = "excluded"
            else:
                unit = str(schema.feature_specs.get(col, {}).get("unit", ""))

        if pd.api.types.is_numeric_dtype(series):
            clean_vals = series.dropna()
            summary = (
                f"median={clean_vals.median():.2f}, range=[{clean_vals.min():.2f}, {clean_vals.max():.2f}]"
                if len(clean_vals) > 0
                else "all missing"
            )
            col_type = "numeric"
        else:
            n_unique = int(series.nunique(dropna=True))
            top = str(series.mode(dropna=True).iloc[0]) if not series.dropna().empty else "N/A"
            summary = f"{n_unique} unique (top: {top})"
            col_type = "date" if (schema and col == schema.date_column) else "categorical"

        rows.append(
            {
                "column": col,
                "role": role,
                "type": col_type,
                "unit": unit or "-",
                "missing_count": missing_cnt,
                "missing_pct": missing_pct,
                "summary": summary,
            }
        )
    return pd.DataFrame(rows)


def build_reference_profile(X_train: pd.DataFrame, schema: DatasetSchema) -> dict[str, Any]:
    """Build reference statistics strictly from clean training features."""
    numeric_profiles: dict[str, dict[str, Any]] = {}
    for col in schema.numeric_features:
        series = pd.to_numeric(X_train[col], errors="coerce")
        non_null = series.dropna().to_numpy(dtype=float)
        if len(non_null) == 0:
            raise DataValidationError(f"Training feature '{col}' has zero valid numeric observations.")
        q01, q05, q25, q50, q75, q95, q99 = np.quantile(
            non_null, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
        )
        mad = float(np.median(np.abs(non_null - q50)))
        iqr = float(q75 - q25)
        spec = schema.feature_specs.get(col, {})
        numeric_profiles[col] = {
            "count": int(len(series)),
            "valid_count": int(len(non_null)),
            "missing_rate": float(series.isna().mean()),
            "mean": float(np.mean(non_null)),
            "std": float(np.std(non_null, ddof=1)) if len(non_null) > 1 else 0.0,
            "min": float(np.min(non_null)),
            "q01": float(q01),
            "q05": float(q05),
            "q25": float(q25),
            "median": float(q50),
            "q75": float(q75),
            "q95": float(q95),
            "q99": float(q99),
            "max": float(np.max(non_null)),
            "iqr": iqr,
            "mad": mad,
            "unit": spec.get("unit", "units"),
            "schema_min": spec.get("min"),
            "schema_max": spec.get("max"),
            "known_unit_conversions": spec.get("known_unit_conversions", []),
            # Stored strictly from training split for two-sample KS tests
            "reference_sample": [float(v) for v in non_null[:5000]],
        }

    categorical_profiles: dict[str, dict[str, Any]] = {}
    for col in schema.categorical_features:
        series = X_train[col].dropna().astype(str)
        mode_val = str(series.mode().iloc[0]) if not series.empty else ""
        freq = series.value_counts(normalize=True).to_dict()
        spec = schema.feature_specs.get(col, {})
        categorical_profiles[col] = {
            "count": int(len(X_train[col])),
            "missing_rate": float(X_train[col].isna().mean()),
            "mode": mode_val,
            "categories": sorted(series.unique().tolist()),
            "frequencies": {str(k): float(v) for k, v in freq.items()},
            "allowed_values": list(spec.get("allowed_values", sorted(series.unique().tolist()))),
        }

    # Precompute training-derived grouped medians (e.g. by market+variety, then market)
    group_medians: dict[str, dict[str, Any]] = {}
    valid_group_keys = [k for k in schema.group_imputation_keys if k in X_train.columns]
    if valid_group_keys:
        for col in schema.numeric_features:
            col_groups: dict[str, dict[str, float]] = {}
            if len(valid_group_keys) >= 2:
                g2 = (
                    X_train.dropna(subset=[col] + valid_group_keys[:2])
                    .groupby(valid_group_keys[:2])[col]
                    .median()
                )
                col_groups["pair"] = {
                    f"{idx[0]}||{idx[1]}": float(val) for idx, val in g2.items()
                }
            g1 = (
                X_train.dropna(subset=[col, valid_group_keys[0]])
                .groupby(valid_group_keys[0])[col]
                .median()
            )
            col_groups["primary"] = {str(idx): float(val) for idx, val in g1.items()}
            group_medians[col] = col_groups

    return {
        "row_count": int(len(X_train)),
        "numeric": numeric_profiles,
        "categorical": categorical_profiles,
        "group_keys": valid_group_keys,
        "group_medians": group_medians,
    }


def validate_unlabelled_batch(
    df: pd.DataFrame,
    schema: DatasetSchema,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate an incoming batch without requiring the target column."""
    if df is None or df.empty:
        raise DataValidationError("Incoming batch is empty.")
    working = df.copy(deep=True)
    required_features = list(schema.numeric_features) + list(schema.categorical_features)
    if schema.date_column:
        required_features.append(schema.date_column)
    missing = [c for c in required_features if c not in working.columns]
    if missing:
        raise DataValidationError(f"Batch is missing required feature columns: {missing}")

    has_target = schema.target_column in working.columns
    if has_target and working[schema.target_column].isna().all():
        has_target = False

    return working, {
        "row_count": int(len(working)),
        "has_labels": bool(has_target),
        "dataset_hash": compute_dataframe_hash(working),
    }
