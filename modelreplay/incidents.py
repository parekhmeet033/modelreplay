"""Deterministic data-quality incident simulator with strict ground-truth separation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from modelreplay.data import DatasetSchema


class IncidentConfigError(ValueError):
    """Raised when an incident configuration is invalid or targets an immutable field."""


VALID_SCENARIOS = ("clean", "missing_values", "unit_mismatch", "numeric_spikes")


@dataclass(frozen=True)
class IncidentTruth:
    """Ground truth for scoring detection only; NEVER pass to diagnosis or repair."""

    scenario: str
    target_feature: str | None
    affected_columns: list[str]
    affected_row_indices: list[int]
    severity_label: str
    parameters: dict[str, Any]
    seed: int
    description: str


@dataclass
class IncidentResult:
    """Container holding the corrupted feature batch separate from ground truth."""

    corrupted_X: pd.DataFrame
    truth: IncidentTruth


def _validate_target_feature(
    X: pd.DataFrame,
    schema: DatasetSchema,
    feature: str | None,
    scenario: str,
) -> str | None:
    if scenario == "clean":
        return None
    if not feature:
        raise IncidentConfigError(f"Scenario '{scenario}' requires a target feature.")
    if feature == schema.target_column:
        raise IncidentConfigError(f"Cannot inject incident into target column '{feature}'.")
    if feature in schema.id_columns or (schema.date_column and feature == schema.date_column):
        raise IncidentConfigError(f"Cannot inject incident into immutable identifier/date column '{feature}'.")
    if feature not in schema.eligible_simulation_features:
        raise IncidentConfigError(
            f"Feature '{feature}' is not an eligible numeric feature for simulation. "
            f"Eligible: {schema.eligible_simulation_features}"
        )
    if feature not in X.columns:
        raise IncidentConfigError(f"Feature '{feature}' not present in held-out DataFrame.")
    return feature


def simulate_incident(
    X: pd.DataFrame,
    schema: DatasetSchema,
    scenario: str,
    feature: str | None = None,
    seed: int = 42,
    missing_rate: float = 0.25,
    unit_factor: float = 0.01,
    unit_affected_fraction: float = 1.0,
    spike_rate: float = 0.15,
    spike_multiplier: float = 10.0,
    spike_direction: str = "high",
) -> IncidentResult:
    """Create an isolated corrupted deep copy of held-out features and separate ground truth."""
    if X is None or X.empty:
        raise IncidentConfigError("Input feature DataFrame is empty.")
    if scenario not in VALID_SCENARIOS:
        raise IncidentConfigError(
            f"Unsupported scenario '{scenario}'. Valid scenarios: {list(VALID_SCENARIOS)}"
        )

    corrupted = X.copy(deep=True).reset_index(drop=True)
    target_col = _validate_target_feature(corrupted, schema, feature, scenario)
    rng = np.random.default_rng(seed)
    n_rows = len(corrupted)

    if scenario == "clean":
        truth = IncidentTruth(
            scenario="clean",
            target_feature=None,
            affected_columns=[],
            affected_row_indices=[],
            severity_label="none",
            parameters={},
            seed=seed,
            description="Clean no-fault control batch (no mutations applied).",
        )
        return IncidentResult(corrupted_X=corrupted, truth=truth)

    assert target_col is not None

    if scenario == "missing_values":
        if not (0.0 < missing_rate <= 0.90):
            raise IncidentConfigError(
                f"missing_rate must be in (0.0, 0.90]; got {missing_rate}."
            )
        valid_indices = np.where(corrupted[target_col].notna())[0]
        if len(valid_indices) == 0:
            raise IncidentConfigError(f"Feature '{target_col}' has no non-null rows to mask.")
        n_affect = max(1, int(round(len(valid_indices) * missing_rate)))
        n_affect = min(n_affect, len(valid_indices))
        chosen = np.sort(rng.choice(valid_indices, size=n_affect, replace=False)).tolist()
        corrupted.loc[chosen, target_col] = np.nan

        truth = IncidentTruth(
            scenario="missing_values",
            target_feature=target_col,
            affected_columns=[target_col],
            affected_row_indices=[int(i) for i in chosen],
            severity_label=f"{missing_rate * 100:.0f}% missing",
            parameters={"missing_rate": float(missing_rate), "n_affected": len(chosen)},
            seed=seed,
            description=f"Masked {len(chosen)}/{n_rows} values in '{target_col}' as NaN.",
        )
        return IncidentResult(corrupted_X=corrupted, truth=truth)

    if scenario == "unit_mismatch":
        if not np.isfinite(unit_factor) or unit_factor <= 0.0 or np.isclose(unit_factor, 1.0):
            raise IncidentConfigError(
                f"unit_factor must be finite, > 0, and != 1.0; got {unit_factor}."
            )
        if not (0.0 < unit_affected_fraction <= 1.0):
            raise IncidentConfigError(
                f"unit_affected_fraction must be in (0.0, 1.0]; got {unit_affected_fraction}."
            )
        valid_indices = np.where(corrupted[target_col].notna())[0]
        if len(valid_indices) == 0:
            raise IncidentConfigError(f"Feature '{target_col}' has no non-null rows for unit shift.")
        if np.isclose(unit_affected_fraction, 1.0):
            chosen = valid_indices.tolist()
        else:
            n_affect = max(1, int(round(len(valid_indices) * unit_affected_fraction)))
            chosen = np.sort(rng.choice(valid_indices, size=n_affect, replace=False)).tolist()

        corrupted.loc[chosen, target_col] = (
            corrupted.loc[chosen, target_col].astype(float) * float(unit_factor)
        )

        truth = IncidentTruth(
            scenario="unit_mismatch",
            target_feature=target_col,
            affected_columns=[target_col],
            affected_row_indices=[int(i) for i in chosen],
            severity_label=f"{unit_factor:g}x scale ({len(chosen)}/{n_rows} rows)",
            parameters={
                "unit_factor": float(unit_factor),
                "unit_affected_fraction": float(unit_affected_fraction),
                "n_affected": len(chosen),
            },
            seed=seed,
            description=(
                f"Scaled '{target_col}' by {unit_factor:g}x on {len(chosen)}/{n_rows} rows."
            ),
        )
        return IncidentResult(corrupted_X=corrupted, truth=truth)

    if scenario == "numeric_spikes":
        if not (0.0 < spike_rate <= 0.50):
            raise IncidentConfigError(
                f"spike_rate must be in (0.0, 0.50]; got {spike_rate}."
            )
        if not np.isfinite(spike_multiplier) or spike_multiplier < 2.0:
            raise IncidentConfigError(
                f"spike_multiplier must be finite and >= 2.0; got {spike_multiplier}."
            )
        if spike_direction not in ("high", "low", "mixed"):
            raise IncidentConfigError(
                f"spike_direction must be 'high', 'low', or 'mixed'; got '{spike_direction}'."
            )

        valid_indices = np.where(corrupted[target_col].notna())[0]
        if len(valid_indices) == 0:
            raise IncidentConfigError(f"Feature '{target_col}' has no non-null rows for spikes.")
        n_affect = max(1, int(round(len(valid_indices) * spike_rate)))
        n_affect = min(n_affect, len(valid_indices))
        chosen = np.sort(rng.choice(valid_indices, size=n_affect, replace=False)).tolist()

        col_vals = corrupted[target_col].dropna().to_numpy(dtype=float)
        ref_scale = max(float(np.median(np.abs(col_vals))), float(np.std(col_vals)), 1.0)
        schema_max = schema.feature_specs.get(target_col, {}).get("max")

        for idx_pos, row_idx in enumerate(chosen):
            orig_val = float(corrupted.loc[row_idx, target_col])
            direction = spike_direction
            if direction == "mixed":
                direction = "high" if (idx_pos % 2 == 0) else "low"
            if direction == "high":
                base = max(abs(orig_val), ref_scale)
                spiked = base * float(spike_multiplier)
                if schema_max is not None and spiked <= float(schema_max):
                    spiked = max(spiked, float(schema_max) * 1.25)
                corrupted.loc[row_idx, target_col] = round(spiked, 4)
            else:
                corrupted.loc[row_idx, target_col] = round(orig_val / float(spike_multiplier), 4)

        truth = IncidentTruth(
            scenario="numeric_spikes",
            target_feature=target_col,
            affected_columns=[target_col],
            affected_row_indices=[int(i) for i in chosen],
            severity_label=f"{spike_rate * 100:.0f}% rows @ {spike_multiplier:g}x ({spike_direction})",
            parameters={
                "spike_rate": float(spike_rate),
                "spike_multiplier": float(spike_multiplier),
                "spike_direction": spike_direction,
                "n_affected": len(chosen),
            },
            seed=seed,
            description=(
                f"Injected {len(chosen)}/{n_rows} deterministic {spike_direction} spikes "
                f"(~{spike_multiplier:g}x) into '{target_col}'."
            ),
        )
        return IncidentResult(corrupted_X=corrupted, truth=truth)

    raise IncidentConfigError(f"Unhandled scenario: {scenario}")
