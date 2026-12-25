"""Validation-tuned safe recovery engine operating on independent batch copies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from modelreplay.baseline import BaselineArtifact, predict_with_frozen_model
from modelreplay.diagnosis import DiagnosisReport, FeatureFinding, diagnose_batch
from modelreplay.incidents import simulate_incident


@dataclass
class RepairCandidateResult:
    candidate_id: str
    strategy_name: str
    target_features: list[str]
    description: str
    applied: bool
    status: str  # "recommended" | "valid_alternative" | "rejected_constraint" | "rejected_harmful" | "blocked_uncertain" | "not_needed"
    recommended: bool
    repaired_X: pd.DataFrame | None
    constraints_passed: bool
    constraint_notes: list[str]
    rows_modified: int
    cells_modified: int
    finite_predictions: bool | None
    prediction_summary: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "strategy_name": self.strategy_name,
            "target_features": self.target_features,
            "description": self.description,
            "applied": self.applied,
            "status": self.status,
            "recommended": self.recommended,
            "constraints_passed": self.constraints_passed,
            "constraint_notes": self.constraint_notes,
            "rows_modified": self.rows_modified,
            "cells_modified": self.cells_modified,
            "finite_predictions": self.finite_predictions,
            "prediction_summary": self.prediction_summary,
            "metrics": self.metrics,
        }


@dataclass
class RepairPolicy:
    """Validation-tuned and frozen repair policy (never tuned on test labels)."""

    policy_version: str
    is_frozen: bool
    preferred_missing_strategy: str
    preferred_spike_strategy: str
    spike_clip_quantiles: tuple[float, float]
    diagnosis_thresholds: dict[str, float]
    validation_tuning_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "is_frozen": self.is_frozen,
            "preferred_missing_strategy": self.preferred_missing_strategy,
            "preferred_spike_strategy": self.preferred_spike_strategy,
            "spike_clip_quantiles": list(self.spike_clip_quantiles),
            "diagnosis_thresholds": self.diagnosis_thresholds,
            "validation_tuning_summary": self.validation_tuning_summary,
        }


def default_repair_policy() -> RepairPolicy:
    return RepairPolicy(
        policy_version="default-frozen-v1",
        is_frozen=True,
        preferred_missing_strategy="grouped_train_median_imputation",
        preferred_spike_strategy="validated_bound_clip",
        spike_clip_quantiles=(0.01, 0.99),
        diagnosis_thresholds={
            "missing_delta_threshold": 0.03,
            "schema_violation_threshold": 0.01,
            "extreme_outlier_threshold": 0.02,
            "ks_material_threshold": 0.35,
            "ks_pvalue_threshold": 0.001,
            "median_shift_threshold": 1.25,
            "log10_ratio_threshold": 0.35,
            "unseen_category_alert_rate": 0.15,
        },
        validation_tuning_summary={"tuned": False, "note": "Default policy before validation tuning."},
    )


def _impute_grouped_train_median(
    df: pd.DataFrame,
    feature: str,
    artifact: BaselineArtifact,
) -> tuple[pd.DataFrame, int]:
    """Impute missing numeric values using strictly training-derived group medians."""
    out = df.copy(deep=True)
    missing_mask = out[feature].isna()
    n_missing = int(missing_mask.sum())
    if n_missing == 0:
        return out, 0

    prof = artifact.reference_profile
    global_median = float(prof["numeric"][feature]["median"])
    group_keys = prof.get("group_keys", [])
    col_groups = prof.get("group_medians", {}).get(feature, {})
    pair_map = col_groups.get("pair", {})
    primary_map = col_groups.get("primary", {})

    for idx in out.index[missing_mask]:
        fill_val = global_median
        if len(group_keys) >= 2 and all(k in out.columns for k in group_keys[:2]):
            pair_key = f"{out.at[idx, group_keys[0]]}||{out.at[idx, group_keys[1]]}"
            if pair_key in pair_map:
                fill_val = pair_map[pair_key]
            elif str(out.at[idx, group_keys[0]]) in primary_map:
                fill_val = primary_map[str(out.at[idx, group_keys[0]])]
        elif len(group_keys) >= 1 and group_keys[0] in out.columns:
            p_key = str(out.at[idx, group_keys[0]])
            if p_key in primary_map:
                fill_val = primary_map[p_key]
        out.at[idx, feature] = fill_val

    return out, n_missing


def _impute_global_train_median_mode(
    df: pd.DataFrame,
    feature: str,
    artifact: BaselineArtifact,
) -> tuple[pd.DataFrame, int]:
    out = df.copy(deep=True)
    missing_mask = out[feature].isna()
    n_missing = int(missing_mask.sum())
    if n_missing == 0:
        return out, 0
    if feature in artifact.reference_profile["numeric"]:
        fill_val = float(artifact.reference_profile["numeric"][feature]["median"])
    else:
        fill_val = str(artifact.reference_profile["categorical"][feature]["mode"])
    out.loc[missing_mask, feature] = fill_val
    return out, n_missing


def _compute_validated_bounds(
    feature: str,
    artifact: BaselineArtifact,
    quantiles: tuple[float, float] = (0.01, 0.99),
) -> tuple[float, float]:
    prof = artifact.reference_profile["numeric"][feature]
    sample = np.asarray(prof["reference_sample"], dtype=float)
    q_low, q_high = np.quantile(sample, quantiles)
    schema_min = prof.get("schema_min")
    schema_max = prof.get("schema_max")

    low = float(q_low)
    high = float(q_high)
    if schema_min is not None:
        low = max(low, float(schema_min))
    if schema_max is not None:
        high = min(high, float(schema_max))
    if low >= high:
        low = float(prof["min"])
        high = float(prof["max"])
    return low, high


def _clip_to_bounds(
    df: pd.DataFrame,
    feature: str,
    low: float,
    high: float,
) -> tuple[pd.DataFrame, int]:
    out = df.copy(deep=True)
    series = pd.to_numeric(out[feature], errors="coerce")
    mask = series.notna() & ((series < low) | (series > high))
    n_mod = int(mask.sum())
    if n_mod > 0:
        out.loc[mask, feature] = series.loc[mask].clip(lower=low, upper=high)
    return out, n_mod


def _replace_outliers_with_median(
    df: pd.DataFrame,
    feature: str,
    low: float,
    high: float,
    artifact: BaselineArtifact,
) -> tuple[pd.DataFrame, int]:
    out = df.copy(deep=True)
    series = pd.to_numeric(out[feature], errors="coerce")
    mask = series.notna() & ((series < low) | (series > high))
    n_mod = int(mask.sum())
    if n_mod > 0:
        out.loc[mask, feature] = np.nan
        out, _ = _impute_grouped_train_median(out, feature, artifact)
    return out, n_mod


def _check_candidate_validity(
    candidate_X: pd.DataFrame,
    original_corrupted_X: pd.DataFrame,
    target_features: list[str],
    artifact: BaselineArtifact,
    allow_all_rows_scaled: bool = False,
) -> tuple[bool, list[str], bool, dict[str, float]]:
    """Verify schema ranges, non-collapse, and finite frozen-model predictions."""
    notes: list[str] = []
    passed = True

    for feat in target_features:
        if feat in artifact.reference_profile["numeric"]:
            prof = artifact.reference_profile["numeric"][feat]
            vals = pd.to_numeric(candidate_X[feat], errors="coerce")
            if vals.isna().mean() > 0.50:
                passed = False
                notes.append(f"Feature '{feat}' still has >50% missing values.")
            finite_vals = vals.dropna().to_numpy(dtype=float)
            if len(finite_vals) == 0 or not np.isfinite(finite_vals).all():
                passed = False
                notes.append(f"Feature '{feat}' contains non-finite values.")
                continue

            schema_min = prof.get("schema_min")
            schema_max = prof.get("schema_max")
            if schema_min is not None:
                below = float(np.mean(finite_vals < float(schema_min)))
                if below > 0.02:
                    passed = False
                    notes.append(f"{below:.1%} of '{feat}' remains below schema_min ({schema_min}).")
            if schema_max is not None:
                above = float(np.mean(finite_vals > float(schema_max)))
                if above > 0.02:
                    passed = False
                    notes.append(f"{above:.1%} of '{feat}' remains above schema_max ({schema_max}).")

            # Prevent silent constant-collapse repairs (e.g. clipping a unit-shifted batch to one bound)
            orig_vals = pd.to_numeric(original_corrupted_X[feat], errors="coerce").dropna().to_numpy(dtype=float)
            if len(orig_vals) >= 10 and not allow_all_rows_scaled:
                unique_ratio = len(np.unique(np.round(finite_vals, 4))) / max(len(finite_vals), 1)
                if unique_ratio < 0.08 and len(np.unique(np.round(orig_vals, 4))) > len(np.unique(np.round(finite_vals, 4))) * 2:
                    passed = False
                    notes.append(
                        f"Repair collapsed '{feat}' variance (unique ratio dropped to {unique_ratio:.2%})."
                    )

    try:
        preds = predict_with_frozen_model(artifact, candidate_X)
        finite_preds = bool(np.isfinite(preds).all())
        if not finite_preds:
            passed = False
            notes.append("Frozen model produced non-finite predictions on repaired copy.")
        pred_summary = {
            "pred_mean": float(np.nanmean(preds)),
            "pred_std": float(np.nanstd(preds)),
            "pred_min": float(np.nanmin(preds)),
            "pred_max": float(np.nanmax(preds)),
        }
    except Exception as exc:
        finite_preds = False
        passed = False
        pred_summary = {}
        notes.append(f"Frozen model inference failed: {exc}")

    if passed and not notes:
        notes.append("Passed schema range, diversity, and finite prediction checks.")

    return passed, notes, finite_preds, pred_summary


def tune_repair_policy_on_validation(
    X_val: pd.DataFrame,
    y_val: pd.Series,
    artifact: BaselineArtifact,
    seed: int = 42,
) -> RepairPolicy:
    """Tune diagnosis thresholds & preferred repair rules strictly on validation data, then freeze."""
    base_policy = default_repair_policy()
    schema = artifact.schema

    # 1. Verify clean validation batch produces 0 false positives under thresholds
    clean_diag = diagnose_batch(X_val, artifact, thresholds=base_policy.diagnosis_thresholds)
    clean_fp_count = len(clean_diag.flagged_features)

    eligible = schema.eligible_simulation_features
    probe_features = eligible[:3] if len(eligible) >= 3 else eligible

    clean_preds = predict_with_frozen_model(artifact, X_val)
    clean_val_mae = float(np.mean(np.abs(np.asarray(y_val, dtype=float) - clean_preds)))

    # 2. Validation missingness probes across eligible features: grouped vs global median
    miss_corr_list: list[float] = []
    grp_mae_list: list[float] = []
    glb_mae_list: list[float] = []
    for p_feat in probe_features:
        miss_inc = simulate_incident(
            X_val, schema, scenario="missing_values", feature=p_feat, seed=seed, missing_rate=0.25
        )
        miss_corr_list.append(
            float(np.mean(np.abs(y_val - predict_with_frozen_model(artifact, miss_inc.corrupted_X))))
        )
        grp_df, _ = _impute_grouped_train_median(miss_inc.corrupted_X, p_feat, artifact)
        glb_df, _ = _impute_global_train_median_mode(miss_inc.corrupted_X, p_feat, artifact)
        grp_mae_list.append(float(np.mean(np.abs(y_val - predict_with_frozen_model(artifact, grp_df)))))
        glb_mae_list.append(float(np.mean(np.abs(y_val - predict_with_frozen_model(artifact, glb_df)))))

    miss_corr_mae = float(np.mean(miss_corr_list))
    grp_mae = float(np.mean(grp_mae_list))
    glb_mae = float(np.mean(glb_mae_list))
    preferred_missing = (
        "grouped_train_median_imputation" if grp_mae <= glb_mae else "global_train_median_mode_imputation"
    )

    # 3. Validation spike probes across eligible features: compare clipping vs outlier median replacement
    spike_corr_list: list[float] = []
    clip_mae_list: list[float] = []
    med_mae_list: list[float] = []
    for p_feat in probe_features:
        spike_inc = simulate_incident(
            X_val, schema, scenario="numeric_spikes", feature=p_feat, seed=seed, spike_rate=0.15, spike_multiplier=10.0
        )
        spike_corr_list.append(
            float(np.mean(np.abs(y_val - predict_with_frozen_model(artifact, spike_inc.corrupted_X))))
        )
        low_b, high_b = _compute_validated_bounds(p_feat, artifact, (0.01, 0.99))
        clip_df, _ = _clip_to_bounds(spike_inc.corrupted_X, p_feat, low_b, high_b)
        med_df, _ = _replace_outliers_with_median(spike_inc.corrupted_X, p_feat, low_b, high_b, artifact)
        clip_mae_list.append(float(np.mean(np.abs(y_val - predict_with_frozen_model(artifact, clip_df)))))
        med_mae_list.append(float(np.mean(np.abs(y_val - predict_with_frozen_model(artifact, med_df)))))

    spike_corr_mae = float(np.mean(spike_corr_list))
    clip_mae = float(np.mean(clip_mae_list))
    med_mae = float(np.mean(med_mae_list))
    preferred_spike = "validated_bound_clip" if clip_mae <= med_mae else "replace_outliers_with_train_median"

    tuning_summary = {
        "tuned": True,
        "probe_features": probe_features,
        "clean_val_mae": round(clean_val_mae, 4),
        "clean_val_false_positives": clean_fp_count,
        "missing_probe_corrupted_mae": round(miss_corr_mae, 4),
        "missing_grouped_mae": round(grp_mae, 4),
        "missing_global_mae": round(glb_mae, 4),
        "spike_probe_corrupted_mae": round(spike_corr_mae, 4),
        "spike_clip_mae": round(clip_mae, 4),
        "spike_median_replace_mae": round(med_mae, 4),
        "selected_missing_strategy": preferred_missing,
        "selected_spike_strategy": preferred_spike,
    }

    return RepairPolicy(
        policy_version="val-tuned-frozen-v1",
        is_frozen=True,
        preferred_missing_strategy=preferred_missing,
        preferred_spike_strategy=preferred_spike,
        spike_clip_quantiles=(0.01, 0.99),
        diagnosis_thresholds=dict(base_policy.diagnosis_thresholds),
        validation_tuning_summary=tuning_summary,
    )


def _count_diff_cells(orig: pd.DataFrame, repaired: pd.DataFrame, cols: list[str]) -> tuple[int, int]:
    row_changed = np.zeros(len(orig), dtype=bool)
    cells = 0
    for col in cols:
        s1 = orig[col]
        s2 = repaired[col]
        if pd.api.types.is_numeric_dtype(s1) or pd.api.types.is_numeric_dtype(s2):
            a = pd.to_numeric(s1, errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(s2, errors="coerce").to_numpy(dtype=float)
            diff = ~((np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True))
        else:
            diff = (s1.fillna("__NA__").astype(str) != s2.fillna("__NA__").astype(str)).to_numpy()
        row_changed |= diff
        cells += int(np.sum(diff))
    return int(np.sum(row_changed)), cells


def generate_and_check_repairs(
    corrupted_X: pd.DataFrame,
    diagnosis: DiagnosisReport,
    artifact: BaselineArtifact,
    policy: RepairPolicy | None = None,
) -> list[RepairCandidateResult]:
    """Generate isolated repair candidates using ONLY diagnosis evidence and frozen policy."""
    if policy is None:
        policy = default_repair_policy()
    if not policy.is_frozen:
        raise ValueError("RepairPolicy must be frozen before running repair candidates.")

    flagged_findings: list[FeatureFinding] = [
        f for f in diagnosis.feature_findings if f.is_flagged_error
    ]

    if not flagged_findings:
        return [
            RepairCandidateResult(
                candidate_id="no_repair_needed",
                strategy_name="no_repair_needed",
                target_features=[],
                description="No material feature errors flagged; preserve incoming batch untouched.",
                applied=False,
                status="not_needed",
                recommended=False,
                repaired_X=corrupted_X.copy(deep=True),
                constraints_passed=True,
                constraint_notes=["Clean or minor-drift batch; no intervention required."],
                rows_modified=0,
                cells_modified=0,
                finite_predictions=True,
            )
        ]

    candidates: list[RepairCandidateResult] = []
    primary = flagged_findings[0]
    feat = primary.feature

    # Handle uncertain / schema-broken / unknown-unit findings conservatively
    if primary.suspected_cause in ("unknown_unit_or_major_shift", "schema_error", "mixed_or_uncertain"):
        candidates.append(
            RepairCandidateResult(
                candidate_id="manual_review_required",
                strategy_name="manual_review_required",
                target_features=[f.feature for f in flagged_findings],
                description=(
                    f"Automatic repair withheld for '{feat}' ({primary.suspected_cause}): "
                    "insufficient evidence or no verified schema conversion rule. Escalate for manual review."
                ),
                applied=False,
                status="blocked_uncertain",
                recommended=False,
                repaired_X=None,
                constraints_passed=False,
                constraint_notes=primary.evidence,
                rows_modified=0,
                cells_modified=0,
                finite_predictions=None,
            )
        )
        return candidates

    if primary.suspected_cause == "missing_values":
        # Candidate A: Grouped training-derived median
        if feat in artifact.reference_profile["numeric"]:
            cand_grp = corrupted_X.copy(deep=True)
            cand_grp, _ = _impute_grouped_train_median(cand_grp, feat, artifact)
            rows_mod, cells_mod = _count_diff_cells(corrupted_X, cand_grp, [feat])
            passed, notes, fin, pred_sum = _check_candidate_validity(
                cand_grp, corrupted_X, [feat], artifact
            )
            is_pref = policy.preferred_missing_strategy == "grouped_train_median_imputation"
            candidates.append(
                RepairCandidateResult(
                    candidate_id="grouped_train_median_imputation",
                    strategy_name="grouped_train_median_imputation",
                    target_features=[feat],
                    description=(
                        f"Impute missing '{feat}' values using training-derived grouped median "
                        f"({', '.join(artifact.reference_profile.get('group_keys', [])) or 'global fallback'})."
                    ),
                    applied=True,
                    status="recommended" if (passed and is_pref) else ("valid_alternative" if passed else "rejected_constraint"),
                    recommended=bool(passed and is_pref),
                    repaired_X=cand_grp,
                    constraints_passed=passed,
                    constraint_notes=notes,
                    rows_modified=rows_mod,
                    cells_modified=cells_mod,
                    finite_predictions=fin,
                    prediction_summary=pred_sum,
                )
            )

        # Candidate B: Global training median/mode
        cand_glb = corrupted_X.copy(deep=True)
        cand_glb, _ = _impute_global_train_median_mode(cand_glb, feat, artifact)
        rows_mod, cells_mod = _count_diff_cells(corrupted_X, cand_glb, [feat])
        passed, notes, fin, pred_sum = _check_candidate_validity(
            cand_glb, corrupted_X, [feat], artifact
        )
        is_pref = (
            policy.preferred_missing_strategy == "global_train_median_mode_imputation"
            or feat not in artifact.reference_profile["numeric"]
        )
        candidates.append(
            RepairCandidateResult(
                candidate_id="global_train_median_mode_imputation",
                strategy_name="global_train_median_mode_imputation",
                target_features=[feat],
                description=(
                    f"Impute missing '{feat}' values using global training median/mode "
                    "(restores schema completeness; note baseline pipeline also imputes global median)."
                ),
                applied=True,
                status="recommended" if (passed and is_pref) else ("valid_alternative" if passed else "rejected_constraint"),
                recommended=bool(passed and is_pref),
                repaired_X=cand_glb,
                constraints_passed=passed,
                constraint_notes=notes,
                rows_modified=rows_mod,
                cells_modified=cells_mod,
                finite_predictions=fin,
                prediction_summary=pred_sum,
            )
        )
        return candidates

    if primary.suspected_cause == "known_unit_mismatch" and primary.matched_unit_rule is not None:
        rule = primary.matched_unit_rule
        mult = float(rule["repair_multiplier"])
        cand_unit = corrupted_X.copy(deep=True)
        cand_unit[feat] = pd.to_numeric(cand_unit[feat], errors="coerce") * mult
        rows_mod, cells_mod = _count_diff_cells(corrupted_X, cand_unit, [feat])
        passed, notes, fin, pred_sum = _check_candidate_validity(
            cand_unit, corrupted_X, [feat], artifact, allow_all_rows_scaled=True
        )
        candidates.append(
            RepairCandidateResult(
                candidate_id=f"unit_conversion_{rule['name']}",
                strategy_name=f"unit_conversion_{rule['name']}",
                target_features=[feat],
                description=(
                    f"Apply verified schema conversion '{rule['name']}' on '{feat}' "
                    f"(multiply by {mult:g}: {rule.get('suspected_unit')} -> {rule.get('expected_unit')})."
                ),
                applied=True,
                status="recommended" if passed else "rejected_constraint",
                recommended=bool(passed),
                repaired_X=cand_unit,
                constraints_passed=passed,
                constraint_notes=notes,
                rows_modified=rows_mod,
                cells_modified=cells_mod,
                finite_predictions=fin,
                prediction_summary=pred_sum,
            )
        )

        # Control candidate: naive clipping without unit conversion (demonstrates why naive clipping fails unit shifts)
        low_b, high_b = _compute_validated_bounds(feat, artifact, policy.spike_clip_quantiles)
        cand_naive_clip, _ = _clip_to_bounds(corrupted_X, feat, low_b, high_b)
        c_rows, c_cells = _count_diff_cells(corrupted_X, cand_naive_clip, [feat])
        c_passed, c_notes, c_fin, c_pred = _check_candidate_validity(
            cand_naive_clip, corrupted_X, [feat], artifact, allow_all_rows_scaled=False
        )
        candidates.append(
            RepairCandidateResult(
                candidate_id="naive_range_clip_control",
                strategy_name="naive_range_clip_control",
                target_features=[feat],
                description=(
                    f"Counterfactual check: clip '{feat}' to [{low_b:,.1f}, {high_b:,.1f}] without unit conversion."
                ),
                applied=True,
                status="rejected_constraint" if not c_passed else "valid_alternative",
                recommended=False,
                repaired_X=cand_naive_clip,
                constraints_passed=c_passed,
                constraint_notes=c_notes,
                rows_modified=c_rows,
                cells_modified=c_cells,
                finite_predictions=c_fin,
                prediction_summary=c_pred,
            )
        )
        return candidates

    if primary.suspected_cause == "numeric_spikes":
        low_b, high_b = _compute_validated_bounds(feat, artifact, policy.spike_clip_quantiles)

        # Candidate 1: Validated bound clipping
        cand_clip, _ = _clip_to_bounds(corrupted_X, feat, low_b, high_b)
        rows_c, cells_c = _count_diff_cells(corrupted_X, cand_clip, [feat])
        p_c, n_c, f_c, s_c = _check_candidate_validity(cand_clip, corrupted_X, [feat], artifact)
        is_pref_clip = policy.preferred_spike_strategy == "validated_bound_clip"
        candidates.append(
            RepairCandidateResult(
                candidate_id="validated_bound_clip",
                strategy_name="validated_bound_clip",
                target_features=[feat],
                description=(
                    f"Clip out-of-range '{feat}' values to validated training/schema bounds [{low_b:,.2f}, {high_b:,.2f}]."
                ),
                applied=True,
                status="recommended" if (p_c and is_pref_clip) else ("valid_alternative" if p_c else "rejected_constraint"),
                recommended=bool(p_c and is_pref_clip),
                repaired_X=cand_clip,
                constraints_passed=p_c,
                constraint_notes=n_c,
                rows_modified=rows_c,
                cells_modified=cells_c,
                finite_predictions=f_c,
                prediction_summary=s_c,
            )
        )

        # Candidate 2: Replace extreme outliers with training grouped median
        cand_med, _ = _replace_outliers_with_median(corrupted_X, feat, low_b, high_b, artifact)
        rows_m, cells_m = _count_diff_cells(corrupted_X, cand_med, [feat])
        p_m, n_m, f_m, s_m = _check_candidate_validity(cand_med, corrupted_X, [feat], artifact)
        is_pref_med = policy.preferred_spike_strategy == "replace_outliers_with_train_median"
        candidates.append(
            RepairCandidateResult(
                candidate_id="replace_outliers_with_train_median",
                strategy_name="replace_outliers_with_train_median",
                target_features=[feat],
                description=(
                    f"Replace out-of-range '{feat}' values (outside [{low_b:,.2f}, {high_b:,.2f}]) "
                    "with training-derived grouped median."
                ),
                applied=True,
                status="recommended" if (p_m and is_pref_med) else ("valid_alternative" if p_m else "rejected_constraint"),
                recommended=bool(p_m and is_pref_med),
                repaired_X=cand_med,
                constraints_passed=p_m,
                constraint_notes=n_m,
                rows_modified=rows_m,
                cells_modified=cells_m,
                finite_predictions=f_m,
                prediction_summary=s_m,
            )
        )

        # Candidate 3: Aggressive inner-quartile clipping (q15..q85) to test over-correction guardrails
        agg_low, agg_high = _compute_validated_bounds(feat, artifact, (0.15, 0.85))
        cand_agg, _ = _clip_to_bounds(corrupted_X, feat, agg_low, agg_high)
        rows_a, cells_a = _count_diff_cells(corrupted_X, cand_agg, [feat])
        p_a, n_a, f_a, s_a = _check_candidate_validity(cand_agg, corrupted_X, [feat], artifact)
        # Flag if aggressive clipping alters > 35% of valid distribution
        if rows_a / max(len(corrupted_X), 1) > 0.35:
            p_a = False
            n_a.append(
                f"Aggressive clipping altered {rows_a}/{len(corrupted_X)} rows (>35% of batch); rejected as over-invasive."
            )
        candidates.append(
            RepairCandidateResult(
                candidate_id="aggressive_q15_q85_clip",
                strategy_name="aggressive_q15_q85_clip",
                target_features=[feat],
                description=(
                    f"Over-aggressive clipping to inner [q15, q85] bounds [{agg_low:,.2f}, {agg_high:,.2f}] (guardrail comparison)."
                ),
                applied=True,
                status="rejected_constraint" if not p_a else "valid_alternative",
                recommended=False,
                repaired_X=cand_agg,
                constraints_passed=p_a,
                constraint_notes=n_a,
                rows_modified=rows_a,
                cells_modified=cells_a,
                finite_predictions=f_a,
                prediction_summary=s_a,
            )
        )
        return candidates

    return candidates
