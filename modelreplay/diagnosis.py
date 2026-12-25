"""Explainable statistical, schema, and anomaly diagnosis without simulator ground truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from modelreplay.baseline import BaselineArtifact, score_row_anomalies


@dataclass
class FeatureFinding:
    feature: str
    dtype: str
    is_flagged_error: bool
    severity_score: float
    severity_level: str  # "none" | "info" | "warning" | "critical"
    suspected_cause: str  # "clean" | "benign_drift" | "missing_values" | "known_unit_mismatch" | "unknown_unit_or_major_shift" | "numeric_spikes" | "schema_error" | "mixed_or_uncertain"
    requires_manual_review: bool
    train_missing_rate: float
    incoming_missing_rate: float
    delta_missing_rate: float
    train_median: float | None
    incoming_median: float | None
    median_ratio: float | None
    standardized_median_shift: float | None
    ks_statistic: float | None
    ks_pvalue: float | None
    wasserstein_norm: float | None
    schema_violation_rate: float
    extreme_outlier_rate: float
    matched_unit_rule: dict[str, Any] | None
    evidence: list[str]
    diagnostic_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "dtype": self.dtype,
            "is_flagged_error": self.is_flagged_error,
            "severity_score": round(self.severity_score, 4),
            "severity_level": self.severity_level,
            "suspected_cause": self.suspected_cause,
            "requires_manual_review": self.requires_manual_review,
            "train_missing_rate": round(self.train_missing_rate, 4),
            "incoming_missing_rate": round(self.incoming_missing_rate, 4),
            "delta_missing_rate": round(self.delta_missing_rate, 4),
            "train_median": None if self.train_median is None else round(self.train_median, 4),
            "incoming_median": None if self.incoming_median is None else round(self.incoming_median, 4),
            "median_ratio": None if self.median_ratio is None else round(self.median_ratio, 4),
            "standardized_median_shift": None if self.standardized_median_shift is None else round(self.standardized_median_shift, 4),
            "ks_statistic": None if self.ks_statistic is None else round(self.ks_statistic, 4),
            "ks_pvalue": None if self.ks_pvalue is None else float(self.ks_pvalue),
            "wasserstein_norm": None if self.wasserstein_norm is None else round(self.wasserstein_norm, 4),
            "schema_violation_rate": round(self.schema_violation_rate, 4),
            "extreme_outlier_rate": round(self.extreme_outlier_rate, 4),
            "matched_unit_rule": self.matched_unit_rule,
            "evidence": self.evidence,
            "diagnostic_note": self.diagnostic_note,
        }


@dataclass
class DiagnosisReport:
    schema_issues: list[str]
    unexpected_columns: list[str]
    missing_required_columns: list[str]
    feature_findings: list[FeatureFinding]
    flagged_features: list[str]
    row_anomaly_summary: dict[str, Any]
    overall_status: str  # "clean" | "benign_drift" | "incident_detected" | "manual_review_required" | "schema_invalid"
    summary_message: str
    thresholds_used: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_issues": self.schema_issues,
            "unexpected_columns": self.unexpected_columns,
            "missing_required_columns": self.missing_required_columns,
            "flagged_features": self.flagged_features,
            "row_anomaly_summary": self.row_anomaly_summary,
            "overall_status": self.overall_status,
            "summary_message": self.summary_message,
            "thresholds_used": self.thresholds_used,
            "feature_findings": [f.to_dict() for f in self.feature_findings],
        }


DEFAULT_DIAGNOSIS_THRESHOLDS: dict[str, float] = {
    "missing_delta_threshold": 0.03,
    "schema_violation_threshold": 0.01,
    "extreme_outlier_threshold": 0.02,
    "ks_material_threshold": 0.35,
    "ks_pvalue_threshold": 0.001,
    "median_shift_threshold": 1.25,
    "log10_ratio_threshold": 0.35,
    "unseen_category_alert_rate": 0.15,
}


def _match_known_unit_rule(
    median_ratio: float | None,
    known_rules: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if median_ratio is None or median_ratio <= 0 or not known_rules:
        return None
    obs_log10 = np.log10(median_ratio)
    best_rule: dict[str, Any] | None = None
    best_diff = float("inf")
    for rule in known_rules:
        expected_mult = float(rule.get("corrupt_multiplier", 0.0))
        if expected_mult <= 0:
            continue
        tol = float(rule.get("tolerance_log10", 0.35))
        diff = abs(obs_log10 - np.log10(expected_mult))
        if diff <= tol and diff < best_diff:
            best_diff = diff
            best_rule = dict(rule)
            best_rule["observed_median_ratio"] = float(median_ratio)
            best_rule["log10_distance"] = float(diff)
    return best_rule


def diagnose_batch(
    incoming_X: pd.DataFrame,
    artifact: BaselineArtifact,
    thresholds: dict[str, float] | None = None,
) -> DiagnosisReport:
    """Inspect incoming feature batch strictly against training reference & schema (zero ground-truth access)."""
    if incoming_X is None or incoming_X.empty:
        raise ValueError("Incoming feature batch is empty.")

    cfg = dict(DEFAULT_DIAGNOSIS_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)

    schema = artifact.schema
    ref = artifact.reference_profile
    required_cols = set(schema.model_input_columns)
    incoming_cols = set(incoming_X.columns)

    missing_required = sorted(required_cols - incoming_cols)
    ignored_known = {schema.target_column} | set(schema.id_columns) | set(schema.excluded_leakage_columns)
    unexpected_cols = sorted(incoming_cols - required_cols - ignored_known)

    schema_issues: list[str] = []
    if missing_required:
        schema_issues.append(f"Missing required model columns: {missing_required}")
    if unexpected_cols:
        schema_issues.append(
            f"Unexpected extra columns present (ignored by frozen model): {unexpected_cols}"
        )

    findings: list[FeatureFinding] = []

    # 1. Numeric feature checks
    for col in schema.numeric_features:
        prof = ref["numeric"][col]
        train_missing = float(prof["missing_rate"])
        if col not in incoming_X.columns:
            findings.append(
                FeatureFinding(
                    feature=col,
                    dtype="numeric",
                    is_flagged_error=True,
                    severity_score=1.0,
                    severity_level="critical",
                    suspected_cause="schema_error",
                    requires_manual_review=True,
                    train_missing_rate=train_missing,
                    incoming_missing_rate=1.0,
                    delta_missing_rate=1.0 - train_missing,
                    train_median=float(prof["median"]),
                    incoming_median=None,
                    median_ratio=None,
                    standardized_median_shift=None,
                    ks_statistic=None,
                    ks_pvalue=None,
                    wasserstein_norm=None,
                    schema_violation_rate=1.0,
                    extreme_outlier_rate=0.0,
                    matched_unit_rule=None,
                    evidence=[f"Required numeric column '{col}' is missing from incoming batch."],
                    diagnostic_note="Schema mismatch: column absent.",
                )
            )
            continue

        raw_series = incoming_X[col]
        raw_non_null = int(raw_series.notna().sum())
        coerced = pd.to_numeric(raw_series, errors="coerce")
        non_numeric_cnt = raw_non_null - int(coerced.notna().sum())
        incoming_missing = float(coerced.isna().mean())
        delta_missing = incoming_missing - train_missing

        valid_vals = coerced.dropna().to_numpy(dtype=float)
        infinite_cnt = int(np.sum(~np.isfinite(valid_vals))) if len(valid_vals) > 0 else 0
        finite_vals = valid_vals[np.isfinite(valid_vals)]

        evidence: list[str] = []
        if non_numeric_cnt > 0:
            evidence.append(f"{non_numeric_cnt} non-numeric entries coerced to NaN.")
        if infinite_cnt > 0:
            evidence.append(f"{infinite_cnt} infinite (+/-inf) values detected.")

        train_median = float(prof["median"])
        train_iqr = max(float(prof["iqr"]), 1e-6)
        train_std = max(float(prof["std"]), 1e-6)
        train_scale = max(train_iqr, train_std)
        train_sample = np.asarray(prof["reference_sample"], dtype=float)
        schema_min = prof.get("schema_min")
        schema_max = prof.get("schema_max")

        if len(finite_vals) == 0:
            findings.append(
                FeatureFinding(
                    feature=col,
                    dtype="numeric",
                    is_flagged_error=True,
                    severity_score=1.0,
                    severity_level="critical",
                    suspected_cause="missing_values",
                    requires_manual_review=True,
                    train_missing_rate=train_missing,
                    incoming_missing_rate=incoming_missing,
                    delta_missing_rate=delta_missing,
                    train_median=train_median,
                    incoming_median=None,
                    median_ratio=None,
                    standardized_median_shift=None,
                    ks_statistic=None,
                    ks_pvalue=None,
                    wasserstein_norm=None,
                    schema_violation_rate=0.0,
                    extreme_outlier_rate=0.0,
                    matched_unit_rule=None,
                    evidence=evidence + ["All values in incoming column are missing or non-finite."],
                    diagnostic_note="100% missing/invalid values; manual investigation required.",
                )
            )
            continue

        inc_q25, inc_median, inc_q75, inc_q99 = np.quantile(finite_vals, [0.25, 0.50, 0.75, 0.99])
        inc_iqr = float(inc_q75 - inc_q25)
        median_ratio = float(inc_median / train_median) if abs(train_median) > 1e-9 else None
        std_med_shift = float(abs(inc_median - train_median) / train_scale)

        ks_res = ks_2samp(train_sample, finite_vals)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)
        w_norm = float(wasserstein_distance(train_sample, finite_vals) / train_std)

        # Schema bounds violation rate
        viol_mask = np.zeros(len(finite_vals), dtype=bool)
        if schema_min is not None:
            viol_mask |= finite_vals < float(schema_min)
        if schema_max is not None:
            viol_mask |= finite_vals > float(schema_max)
        schema_viol_rate = float(np.mean(viol_mask))

        # Extreme statistical spike rate relative to training reference
        upper_fence = max(
            float(prof["max"]) * 1.5,
            float(prof["q99"]) + 3.0 * train_scale,
        )
        if schema_max is not None:
            upper_fence = min(upper_fence, float(schema_max)) if upper_fence > float(schema_max) else upper_fence
            # Actually flag anything exceeding schema_max or extreme statistical upper fence
            spike_high_mask = (finite_vals > float(schema_max)) | (
                finite_vals > max(float(prof["max"]) * 1.4, float(prof["q99"]) + 3.0 * train_scale)
            )
        else:
            spike_high_mask = finite_vals > max(
                float(prof["max"]) * 1.4, float(prof["q99"]) + 3.0 * train_scale
            )

        if schema_min is not None and float(schema_min) > 0:
            spike_low_mask = finite_vals < min(float(schema_min), float(prof["min"]) * 0.25)
        else:
            spike_low_mask = finite_vals < (float(prof["q01"]) - 3.5 * train_scale)

        extreme_outlier_rate = float(np.mean(spike_high_mask | spike_low_mask))

        # Evaluate scale invariance to distinguish multiplicative unit errors from ordinary drift or spikes
        log10_ratio = (
            abs(float(np.log10(median_ratio)))
            if (median_ratio is not None and median_ratio > 0)
            else 0.0
        )
        train_cv_iqr = train_iqr / max(abs(train_median), 1e-6)
        inc_cv_iqr = inc_iqr / max(abs(inc_median), 1e-6)
        dispersion_consistent = abs(train_cv_iqr - inc_cv_iqr) <= 0.55

        known_rules = prof.get("known_unit_conversions", [])
        matched_rule = _match_known_unit_rule(median_ratio, known_rules)

        # Decision tree for explainable cause (zero truth leakage)
        has_missing_issue = (delta_missing >= cfg["missing_delta_threshold"]) or (
            incoming_missing >= 0.05 and train_missing < 0.01
        )
        has_major_scale_shift = (
            ks_stat >= cfg["ks_material_threshold"]
            and ks_pval < cfg["ks_pvalue_threshold"]
            and (log10_ratio >= cfg["log10_ratio_threshold"] or std_med_shift >= cfg["median_shift_threshold"])
            and dispersion_consistent
            and not has_missing_issue
        )
        # Check partial unit shift (e.g. mixed units creating extreme low tail below schema_min)
        low_tail_rate = float(np.mean(spike_low_mask))
        high_tail_rate = float(np.mean(spike_high_mask))

        has_spike_issue = (
            (extreme_outlier_rate >= cfg["extreme_outlier_threshold"] or schema_viol_rate >= cfg["schema_violation_threshold"])
            and not has_major_scale_shift
        )

        suspected_cause = "clean"
        is_flagged = False
        requires_review = False
        severity_score = 0.0

        if infinite_cnt > 0 or non_numeric_cnt > 0:
            suspected_cause = "schema_error"
            is_flagged = True
            requires_review = True
            severity_score = 0.85

        if has_missing_issue and has_spike_issue:
            suspected_cause = "mixed_or_uncertain"
            is_flagged = True
            requires_review = True
            severity_score = min(1.0, 0.5 + delta_missing + extreme_outlier_rate)
            evidence.append(
                f"Missingness increased ({train_missing:.1%} -> {incoming_missing:.1%}) alongside extreme values ({extreme_outlier_rate:.1%})."
            )
        elif has_missing_issue:
            suspected_cause = "missing_values"
            is_flagged = True
            severity_score = min(1.0, 0.35 + 1.5 * delta_missing)
            evidence.append(
                f"Null rate increased from {train_missing:.1%} (train) to {incoming_missing:.1%} ({int(coerced.isna().sum())}/{len(coerced)} rows)."
            )
        elif has_major_scale_shift:
            is_flagged = True
            if matched_rule is not None:
                suspected_cause = "known_unit_mismatch"
                requires_review = False
                severity_score = min(1.0, 0.70 + 0.30 * ks_stat)
                evidence.append(
                    f"Median shifted from {train_median:,.2f} to {inc_median:,.2f} "
                    f"({median_ratio:.4g}x), KS={ks_stat:.3f} (p={ks_pval:.2e}), "
                    f"consistent with '{matched_rule['description']}'."
                )
            else:
                suspected_cause = "unknown_unit_or_major_shift"
                requires_review = True
                severity_score = min(1.0, 0.65 + 0.30 * ks_stat)
                evidence.append(
                    f"Major scale shift detected: median moved from {train_median:,.2f} to {inc_median:,.2f} "
                    f"({median_ratio:.4g}x), KS={ks_stat:.3f} (p={ks_pval:.2e}), "
                    "but no verified schema unit conversion matches this column/factor."
                )
        elif has_spike_issue:
            # Distinguish partial low-unit corruption vs extreme high spikes
            if low_tail_rate >= cfg["extreme_outlier_threshold"] and high_tail_rate < 0.01 and matched_rule is None:
                suspected_cause = "mixed_or_uncertain"
                is_flagged = True
                requires_review = True
                severity_score = min(1.0, 0.45 + low_tail_rate + 0.25 * ks_stat)
                evidence.append(
                    f"{low_tail_rate:.1%} of rows fell far below expected lower range "
                    f"(min={float(np.min(finite_vals)):,.2f} vs train q01={prof['q01']:,.2f}); "
                    "possible partial unit mismatch or downward shift requiring manual review."
                )
            else:
                suspected_cause = "numeric_spikes"
                is_flagged = True
                severity_score = min(1.0, 0.45 + 1.5 * max(extreme_outlier_rate, schema_viol_rate))
                evidence.append(
                    f"Detected {max(extreme_outlier_rate, schema_viol_rate):.1%} extreme values "
                    f"(incoming q99={inc_q99:,.2f}, max={float(np.max(finite_vals)):,.2f} vs "
                    f"train q99={prof['q99']:,.2f}, schema max={schema_max})."
                )
        elif ks_stat >= 0.15 and ks_pval < 0.01:
            suspected_cause = "benign_drift"
            is_flagged = False
            severity_score = round(0.25 * ks_stat, 4)
            evidence.append(
                f"Distribution shifted slightly (KS={ks_stat:.3f}, p={ks_pval:.2e}, median ratio={median_ratio:.3f}x), "
                "but missingness, schema range, and dispersion remain within normal seasonal/drift bounds."
            )
        else:
            evidence.append(
                f"Within reference bounds (missing={incoming_missing:.1%}, median={inc_median:,.2f} vs train {train_median:,.2f}, KS={ks_stat:.3f})."
            )

        if schema_viol_rate > 0:
            evidence.append(
                f"{schema_viol_rate:.1%} of finite values fall outside schema range [{schema_min}, {schema_max}]."
            )

        if severity_score >= 0.70:
            severity_level = "critical"
        elif severity_score >= 0.35 or is_flagged:
            severity_level = "warning"
        elif suspected_cause == "benign_drift":
            severity_level = "info"
        else:
            severity_level = "none"

        note_map = {
            "clean": "Healthy feature distribution.",
            "benign_drift": "Minor temporal/seasonal drift; not flagged as a data-quality error.",
            "missing_values": "Substantial missingness surge relative to training baseline.",
            "known_unit_mismatch": "Strong scale shift matching an explicit schema unit conversion rule.",
            "unknown_unit_or_major_shift": "Large scale/distribution shift without a verified unit conversion rule; manual review needed.",
            "numeric_spikes": "Extreme values outside expected training/schema range while median remains stable.",
            "schema_error": "Column type or finiteness violation.",
            "mixed_or_uncertain": "Ambiguous or compound anomaly; manual review recommended.",
        }

        findings.append(
            FeatureFinding(
                feature=col,
                dtype="numeric",
                is_flagged_error=is_flagged,
                severity_score=float(severity_score),
                severity_level=severity_level,
                suspected_cause=suspected_cause,
                requires_manual_review=requires_review,
                train_missing_rate=train_missing,
                incoming_missing_rate=incoming_missing,
                delta_missing_rate=delta_missing,
                train_median=train_median,
                incoming_median=float(inc_median),
                median_ratio=median_ratio,
                standardized_median_shift=std_med_shift,
                ks_statistic=ks_stat,
                ks_pvalue=ks_pval,
                wasserstein_norm=w_norm,
                schema_violation_rate=schema_viol_rate,
                extreme_outlier_rate=extreme_outlier_rate,
                matched_unit_rule=matched_rule,
                evidence=evidence,
                diagnostic_note=note_map[suspected_cause],
            )
        )

    # 2. Categorical feature checks
    for col in schema.categorical_features:
        prof = ref["categorical"][col]
        train_missing = float(prof["missing_rate"])
        if col not in incoming_X.columns:
            findings.append(
                FeatureFinding(
                    feature=col,
                    dtype="categorical",
                    is_flagged_error=True,
                    severity_score=1.0,
                    severity_level="critical",
                    suspected_cause="schema_error",
                    requires_manual_review=True,
                    train_missing_rate=train_missing,
                    incoming_missing_rate=1.0,
                    delta_missing_rate=1.0 - train_missing,
                    train_median=None,
                    incoming_median=None,
                    median_ratio=None,
                    standardized_median_shift=None,
                    ks_statistic=None,
                    ks_pvalue=None,
                    wasserstein_norm=None,
                    schema_violation_rate=1.0,
                    extreme_outlier_rate=0.0,
                    matched_unit_rule=None,
                    evidence=[f"Required categorical column '{col}' is missing."],
                    diagnostic_note="Schema mismatch: categorical column absent.",
                )
            )
            continue

        ser = incoming_X[col]
        incoming_missing = float(ser.isna().mean())
        delta_missing = incoming_missing - train_missing
        known_cats = set(prof["categories"])
        non_null_vals = ser.dropna().astype(str)
        unseen_rate = (
            float(np.mean(~non_null_vals.isin(known_cats))) if not non_null_vals.empty else 0.0
        )

        evidence = []
        is_flagged = False
        suspected_cause = "clean"
        requires_review = False
        severity_score = 0.0

        if delta_missing >= cfg["missing_delta_threshold"]:
            is_flagged = True
            suspected_cause = "missing_values"
            severity_score = min(1.0, 0.35 + 1.5 * delta_missing)
            evidence.append(f"Missingness increased from {train_missing:.1%} to {incoming_missing:.1%}.")
        elif unseen_rate >= cfg["unseen_category_alert_rate"]:
            is_flagged = True
            suspected_cause = "mixed_or_uncertain"
            requires_review = True
            severity_score = min(1.0, 0.40 + unseen_rate)
            unseen_vals = sorted(set(non_null_vals[~non_null_vals.isin(known_cats)].tolist()))[:5]
            evidence.append(
                f"{unseen_rate:.1%} of rows have unseen categories (e.g. {unseen_vals}); OHE ignores unseen levels."
            )
        elif unseen_rate > 0:
            suspected_cause = "benign_drift"
            severity_score = 0.10
            evidence.append(f"Small fraction ({unseen_rate:.1%}) of unseen categories present.")
        else:
            evidence.append("Categories and missingness match training profile.")

        findings.append(
            FeatureFinding(
                feature=col,
                dtype="categorical",
                is_flagged_error=is_flagged,
                severity_score=float(severity_score),
                severity_level="warning" if is_flagged else ("info" if suspected_cause == "benign_drift" else "none"),
                suspected_cause=suspected_cause,
                requires_manual_review=requires_review,
                train_missing_rate=train_missing,
                incoming_missing_rate=incoming_missing,
                delta_missing_rate=delta_missing,
                train_median=None,
                incoming_median=None,
                median_ratio=None,
                standardized_median_shift=None,
                ks_statistic=None,
                ks_pvalue=None,
                wasserstein_norm=None,
                schema_violation_rate=unseen_rate,
                extreme_outlier_rate=0.0,
                matched_unit_rule=None,
                evidence=evidence,
                diagnostic_note="Categorical feature check.",
            )
        )

    findings.sort(key=lambda f: (f.is_flagged_error, f.severity_score), reverse=True)
    flagged = [f.feature for f in findings if f.is_flagged_error]

    if missing_required:
        row_anomaly_summary = {
            "anomaly_rate": None,
            "anomaly_count": None,
            "total_rows": int(len(incoming_X)),
            "note": "Row anomaly scoring skipped due to missing required columns.",
        }
    else:
        row_anomaly_summary = score_row_anomalies(artifact, incoming_X)
        row_anomaly_summary["note"] = (
            "Auxiliary Isolation Forest signal fitted on clean training features "
            "(indicators of unusual rows, not root-cause proof)."
        )

    if schema_issues and missing_required:
        overall_status = "schema_invalid"
        summary_message = "Batch failed required schema checks."
    elif any(f.is_flagged_error and f.requires_manual_review for f in findings):
        overall_status = "manual_review_required"
        summary_message = (
            f"Flagged {len(flagged)} feature(s) ({', '.join(flagged)}), including uncertain or unverified scale changes requiring manual review."
        )
    elif flagged:
        overall_status = "incident_detected"
        summary_message = f"Detected likely data-quality issue(s) in {len(flagged)} feature(s): {', '.join(flagged)}."
    elif any(f.suspected_cause == "benign_drift" for f in findings):
        overall_status = "benign_drift"
        summary_message = "No material data-quality failure detected; minor seasonal/category drift observed."
    else:
        overall_status = "clean"
        summary_message = "All monitored features match baseline schema and training distributions."

    return DiagnosisReport(
        schema_issues=schema_issues,
        unexpected_columns=unexpected_cols,
        missing_required_columns=missing_required,
        feature_findings=findings,
        flagged_features=flagged,
        row_anomaly_summary=row_anomaly_summary,
        overall_status=overall_status,
        summary_message=summary_message,
        thresholds_used=cfg,
    )
