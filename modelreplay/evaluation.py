"""Evaluation engine: regression comparison, recovery %, and detector scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from modelreplay.baseline import BaselineArtifact, predict_with_frozen_model
from modelreplay.diagnosis import DiagnosisReport
from modelreplay.incidents import IncidentTruth
from modelreplay.repair import RepairCandidateResult


@dataclass
class EvaluationSummary:
    has_labels: bool
    n_rows: int
    clean_metrics: dict[str, float] | None
    corrupted_metrics: dict[str, float] | None
    candidate_evaluations: list[dict[str, Any]]
    recommended_candidate_id: str | None
    recommendation_outcome: str  # "recommended_recovery" | "no_repair_needed" | "manual_review_required" | "rejected_harmful_or_no_gain" | "unlabelled_diagnostics_only"
    detector_scores: dict[str, Any]
    runtime_seconds: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_labels": self.has_labels,
            "n_rows": self.n_rows,
            "clean_metrics": self.clean_metrics,
            "corrupted_metrics": self.corrupted_metrics,
            "candidate_evaluations": self.candidate_evaluations,
            "recommended_candidate_id": self.recommended_candidate_id,
            "recommendation_outcome": self.recommendation_outcome,
            "detector_scores": self.detector_scores,
            "runtime_seconds": round(self.runtime_seconds, 4),
            "notes": self.notes,
        }


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    y_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)
    if len(y_arr) != len(pred_arr):
        raise ValueError(f"Length mismatch: y_true ({len(y_arr)}) vs y_pred ({len(pred_arr)}).")
    if not (np.isfinite(y_arr).all() and np.isfinite(pred_arr).all()):
        return {
            "mae": None,
            "rmse": None,
            "r2": None,
            "finite": False,
        }
    return {
        "mae": float(mean_absolute_error(y_arr, pred_arr)),
        "rmse": float(root_mean_squared_error(y_arr, pred_arr)),
        "r2": float(r2_score(y_arr, pred_arr)) if len(y_arr) >= 2 else None,
        "finite": True,
    }


def compute_recovery_percentage(
    clean_mae: float | None,
    corrupted_mae: float | None,
    repaired_mae: float | None,
) -> tuple[float | None, str]:
    """Compute Recovery % = (corrupted - repaired) / (corrupted - clean) * 100 when corruption worsens MAE."""
    if clean_mae is None or corrupted_mae is None or repaired_mae is None:
        return None, "N/A"
    denom = corrupted_mae - clean_mae
    if denom <= 1e-12:
        return None, "N/A"
    pct = ((corrupted_mae - repaired_mae) / denom) * 100.0
    return float(pct), f"{pct:.1f}%"


def score_detector_against_truth(
    diagnosis: DiagnosisReport,
    truth: IncidentTruth | None,
    monitored_features: list[str],
    n_rows: int,
) -> dict[str, Any]:
    """Score feature-level detection precision/recall/FPR and auxiliary row-level IF metrics."""
    if truth is None:
        return {
            "truth_available": False,
            "note": "No simulator ground truth attached (live/uploaded batch).",
        }

    monitored_set = set(monitored_features)
    actual_cols = set(truth.affected_columns) & monitored_set
    pred_cols = set(diagnosis.flagged_features) & monitored_set

    tp = len(actual_cols & pred_cols)
    fp = len(pred_cols - actual_cols)
    fn = len(actual_cols - pred_cols)
    tn = len(monitored_set) - tp - fp - fn

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None

    # Auxiliary Isolation Forest row-level scoring
    row_anom = diagnosis.row_anomaly_summary
    aux_row_scores: dict[str, Any] = {"available": False}
    if row_anom.get("anomaly_indices") is not None:
        pred_rows = set(int(i) for i in row_anom["anomaly_indices"])
        actual_rows = set(int(i) for i in truth.affected_row_indices)
        r_tp = len(actual_rows & pred_rows)
        r_fp = len(pred_rows - actual_rows)
        r_fn = len(actual_rows - pred_rows)
        r_tn = max(0, n_rows - r_tp - r_fp - r_fn)
        aux_row_scores = {
            "available": True,
            "denominator_rows": n_rows,
            "tp": r_tp,
            "fp": r_fp,
            "fn": r_fn,
            "tn": r_tn,
            "precision": float(r_tp / (r_tp + r_fp)) if (r_tp + r_fp) > 0 else None,
            "recall": float(r_tp / (r_tp + r_fn)) if (r_tp + r_fn) > 0 else None,
            "false_positive_rate": float(r_fp / (r_fp + r_tn)) if (r_fp + r_tn) > 0 else None,
        }

    return {
        "truth_available": True,
        "column_level": {
            "denominator_monitored_features": len(monitored_set),
            "actual_affected_columns": sorted(actual_cols),
            "predicted_flagged_columns": sorted(pred_cols),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "false_positive_rate": fpr,
            "precision_display": f"{precision:.1%}" if precision is not None else "N/A (0 flagged)",
            "recall_display": f"{recall:.1%}" if recall is not None else "N/A (clean control: 0 faults)",
            "fpr_display": f"{fpr:.1%} ({fp}/{fp + tn})" if fpr is not None else "N/A",
        },
        "auxiliary_row_level_isolation_forest": aux_row_scores,
    }


def evaluate_experiment(
    artifact: BaselineArtifact,
    clean_X: pd.DataFrame,
    corrupted_X: pd.DataFrame,
    diagnosis: DiagnosisReport,
    candidates: list[RepairCandidateResult],
    y_true: pd.Series | np.ndarray | None = None,
    truth: IncidentTruth | None = None,
    runtime_seconds: float = 0.0,
) -> EvaluationSummary:
    """Evaluate clean, corrupted, and every isolated repair candidate using the same frozen model."""
    n_rows = len(corrupted_X)
    monitored = list(artifact.schema.numeric_features) + list(artifact.schema.categorical_features)
    detector_scores = score_detector_against_truth(diagnosis, truth, monitored, n_rows)

    has_labels = y_true is not None and len(y_true) == n_rows and bool(pd.Series(y_true).notna().all())
    notes: list[str] = []

    if not has_labels:
        notes.append(
            "Batch is unlabelled: data-quality diagnostics and candidate constraint checks ran, "
            "but predictive accuracy metrics and recovery % cannot be computed until true outcomes arrive."
        )
        cand_evals: list[dict[str, Any]] = []
        rec_id: str | None = None
        for cand in candidates:
            if cand.recommended and cand.constraints_passed:
                rec_id = cand.candidate_id
            entry = cand.to_dict()
            entry["metrics"] = {
                "mae": None,
                "rmse": None,
                "r2": None,
                "recovery_pct": None,
                "recovery_display": "N/A (unlabelled)",
            }
            cand.metrics = entry["metrics"]
            cand_evals.append(entry)

        return EvaluationSummary(
            has_labels=False,
            n_rows=n_rows,
            clean_metrics=None,
            corrupted_metrics=None,
            candidate_evaluations=cand_evals,
            recommended_candidate_id=rec_id,
            recommendation_outcome="unlabelled_diagnostics_only",
            detector_scores=detector_scores,
            runtime_seconds=runtime_seconds,
            notes=notes,
        )

    assert y_true is not None
    y_arr = np.asarray(y_true, dtype=float)
    clean_preds = predict_with_frozen_model(artifact, clean_X)
    corrupted_preds = predict_with_frozen_model(artifact, corrupted_X)

    clean_metrics = compute_regression_metrics(y_arr, clean_preds)
    corrupted_metrics = compute_regression_metrics(y_arr, corrupted_preds)

    clean_mae = clean_metrics["mae"]
    corrupted_mae = corrupted_metrics["mae"]

    cand_evals = []
    policy_rec_cand: RepairCandidateResult | None = None

    for cand in candidates:
        if cand.applied and cand.repaired_X is not None:
            rep_preds = predict_with_frozen_model(artifact, cand.repaired_X)
            rep_metrics = compute_regression_metrics(y_arr, rep_preds)
            rep_mae = rep_metrics["mae"]
            rec_pct, rec_disp = compute_recovery_percentage(clean_mae, corrupted_mae, rep_mae)
            mae_delta_vs_corrupted = (
                float(rep_mae - corrupted_mae)
                if (rep_mae is not None and corrupted_mae is not None)
                else None
            )
            rep_metrics["recovery_pct"] = rec_pct
            rep_metrics["recovery_display"] = rec_disp
            rep_metrics["mae_delta_vs_corrupted"] = mae_delta_vs_corrupted

            # Safety gate: never recommend a candidate that worsens error or fails constraints
            if cand.recommended:
                policy_rec_cand = cand
                if not cand.constraints_passed:
                    cand.recommended = False
                    cand.status = "rejected_constraint"
                elif rep_mae is not None and corrupted_mae is not None and rep_mae > corrupted_mae + 1e-9:
                    cand.recommended = False
                    cand.status = "rejected_harmful"
                    notes.append(
                        f"Frozen-policy candidate '{cand.candidate_id}' worsened MAE "
                        f"({corrupted_mae:.2f} -> {rep_mae:.2f}, recovery {rec_disp}); rejected and not recommended."
                    )
                elif (
                    rep_mae is not None
                    and corrupted_mae is not None
                    and corrupted_mae > (clean_mae or 0.0) + 1e-12
                    and abs(rep_mae - corrupted_mae) <= 1e-9
                ):
                    cand.status = "recommended_no_mae_change"
                    notes.append(
                        f"Candidate '{cand.candidate_id}' satisfied schema completeness with 0.0% predictive MAE change over pipeline baseline."
                    )
        else:
            rep_metrics = {
                "mae": corrupted_mae,
                "rmse": corrupted_metrics["rmse"],
                "r2": corrupted_metrics["r2"],
                "finite": corrupted_metrics["finite"],
                "recovery_pct": None,
                "recovery_display": "N/A",
                "mae_delta_vs_corrupted": 0.0,
            }
        cand.metrics = rep_metrics
        cand_evals.append(cand.to_dict())

    recommended_id: str | None = None
    for cand in candidates:
        if cand.recommended and cand.constraints_passed:
            recommended_id = cand.candidate_id
            break

    if any(c.status == "not_needed" for c in candidates):
        outcome = "no_repair_needed"
    elif any(c.status == "blocked_uncertain" for c in candidates):
        outcome = "manual_review_required"
    elif recommended_id is not None:
        outcome = "recommended_recovery"
    elif policy_rec_cand is not None and policy_rec_cand.status in ("rejected_harmful", "rejected_constraint"):
        outcome = "rejected_harmful_or_no_gain"
    else:
        outcome = "manual_review_required"

    return EvaluationSummary(
        has_labels=True,
        n_rows=n_rows,
        clean_metrics=clean_metrics,
        corrupted_metrics=corrupted_metrics,
        candidate_evaluations=cand_evals,
        recommended_candidate_id=recommended_id,
        recommendation_outcome=outcome,
        detector_scores=detector_scores,
        runtime_seconds=runtime_seconds,
        notes=notes,
    )
