"""Plain descriptions for live and saved results. No experiment state is changed."""

from datetime import datetime
from decimal import Decimal
import re


def decimal_text(value):
    """Expand exponents without rounding small quantities or unit multipliers."""
    return format(Decimal(str(value)), ",f")


def display_number(value, signed=False):
    """Show ordinary amounts to cents and keep tiny nonzero changes visible."""
    if 0 < abs(value) < 0.01:
        return ("+" if signed and value > 0 else "") + decimal_text(value)
    return format(value, "+,.2f" if signed else ",.2f")


_EXPONENT = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?[eE][+-]\d{1,3}(?!\d)")


def display_details(value):
    """Create a display-only view of saved statistics, including diagnostic text."""
    if isinstance(value, dict):
        return {key: display_details(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [display_details(item) for item in value]
    if isinstance(value, float) and "e" in str(value):
        return decimal_text(value)
    if isinstance(value, str) and ("p=" in value or "ratio=" in value or "multiply by " in value):
        return _EXPONENT.sub(lambda m: decimal_text(m[0]), value)
    return value


def readable_date(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone().strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        return "Date unavailable"


_LABELS = {
    "clean": "No change",
    "schema_invalid": "Required data missing or invalid",
    "incident_detected": "Possible problem found",
    "missing_values": "Missing values",
    "unit_mismatch": "Wrong units",
    "numeric_spikes": "Extreme numbers",
    "benign_drift": "Small change within limits",
    "unknown_unit_or_major_shift": "Large change in scale",
    "known_unit_mismatch": "Likely unit mix-up",
    "schema_error": "Missing or invalid data",
    "mixed_or_uncertain": "Cause unclear",
    "recommended_recovery": "Repair suggested",
    "manual_review_required": "Needs your review",
    "no_repair_needed": "No repair suggested",
    "rejected_harmful_or_no_gain": "No safe repair selected",
    "unlabelled_diagnostics_only": "Actual answers unavailable",
    "grouped_train_median_imputation": "Fill blanks with the middle value for similar rows",
    "global_train_median_mode_imputation": "Fill blanks with the middle number or most common category",
    "naive_range_clip_control": "Limit numbers to the allowed range",
    "validated_bound_clip": "Limit extreme numbers using checked bounds",
    "replace_outliers_with_train_median": "Replace extreme values with the middle training value",
    "aggressive_q15_q85_clip": "Limit numbers to the middle 70% of training values",
    "recommended_no_mae_change": "Suggested, same average error",
    "rejected_constraint": "Failed a safety check",
    "rejected_harmful": "Increased error",
    "blocked_uncertain": "Needs review",
    "valid_alternative": "Other option",
    "not_needed": "No repair needed",
}


def plain(code):
    key = str(code or "")
    if key.startswith("unit_conversion_"):
        return "Convert units using the saved rule"
    return _LABELS.get(key, key.replace("_", " ").strip().capitalize() or "None")


def run_label(run, number):
    s = run["summary"]
    column = f" · {s['target_feature']}" if s.get("target_feature") else ""
    return f"{number}. {readable_date(run.get('created_at'))} · {plain(s.get('scenario'))}{column} · {saved_recovery_scope(run)['outcome']}"


def warning_text(message):
    text = str(message)
    if "could not be decoded as UTF-8" in text:
        return "We could not read the text. Save your spreadsheet as CSV UTF-8 and upload it again."
    if text.startswith("unit_factor must"):
        return "Choose a positive multiplier other than 1 to change the numbers."
    if text.startswith("Unexpected extra columns"):
        return "The model skips these extra columns. Check whether a name was mistyped — " + text.partition(": ")[2]
    if text.startswith(("Missing required", "Batch is missing required")):
        return "Restore these columns or check their spelling, then upload again — " + text.partition(": ")[2]
    if text.startswith("CSV contains duplicate"):
        return "Give each of these columns a different name, then upload again — " + text.partition(": ")[2]
    return (text
            .replace("Target column", "The answer column")
            .replace("Numeric column", "Number column")
            .replace("Categorical column", "Category column")
            .replace("non-numeric values.", "entries that are not numbers. Fill each answer with a number and try again.")
            .replace("non-numeric entries.", "entries that are not numbers. Correct these entries and try again.")
            .replace("contains +/-inf values.", "contains infinity. Replace it with a valid number and try again.")
            .replace("contains infinite values.", "contains infinity. Replace it with a valid number and try again.")
            .replace("for reliable train/val/test splitting.", "to make separate groups for learning, checking and testing.")
            .replace("Dataset must contain at least one usable feature column.", "Include at least one column that helps predict the answer.")
            .replace("Excluded non-model/leakage columns from features:", "The model skips these columns because they may identify rows or give away the answer —")
            .replace("were not chronologically sorted; working copy sorted for temporal splitting without modifying source.",
                     "were out of date order. We sorted a copy by date and kept your original file unchanged."))


def cause(f):
    if (f.get("dtype") == "categorical" and f.get("schema_violation_rate")) or "unseen categories" in " ".join(f.get("evidence") or []):
        return "New categories"
    return "Within usual limits" if f.get("suspected_cause") == "clean" else plain(f.get("suspected_cause"))


def evidence(f):
    raw = " ".join(f.get("evidence") or [])
    parts = []
    if "column" in raw and "is missing" in raw:
        return "The required column is missing."
    if cause(f) == "New categories":
        examples = re.search(r"e\.g\. (\[.*\])", raw)
        sample = f" Examples include {examples[1]}." if examples else ""
        rate = f.get("schema_violation_rate")
        share = f"{rate:.1%} of filled entries" if rate else "Some values"
        parts.append(f"{share} were never seen during training.{sample}")
    if f.get("incoming_missing_rate") is not None and (f.get("incoming_missing_rate") or f.get("train_missing_rate")):
        parts.append(f"Blanks went from {f.get('train_missing_rate', 0):.1%} in training to {f['incoming_missing_rate']:.1%} here.")
    if f.get("incoming_median") is not None and f.get("train_median") is not None:
        parts.append(f"Middle value in training was {display_number(f['train_median'])}. Here it was {display_number(f['incoming_median'])}.")
    if f.get("extreme_outlier_rate"):
        parts.append(f"{f['extreme_outlier_rate']:.1%} were unusually high or low.")
    if f.get("dtype") != "categorical" and f.get("schema_violation_rate"):
        parts.append(f"{f['schema_violation_rate']:.1%} were outside the allowed range.")
    if "non-numeric" in raw or "infinite" in raw:
        parts.append("Some entries could not be used as numbers.")
    if "far below" in raw:
        parts.append("Some numbers were far below the usual range.")
    return " ".join(parts) or ("Check the source values." if f.get("requires_manual_review") else cause(f))


def review_action(f):
    if cause(f) == "New categories":
        return "We cannot safely guess a replacement. Check spelling and confirm new categories with the person who provided the file."
    return {
        "unknown_unit_or_major_shift": "No known conversion matches this change. Confirm the units with the source before converting.",
        "schema_error": "Check the column name and restore missing or invalid values from the source.",
        "missing_values": "There is too little usable information to fill the gaps safely. Check the original records.",
    }.get(f.get("suspected_cause"), "Several causes are possible. Check the units, blanks and unusual numbers against the source before making changes.")


def experiment_change(scenario, column, params):
    if scenario == "clean":
        return "No values were changed. This checks whether the app raises a false alarm."
    name = str(column or "the selected column")
    if scenario == "unit_mismatch" and params.get("unit_factor") is not None:
        return f"Numbers in {name} were multiplied by {decimal_text(params['unit_factor'])} to mimic a unit mix-up."
    if scenario == "missing_values":
        return f"Values in {name} were deliberately left blank."
    if scenario == "numeric_spikes":
        return f"Numbers in {name} were deliberately pushed to extreme values."
    return f"{plain(scenario)} in {name}."


def recovery_scope(outcome, candidate, flagged, manual, needs_review):
    """Describe only the suggested copy that actually changed rows."""
    repaired = []
    if (outcome == "recommended_recovery" and candidate and candidate.get("applied")
            and (candidate.get("rows_modified") or 0) > 0):
        repaired = list(candidate.get("target_features") or [])
    pending = list(dict.fromkeys([*manual, *(name for name in flagged if name not in repaired)]))
    review = bool(needs_review or pending or outcome == "manual_review_required")
    label = plain(outcome)
    if repaired and review:
        label = "Partial repair · review needed"
    elif review and "review" not in label.lower():
        label += " · review needed"
    return dict(repaired=repaired, pending=pending, review=review, outcome=label)


def saved_recovery_scope(run):
    diag = run.get("diagnosis") or {}
    ev = run.get("evaluation") or {}
    summary = run.get("summary") or {}
    selected = ev.get("recommended_candidate_id") or summary.get("recommended_candidate_id")
    candidate = next((c for c in ev.get("candidate_evaluations", []) if selected and c.get("candidate_id") == selected), None)
    return recovery_scope(
        ev.get("recommendation_outcome") or summary.get("recommendation_outcome"), candidate,
        diag.get("flagged_features") or [],
        [f["feature"] for f in diag.get("feature_findings", []) if f.get("requires_manual_review")],
        diag.get("schema_issues") or diag.get("overall_status") in ("manual_review_required", "schema_invalid"),
    )


def repair_result(run, unit=""):
    ev = run.get("evaluation") or {}
    summary = run.get("summary") or {}
    outcome = ev.get("recommendation_outcome") or summary.get("recommendation_outcome")
    selected = ev.get("recommended_candidate_id") or summary.get("recommended_candidate_id")
    cand = next((c for c in ev.get("candidate_evaluations", []) if c.get("candidate_id") == selected and c.get("applied")), None)
    scope = saved_recovery_scope(run)
    parts = []
    if cand:
        cols = ", ".join(cand.get("target_features") or [])
        action = plain(selected)
        if str(selected).startswith("unit_conversion_"):
            rule = next((f.get("matched_unit_rule") for f in (run.get("diagnosis") or {}).get("feature_findings", [])
                         if f.get("feature") in (cand.get("target_features") or []) and f.get("matched_unit_rule")), {})
            if rule.get("repair_multiplier") is not None:
                action = f"Multiply by {decimal_text(rule['repair_multiplier'])} to convert units"
        if scope["repaired"]:
            parts.append(f"The app repaired {cols} on the test copy. Method — {action}.")
        else:
            parts.append(f"On a copy of {cols or 'the data'}, the app tried this repair — {action}.")
        if cand.get("rows_modified") is not None:
            parts.append(f"Rows changed by this repair — {cand['rows_modified']:,}.")
    if outcome == "manual_review_required":
        parts.append("No automatic fix was selected. Check the warnings in Diagnosis before changing any values.")
    elif outcome == "no_repair_needed":
        parts.append("The checks found no problem that needed a repair. No fix was applied.")
    elif outcome == "rejected_harmful_or_no_gain":
        parts.append("No fix was recommended. Review the safety checks and error scores in Diagnosis & Recovery.")
    before = (ev.get("corrupted_metrics") or {}).get("mae", summary.get("corrupted_mae"))
    after = ((cand or {}).get("metrics") or {}).get("mae", summary.get("repaired_mae"))
    clean = (ev.get("clean_metrics") or {}).get("mae", summary.get("clean_mae"))
    if not ev.get("has_labels", summary.get("has_labels", before is not None)):
        parts.append("Actual answers were missing. Include them to check whether predictions improved.")
    elif cand and before is not None and after is not None:
        change = after - before
        if abs(change) <= 1e-9:
            parts.append(f"Average error stayed at {display_number(before)} {unit}. There was no measured improvement.")
        else:
            direction = "fell" if change < 0 else "rose"
            parts.append(f"Average error {direction} from {display_number(before)} to {display_number(after)} {unit}.")
        if clean is not None and after > clean + 1e-9:
            parts.append(f"Error is still above the original {display_number(clean)} {unit}. Check the affected values.")
    if scope["pending"]:
        names = ", ".join(scope["pending"])
        verb = "needs" if len(scope["pending"]) == 1 else "need"
        parts.append(f"{names} still {verb} manual review.")
    return " ".join(parts) or "The saved results do not show a verified improvement."


METRIC_GUIDE = (
    "MAE is the average size of a prediction mistake. RMSE gives large mistakes more weight. "
    "Lower is better for both. R² compares predictions with always using the average answer. "
    "Higher is better, 1 is perfect and below 0 is worse than using the average."
)
RECOVERY_GUIDE = (
    "Recovery measures how much of the extra average error the repair removed. "
    "Higher is better. At 100%, the error is back to where it started. "
    "Above 100%, the repaired copy has less error than before the incident. "
    "Recovery is not model accuracy. "
    "N/A means there was no score to compare or no extra error to recover."
)
