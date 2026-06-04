"""
csv_validator.py
~~~~~~~~~~~~~~~~
CSV upload validation for the Fraud Detection AI Agent.

Validates analyst-uploaded transaction CSVs before they enter the analysis
pipeline. Returns structured validation results that the UI renders as a
clear, actionable error report rather than a raw pandas exception.

Validation checks:
    1.  Required columns present
    2.  No fully empty required columns
    3.  Numeric columns contain parseable numeric values
    4.  Boolean columns contain recognisable boolean values
    5.  transaction_hour is within 0-23
    6.  failed_auth_attempts and account_age_days are non-negative
    7.  amount and avg_transaction_amount are positive
    8.  merchant_category contains recognised values (advisory warning)
    9.  transaction_id uniqueness (advisory warning)
    10. Row count sanity

Usage:
    from csv_validator import validate_csv
    result = validate_csv(df)
    if not result.is_valid:
        # render result.errors in the UI
"""

from dataclasses import dataclass, field


REQUIRED_COLUMNS: list[str] = [
    "transaction_id",
    "amount",
    "merchant_category",
    "is_foreign_transaction",
    "rapid_succession",
    "transaction_hour",
    "new_device",
    "account_age_days",
    "failed_auth_attempts",
]

OPTIONAL_COLUMNS: list[str] = [
    "previous_fraud_flag",
    "avg_transaction_amount",
]

NUMERIC_COLUMNS: list[str] = [
    "amount",
    "transaction_hour",
    "account_age_days",
    "failed_auth_attempts",
    "avg_transaction_amount",
]

BOOLEAN_COLUMNS: list[str] = [
    "is_foreign_transaction",
    "rapid_succession",
    "new_device",
    "previous_fraud_flag",
]

VALID_MERCHANT_CATEGORIES: frozenset[str] = frozenset([
    "Grocery", "Retail", "Restaurant", "Pharmacy", "Utilities",
    "Healthcare", "Subscription", "Travel", "Education", "Fuel",
    "Gambling", "Crypto Exchange", "Wire Transfer", "Adult Content",
    "Pawn Shop", "Money Service",
])

VALID_BOOLEAN_STRINGS: frozenset[str] = frozenset([
    "true", "false", "1", "0", "yes", "no",
])


@dataclass
class ValidationIssue:
    """A single validation issue found in the uploaded CSV.

    Attributes:
        severity: "error" blocks analysis. "warning" is advisory only.
        column: Column name the issue relates to, or None for dataset-level.
        message: Human-readable description of the issue.
        affected_rows: Row indices (0-based DataFrame index) where found.
    """
    severity: str
    column: str | None
    message: str
    affected_rows: list[int] = field(default_factory=list)

    @property
    def is_error(self) -> bool:
        """Return True if this issue blocks analysis."""
        return self.severity == "error"

    @property   
    def row_summary(self) -> str:
        """Return a compact row reference string for display.

        Row numbers are shown as spreadsheet rows (index + 2, accounting
        for the header row) so the analyst can locate them in their file.
        """
        if not self.affected_rows:
            return ""
        display = [str(r + 2) for r in self.affected_rows[:5]]
        suffix = (
            f" (+{len(self.affected_rows) - 5} more)"
            if len(self.affected_rows) > 5
            else ""
        )
        return f"Row(s): {', '.join(display)}{suffix}"


@dataclass
class ValidationResult:
    """Complete result of a CSV validation pass.

    Attributes:
        is_valid: True if no blocking errors were found.
        issues: All ValidationIssue objects, errors first.
        row_count: Total number of data rows.
        column_count: Total number of columns.
    """
    is_valid: bool
    issues: list[ValidationIssue]
    row_count: int
    column_count: int

    @property
    def errors(self) -> list[ValidationIssue]:
        """Return only blocking error issues."""
        return [i for i in self.issues if i.is_error]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return only advisory warning issues."""
        return [i for i in self.issues if not i.is_error]

    @property
    def error_count(self) -> int:
        """Return count of blocking errors."""
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        """Return count of advisory warnings."""
        return len(self.warnings)


def validate_csv(df) -> ValidationResult:
    """Validate an uploaded transactions DataFrame.

    All checks are run before returning so the analyst sees every issue
    in a single pass rather than fixing one error at a time.

    Args:
        df: A pandas DataFrame loaded from the analyst's uploaded CSV.

    Returns:
        ValidationResult with is_valid=True only if no blocking errors found.
    """
    import pandas as pd

    issues: list[ValidationIssue] = []
    present_cols = set(df.columns.tolist())

    # Check 1: Required columns present
    missing_required = [c for c in REQUIRED_COLUMNS if c not in present_cols]
    if missing_required:
        issues.append(
            ValidationIssue(
                severity="error",
                column=None,
                message=(
                    f"Missing required columns: "
                    f"{', '.join(f'`{c}`' for c in missing_required)}. "
                    "These columns must be present for analysis to run."
                ),
            )
        )
        return ValidationResult(
            is_valid=False,
            issues=issues,
            row_count=len(df),
            column_count=len(df.columns),
        )

    # Check 2: No fully empty required columns
    for col in REQUIRED_COLUMNS:
        if col in df.columns and df[col].isna().all():
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=col,
                    message=f"Column `{col}` is entirely empty.",
                )
            )

    # Check 3: Numeric columns parseable
    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        bad_mask = pd.to_numeric(df[col], errors="coerce").isna() & df[col].notna()
        bad_rows = df.index[bad_mask].tolist()
        if bad_rows:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=col,
                    message=f"Column `{col}` contains non-numeric values.",
                    affected_rows=bad_rows,
                )
            )

    # Check 4: Boolean columns recognisable
    def _is_valid_bool(val) -> bool:
        if isinstance(val, bool):
            return True
        if isinstance(val, (int, float)):
            return val in (0, 1)
        if isinstance(val, str):
            return val.strip().lower() in VALID_BOOLEAN_STRINGS
        return False

    for col in BOOLEAN_COLUMNS:
        if col not in df.columns:
            continue
        bad_rows = [
            i for i, v in enumerate(df[col])
            if pd.notna(v) and not _is_valid_bool(v)
        ]
        if bad_rows:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=col,
                    message=(
                        f"Column `{col}` contains unrecognised values. "
                        "Expected True/False, 1/0, or yes/no."
                    ),
                    affected_rows=bad_rows,
                )
            )

    # Check 5: transaction_hour in 0-23
    if "transaction_hour" in df.columns:
        numeric_hours = pd.to_numeric(df["transaction_hour"], errors="coerce")
        bad_rows = df.index[
            numeric_hours.notna() & ((numeric_hours < 0) | (numeric_hours > 23))
        ].tolist()
        if bad_rows:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column="transaction_hour",
                    message="Values outside valid range 0-23.",
                    affected_rows=bad_rows,
                )
            )

    # Check 6: Non-negative integer fields
    for col in ("account_age_days", "failed_auth_attempts"):
        if col not in df.columns:
            continue
        numeric_vals = pd.to_numeric(df[col], errors="coerce")
        bad_rows = df.index[numeric_vals.notna() & (numeric_vals < 0)].tolist()
        if bad_rows:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=col,
                    message=f"Column `{col}` contains negative values.",
                    affected_rows=bad_rows,
                )
            )

    # Check 7: Positive amount and avg_transaction_amount
    for col in ("amount", "avg_transaction_amount"):
        if col not in df.columns:
            continue
        numeric_vals = pd.to_numeric(df[col], errors="coerce")
        bad_rows = df.index[numeric_vals.notna() & (numeric_vals <= 0)].tolist()
        if bad_rows:
            issues.append(
                ValidationIssue(
                    severity="error",
                    column=col,
                    message=f"Column `{col}` contains zero or negative values.",
                    affected_rows=bad_rows,
                )
            )

    # Check 8: Merchant category recognition (warning)
    if "merchant_category" in df.columns:
        unknown = (
            set(df["merchant_category"].dropna().unique()) - VALID_MERCHANT_CATEGORIES
        )
        if unknown:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    column="merchant_category",
                    message=(
                        f"Unrecognised merchant categories: "
                        f"{', '.join(f'`{c}`' for c in sorted(unknown))}. "
                        "RULE_004 will not trigger for these values."
                    ),
                )
            )

    # Check 9: Duplicate transaction IDs (warning)
    if "transaction_id" in df.columns:
        dupes = df["transaction_id"][df["transaction_id"].duplicated()].tolist()
        if dupes:
            sample = ", ".join(str(d) for d in dupes[:5])
            suffix = f" (+{len(dupes) - 5} more)" if len(dupes) > 5 else ""
            issues.append(
                ValidationIssue(
                    severity="warning",
                    column="transaction_id",
                    message=(
                        f"Duplicate transaction IDs: {sample}{suffix}. "
                        "May cause unexpected behaviour in the transaction selector."
                    ),
                )
            )

    # Check 10: Row count sanity
    if len(df) == 0:
        issues.append(
            ValidationIssue(
                severity="error",
                column=None,
                message="The uploaded file contains no data rows.",
            )
        )
    elif len(df) > 10_000:
        issues.append(
            ValidationIssue(
                severity="warning",
                column=None,
                message=(
                    f"File contains {len(df):,} rows. "
                    "Large datasets may affect UI performance."
                ),
            )
        )

    has_errors = any(i.is_error for i in issues)
    return ValidationResult(
        is_valid=not has_errors,
        issues=issues,
        row_count=len(df),
        column_count=len(df.columns),
    )