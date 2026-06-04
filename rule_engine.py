"""
rule_engine.py
~~~~~~~~~~~~~~
Deterministic Rule Engine for the Fraud Detection AI Agent.

Loads a structured rule configuration from rules.json and evaluates any
given transaction dictionary against all defined rules.

Rule weights are calibrated so that all rules firing simultaneously produces
a score of exactly 100, making the score a true percentage of maximum
possible risk.

The engine supports a special operator — exceeds_multiple_of — that
compares one field against a multiple of another field in the same
transaction. This enables rules like "amount > 3 x avg_transaction_amount"
without hardcoding the comparison into application code.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TriggeredRule:
    """Represents a single rule that fired for a given transaction.

    Attributes:
        rule_id: Unique rule identifier (e.g., "RULE_001").
        name: Human-readable rule name.
        description: Plain-language explanation of the rule.
        category: Grouping category (e.g., "Amount Anomaly").
        severity: Severity level string ("LOW", "MEDIUM", "HIGH").
        risk_weight: Integer risk contribution.
        field: The transaction field that was evaluated.
        actual_value: The value of that field in this transaction.
    """
    rule_id: str
    name: str
    description: str
    category: str
    severity: str
    risk_weight: int
    field: str
    actual_value: Any


@dataclass
class RuleEngineResult:
    """Encapsulates the complete output of a rule engine evaluation pass.

    Attributes:
        triggered_rules: Ordered list of TriggeredRule objects.
        risk_score: Cumulative risk score (0-100). Since all rule weights
            sum to 100 this is a true percentage of maximum possible risk.
        classification: Preliminary label derived from configured thresholds.
        total_rules_evaluated: Number of rules checked including non-triggered.
    """
    triggered_rules: list[TriggeredRule] = field(default_factory=list)
    risk_score: int = 0
    classification: str = "Legitimate"
    total_rules_evaluated: int = 0

    @property
    def triggered_count(self) -> int:
        """Return number of rules that were triggered."""
        return len(self.triggered_rules)

    def to_summary_dict(self) -> dict:
        """Serialise result to a plain dict suitable for LLM prompt injection.

        Returns:
            Dictionary with risk score, classification, and triggered rule
            details.
        """
        return {
            "risk_score": self.risk_score,
            "preliminary_classification": self.classification,
            "rules_triggered_count": self.triggered_count,
            "triggered_rules": [
                {
                    "id": r.rule_id,
                    "name": r.name,
                    "category": r.category,
                    "severity": r.severity,
                    "risk_weight": r.risk_weight,
                    "description": r.description,
                    "field_evaluated": r.field,
                    "actual_value": r.actual_value,
                }
                for r in self.triggered_rules
            ],
        }


# ---------------------------------------------------------------------------
# Rule Engine
# ---------------------------------------------------------------------------


class RuleEngine:
    """Loads and evaluates deterministic fraud detection rules.

    Supports the following operators in rules.json:
        greater_than        : field > threshold
        less_than           : field < threshold
        equals              : field == threshold (bool or string)
        in_list             : field in threshold (list)
        in_range            : threshold[0] <= field <= threshold[1]
        exceeds_multiple_of : field > threshold * reference_field
                              (requires reference_field key in rule definition)

    Args:
        rules_path: Path to the rules.json configuration file.

    Raises:
        FileNotFoundError: If rules_path does not exist.
        ValueError: If the JSON is malformed or missing required keys.
    """

    _REQUIRED_RULE_KEYS: frozenset[str] = frozenset(
        {"id", "name", "description", "field", "operator",
         "threshold", "risk_weight", "category", "severity"}
    )

    def __init__(self, rules_path: str | Path = "rules.json") -> None:
        self._rules_path = Path(rules_path)
        self._rules: list[dict] = []
        self._thresholds: dict = {}
        self._load_rules()

    def _load_rules(self) -> None:
        """Parse and validate the rules JSON file.

        Raises:
            FileNotFoundError: If the file is absent.
            ValueError: If required keys are missing from any rule entry.
        """
        if not self._rules_path.exists():
            raise FileNotFoundError(
                f"Rules configuration not found at '{self._rules_path}'. "
                "Ensure 'rules.json' is in the project root directory."
            )

        with self._rules_path.open("r", encoding="utf-8") as fh:
            config = json.load(fh)

        raw_rules: list[dict] = config.get("rules", [])
        if not raw_rules:
            raise ValueError(
                "'rules.json' contains no rule definitions under the 'rules' key."
            )

        for rule in raw_rules:
            missing = self._REQUIRED_RULE_KEYS - rule.keys()
            if missing:
                raise ValueError(
                    f"Rule '{rule.get('id', 'UNKNOWN')}' is missing "
                    f"required keys: {missing}"
                )

        self._rules = raw_rules
        self._thresholds = config.get(
            "risk_thresholds",
            {"legitimate_max": 25, "suspicious_max": 60, "likely_fraud_min": 61},
        )

        total_weight = sum(r["risk_weight"] for r in self._rules)
        logger.info(
            "RuleEngine loaded %d rules from '%s'. "
            "Total weight (all rules firing): %d.",
            len(self._rules), self._rules_path, total_weight,
        )

    def _evaluate_single_rule(self, rule: dict, transaction: dict) -> bool:
        """Test whether a single rule fires for the given transaction.

        Handles all supported operators including exceeds_multiple_of which
        compares the rule's field against a multiple of a second field
        (reference_field) also present in the transaction.

        Args:
            rule: Rule definition dict from rules.json.
            transaction: Transaction data dict.

        Returns:
            True if the rule condition is satisfied, False otherwise.
        """
        field_name: str = rule["field"]
        operator: str = rule["operator"]
        threshold = rule["threshold"]
        value = transaction.get(field_name)

        if value is None:
            logger.debug(
                "Field '%s' not present in transaction; rule '%s' skipped.",
                field_name, rule["id"],
            )
            return False

        try:
            if operator == "greater_than":
                return float(value) > float(threshold)

            if operator == "less_than":
                return float(value) < float(threshold)

            if operator == "equals":
                if isinstance(threshold, bool):
                    return bool(value) == threshold
                return str(value).strip().lower() == str(threshold).strip().lower()

            if operator == "in_list":
                return str(value).strip() in [str(t).strip() for t in threshold]

            if operator == "in_range":
                return float(threshold[0]) <= float(value) <= float(threshold[1])

            if operator == "exceeds_multiple_of":
                # Compares: field > threshold * reference_field
                # reference_field must be present in both the rule definition
                # and the transaction dict. If the reference field is missing
                # or zero the rule does not fire to avoid false positives.
                reference_field = rule.get("reference_field")
                if not reference_field:
                    logger.warning(
                        "Rule '%s' uses 'exceeds_multiple_of' but has no "
                        "'reference_field' defined; skipping.",
                        rule["id"],
                    )
                    return False

                reference_value = transaction.get(reference_field)
                if reference_value is None:
                    logger.debug(
                        "Reference field '%s' not present in transaction; "
                        "rule '%s' skipped.",
                        reference_field, rule["id"],
                    )
                    return False

                ref_float = float(reference_value)
                if ref_float <= 0:
                    logger.debug(
                        "Reference field '%s' is zero or negative (%.2f); "
                        "rule '%s' skipped to avoid false positive.",
                        reference_field, ref_float, rule["id"],
                    )
                    return False

                return float(value) > float(threshold) * ref_float

        except (TypeError, ValueError) as exc:
            logger.warning(
                "Type error evaluating rule '%s' on field '%s' (value=%r): %s",
                rule["id"], field_name, value, exc,
            )
            return False

        logger.warning(
            "Unknown operator '%s' in rule '%s'; skipping.", operator, rule["id"]
        )
        return False

    def _derive_classification(self, risk_score: int) -> str:
        """Map a numeric risk score to a classification label.

        Args:
            risk_score: Risk score in [0, 100].

        Returns:
            One of "Legitimate", "Suspicious", or "Likely Fraud".
        """
        if risk_score <= self._thresholds.get("legitimate_max", 25):
            return "Legitimate"
        if risk_score <= self._thresholds.get("suspicious_max", 60):
            return "Suspicious"
        return "Likely Fraud"

    def evaluate(self, transaction: dict) -> RuleEngineResult:
        """Evaluate a transaction against all loaded rules.

        Args:
            transaction: Dict containing transaction fields. Unknown fields
                are safely ignored; missing fields cause the relevant rule
                to be skipped with a debug log.

        Returns:
            A fully populated RuleEngineResult instance.

        Raises:
            TypeError: If transaction is not a dict.
        """
        if not isinstance(transaction, dict):
            raise TypeError(
                f"'transaction' must be a dict, got {type(transaction).__name__}."
            )

        triggered: list[TriggeredRule] = []
        risk_score: int = 0

        for rule in self._rules:
            fired = self._evaluate_single_rule(rule, transaction)
            if fired:
                triggered.append(
                    TriggeredRule(
                        rule_id=rule["id"],
                        name=rule["name"],
                        description=rule["description"],
                        category=rule["category"],
                        severity=rule["severity"],
                        risk_weight=rule["risk_weight"],
                        field=rule["field"],
                        actual_value=transaction.get(rule["field"]),
                    )
                )
                risk_score += rule["risk_weight"]
                logger.debug(
                    "Rule '%s' TRIGGERED (weight=%d).",
                    rule["id"], rule["risk_weight"],
                )

        classification = self._derive_classification(risk_score)

        result = RuleEngineResult(
            triggered_rules=triggered,
            risk_score=risk_score,
            classification=classification,
            total_rules_evaluated=len(self._rules),
        )

        logger.info(
            "Evaluation complete | score=%d | class=%s | triggered=%d/%d",
            risk_score, classification,
            result.triggered_count, len(self._rules),
        )
        return result

    @property
    def rule_count(self) -> int:
        """Return the total number of loaded rules."""
        return len(self._rules)

    @property
    def thresholds(self) -> dict:
        """Return the risk threshold configuration dict."""
        return dict(self._thresholds)