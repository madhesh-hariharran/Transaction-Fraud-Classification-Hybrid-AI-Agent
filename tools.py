"""
tools.py
~~~~~~~~
Contains the deterministic math helpers and the single LangChain tool 
used by the agent to fetch the rule engine context.
"""

from langchain_core.tools import tool
from rule_engine import RuleEngineResult

# Global state to pass data into the stateless LangChain tool safely
GLOBAL_STATE = {
    "rule_result": None
}

def _derive_confidence(classification: str, risk_score: int, triggered_count: int) -> str:
    """Derive confidence level from classification and risk score."""
    if classification == "Legitimate":
        if risk_score <= 8: return "High"
        elif risk_score <= 17: return "Medium"
        else: return "Low"
    elif classification == "Suspicious":
        if risk_score <= 35: return "Low"
        elif risk_score <= 50: return "High"
        else: return "Medium"
    else:  # Likely Fraud
        if risk_score <= 70: return "Low"
        elif risk_score <= 85: return "Medium"
        else: return "High"

def _derive_action(
    classification: str,
    risk_score: int,
    triggered_rule_ids: list[str],
    triggered_categories: list[str],
) -> str:
    """Derive recommended action from classification, score, and triggered rules."""
    soft_only_rules = {"RULE_002", "RULE_006", "RULE_008"}
    hard_categories = {"Amount Anomaly", "Velocity Anomaly", "Merchant Risk", "Account History"}
    triggered_set = set(triggered_rule_ids)
    triggered_cat_set = set(triggered_categories)

    is_soft_only = (
        triggered_set.issubset(soft_only_rules)
        and not triggered_cat_set.intersection(hard_categories)
    )

    if classification == "Legitimate":
        if risk_score <= 8: return "No Action Required"
        elif risk_score <= 17: return "Monitor Account"
        else: return "Request Customer Verification"
    elif classification == "Suspicious":
        if is_soft_only and len(triggered_set) <= 2:
            return "Request Customer Verification"
        if risk_score < 45: return "Monitor Account"
        return "Escalate to Senior Analyst"
    else:  # Likely Fraud
        if risk_score >= 80: return "Recommend Temporary Block Pending Review"
        return "Escalate to Senior Analyst"

@tool
def fetch_fraud_context(transaction_id: str) -> str:
    """Call this tool FIRST to retrieve the risk score, triggered rules, and mandated action for the transaction."""
    res = GLOBAL_STATE.get("rule_result")
    if not res:
        return "Error: No transaction context loaded."
    
    triggered_ids = [r.rule_id for r in res.triggered_rules]
    triggered_cats = [r.category for r in res.triggered_rules]
    
    action = _derive_action(res.classification, res.risk_score, triggered_ids, triggered_cats)
    rule_names = ", ".join([r.name for r in res.triggered_rules]) if res.triggered_rules else "No risk rules triggered."
    
    return (
        f"Classification: {res.classification}\n"
        f"Risk Score: {res.risk_score}/100\n"
        f"Recommended Action: {action}\n"
        f"Triggered Rules: {rule_names}"
    )