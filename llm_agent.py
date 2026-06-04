"""
llm_agent.py
~~~~~~~~~~~~
LangGraph Autonomous ReAct Agent for Fraud Detection.

Architecture:
    This implements a true autonomous Tool-Calling loop using LangGraph.
    The LLM is provided with a tool (`fetch_fraud_context`) and autonomously 
    decides to call it to retrieve the rule engine data.
    
    The prompt is hardened using Context Injection and strictly forbids
    the use of bullet points/lists to guarantee a natural narrative paragraph.
"""

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from rule_engine import RuleEngine, RuleEngineResult
from tools import fetch_fraud_context, GLOBAL_STATE, _derive_confidence, _derive_action

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compliance disclaimer
# ---------------------------------------------------------------------------

_COMPLIANCE_DISCLAIMER = (
    "This AI-generated assessment is for analyst assistance and not a final fraud determination. "
    "All findings must be reviewed and validated by a qualified human fraud analyst."
)

# ---------------------------------------------------------------------------
# Fallback response
# ---------------------------------------------------------------------------

def _build_fallback_response(reason: str) -> dict:
    return {
        "classification": "Suspicious",
        "confidence_level": "Low",
        "reasoning_summary": "LLM agent loop could not be completed. Manual review is strongly recommended.",
        "key_risk_factors": ["LLM service unavailable — rule engine signals only"],
        "recommended_action": "Escalate to Senior Analyst",
        "action_rationale": f"Automatic escalation due to LLM service error: {reason}. Human review is mandatory.",
        "compliance_disclaimer": _COMPLIANCE_DISCLAIMER,
        "_llm_error": reason,
    }

# ---------------------------------------------------------------------------
# LLM Agent (LangGraph ReAct)
# ---------------------------------------------------------------------------

class FraudLLMAgent:
    """True autonomous tool-calling agent using LangGraph."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout: int = 120,
        engine: RuleEngine | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._temperature = temperature
        self._timeout = timeout
        self.engine = engine
        
        self._llm: ChatOllama | None = None
        self._agent = None
        self._tools = [fetch_fraud_context]

        self._init_agent()

    def _init_agent(self) -> None:
        """Initialise ChatOllama and compile the LangGraph ReAct agent."""
        try:
            self._llm = ChatOllama(
                model=self._model,
                base_url=self._base_url,
                temperature=self._temperature,
                timeout=self._timeout,
            )
            self._agent = create_react_agent(self._llm, tools=self._tools)
            logger.info("FraudLLMAgent (LangGraph) initialised with model='%s'.", self._model)
        except Exception as exc:
            logger.error("Failed to initialise LangGraph Agent: %s", exc)
            self._llm = None
            self._agent = None

    def analyze(
        self,
        transaction: dict,
        rule_result: RuleEngineResult,
    ) -> dict[str, Any]:
        
        if self._agent is None:
            return _build_fallback_response("Agent not initialised. Check Ollama and LangGraph.")

        # Set global state for the tool to read
        GLOBAL_STATE["rule_result"] = rule_result

        # Calculate deterministic fields
        triggered_rule_ids = [r.rule_id for r in rule_result.triggered_rules]
        triggered_categories = [r.category for r in rule_result.triggered_rules]
        confidence = _derive_confidence(rule_result.classification, rule_result.risk_score, rule_result.triggered_count)
        action = _derive_action(rule_result.classification, rule_result.risk_score, triggered_rule_ids, triggered_categories)

        # -------------------------------------------------------------------
        # Refined Prompt: No Lists, strictly enforced headers.
        # -------------------------------------------------------------------
        sys_prompt = """You are a highly professional banking fraud analysis agent.
You MUST call the 'fetch_fraud_context' tool to retrieve the transaction's risk data.

After receiving the tool's output, write your final assessment. 
You must use EXACTLY these two headers:

REASONING:
Write a cohesive paragraph (3 to 5 sentences) explaining why the transaction received its Classification. You must weave the exact 'Triggered Rules' into your natural narrative. Do NOT use bullet points or numbered lists. Use ONLY the exact numbers provided in the Transaction Details. If no rules triggered, state it aligns with normal behavior. Do NOT mention the Recommended Action here.

RATIONALE:
Write 1 to 2 sentences explaining exactly why the 'Recommended Action' provided by the tool is the most appropriate next step for these specific anomalies. Be specific to the transaction.

Do NOT output JSON. Just output the text under the two headers.
"""
        
        tx_id = transaction.get('transaction_id', 'UNKNOWN')
        amt = transaction.get('amount', 0)
        avg_amt = transaction.get('avg_transaction_amount', 0)
        merchant = transaction.get('merchant_category', 'Unknown')
        country = transaction.get('country', 'Unknown')
        hour = transaction.get('transaction_hour', 'Unknown')
        age = transaction.get('account_age_days', 'Unknown')
        rapid = transaction.get('rapid_succession', False)
        new_device = transaction.get('new_device', False)
        prev_fraud = transaction.get('previous_fraud_flag', False)
        failed_auth = transaction.get('failed_auth_attempts', 0)
        
        human_msg = f"""Analyze transaction {tx_id}.

TRANSACTION DETAILS:
- Amount: ₹{amt} INR (Account Average: ₹{avg_amt} INR)
- Merchant Category: {merchant}
- Location: {country}
- Time of Transaction: {hour}:00
- Account Age: {age} days
- Rapid Succession Flag: {rapid}
- New/Unrecognised Device: {new_device}
- Previously Flagged for Fraud: {prev_fraud}
- Failed Auth Attempts: {failed_auth}"""

        try:
            inputs = {"messages": [SystemMessage(content=sys_prompt), HumanMessage(content=human_msg)]}
            
            response = self._agent.invoke(inputs)
            final_message = response["messages"][-1].content
            logger.debug("Raw Agent output: %s", final_message)

            output_text = final_message.replace("`", "").strip()
            reasoning_text = "This transaction exhibits risk patterns that require further review."
            rationale_text = "The recommended action mitigates the identified risks."

            # Robust header parsing
            if "RATIONALE:" in output_text:
                parts = output_text.split("RATIONALE:", 1)
                reasoning_text = parts[0].replace("REASONING:", "").strip()
                rationale_text = parts[1].strip()
            elif "Rationale:" in output_text:
                parts = output_text.split("Rationale:", 1)
                reasoning_text = parts[0].replace("Reasoning:", "").replace("REASONING:", "").strip()
                rationale_text = parts[1].strip()
            else:
                reasoning_text = output_text.replace("REASONING:", "").strip()

            if action.lower() in reasoning_text.lower():
                # Case-insensitive removal
                import re
                reasoning_text = re.sub(re.escape(action), "", reasoning_text, flags=re.IGNORECASE)
                reasoning_text = reasoning_text.strip(" .-,") + "."
            triggered_names = [r.name for r in rule_result.triggered_rules]
            key_risk_factors = triggered_names if triggered_names else ["No rule-based risk factors identified"]

            final_output = {
                "classification": rule_result.classification,
                "confidence_level": confidence,
                "reasoning_summary": reasoning_text,
                "key_risk_factors": key_risk_factors,
                "recommended_action": action,
                "action_rationale": rationale_text,
                "compliance_disclaimer": _COMPLIANCE_DISCLAIMER,
            }

            logger.info("LangGraph loop complete | action=%s", final_output["recommended_action"])
            return final_output

        except Exception as exc:
            msg = f"Agent execution error: {type(exc).__name__}: {exc}"
            logger.error(msg)
            return _build_fallback_response(msg)

    @property
    def model_name(self) -> str:
        return self._model

    def health_check(self) -> tuple[bool, str]:
        if self._llm is None:
            return False, "LLM not initialised."
        try:
            probe = ChatOllama(
                model=self._model,
                base_url=self._base_url,
                temperature=self._temperature,
                timeout=30,
            ).invoke([HumanMessage(content="Reply with: ok")])
            content = probe.content if hasattr(probe, "content") else str(probe)
            if content:
                return True, f"Ollama reachable. Model: {self._model}"
            return False, "Ollama returned an empty response."
        except Exception as exc:
            return False, f"Health check failed: {type(exc).__name__}: {exc}"