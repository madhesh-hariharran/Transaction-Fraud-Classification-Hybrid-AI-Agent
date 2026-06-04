"""
app.py
~~~~~~
Streamlit UI for the Fraud Detection AI Agent.

CSS is imported from ui/styles.py. All colors are defined as CSS custom
properties in that file — edit ui/styles.py to retheme the application.

Run with:
    streamlit run app.py
"""

import json
import logging
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from csv_validator import validate_csv, ValidationResult
from llm_agent import FraudLLMAgent
from rule_engine import RuleEngine, RuleEngineResult
from ui.styles import COLORS, get_css

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CSV_PATH = Path("transactions.csv")
OLLAMA_MODEL = "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434"

KNOWN_MERCHANT_CATEGORIES = [
    "Grocery", "Retail", "Restaurant", "Pharmacy", "Utilities",
    "Healthcare", "Subscription", "Travel", "Education", "Fuel",
    "Gambling", "Crypto Exchange", "Wire Transfer", "Adult Content",
    "Pawn Shop", "Money Service",
]

KNOWN_BANKS = [
    "HDFC Bank", "SBI", "ICICI Bank", "Axis Bank", "Kotak Mahindra",
    "Tamilnad Mercantile Bank", "Federal Bank", "IndusInd Bank",
    "Yes Bank", "Punjab National Bank", "Other",
]

KNOWN_TRANSACTION_TYPES = ["Debit", "Credit", "Transfer", "Purchase"]

KNOWN_COUNTRIES = [
    "India",
    "United States", "United Kingdom", "Singapore", "UAE",
    "Nigeria", "Romania", "Russia", "Ukraine",
    "North Korea", "Cayman Islands", "Anonymous VPN",
    "Other",
]

_CLASSIFICATION_STYLES: dict[str, dict] = {
    "Legitimate": {
        "color": COLORS["legit_color"],
        "bg": COLORS["legit_bg"],
        "border": COLORS["legit_border"],
    },
    "Suspicious": {
        "color": COLORS["susp_color"],
        "bg": COLORS["susp_bg"],
        "border": COLORS["susp_border"],
    },
    "Likely Fraud": {
        "color": COLORS["fraud_color"],
        "bg": COLORS["fraud_bg"],
        "border": COLORS["fraud_border"],
    },
}

_SEVERITY_COLORS: dict[str, str] = {
    "LOW": COLORS["severity_low"],
    "MEDIUM": COLORS["severity_medium"],
    "HIGH": COLORS["severity_high"],
}

_ACTION_COLORS: dict[str, str] = {
    "No Action Required": COLORS["action_no_action"],
    "Monitor Account": COLORS["action_monitor"],
    "Request Customer Verification": COLORS["action_verify"],
    "Escalate to Senior Analyst": COLORS["action_escalate"],
    "Recommend Temporary Block Pending Review": COLORS["action_block"],
}

_BADGE_COLORS: dict[str, tuple[str, str]] = {
    "Legitimate": (COLORS["legit_color"], COLORS["legit_badge_bg"]),
    "Suspicious": (COLORS["susp_color"], COLORS["susp_badge_bg"]),
    "Likely Fraud": (COLORS["fraud_color"], COLORS["fraud_badge_bg"]),
}

_NAV_PAGES = ["Dataset Overview", "Transaction Analysis", "Manual Entry"]

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Fraud Detection AI Agent",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": (
            "Fraud Detection AI Agent\n"
            "Hybrid Rule Engine + LLM Decision-Support System\n"
            "Built with Streamlit, LangChain & Ollama."
        ),
    },
)

st.markdown(get_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resource initialisation
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_rule_engine() -> RuleEngine:
    """Instantiate and cache the RuleEngine."""
    try:
        engine = RuleEngine("rules.json")
        logger.info("RuleEngine loaded (%d rules).", engine.rule_count)
        return engine
    except FileNotFoundError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()


@st.cache_resource(show_spinner=False)
def load_llm_agent(_engine: RuleEngine) -> FraudLLMAgent:
    """Instantiate and cache the FraudLLMAgent.

    Args:
        engine: Initialised RuleEngine passed to the agent so the
            run_rule_engine tool has access to it.

    Returns:
        A FraudLLMAgent with tools bound and engine wired in.
    """
    agent = FraudLLMAgent(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        engine=_engine,
    )
    logger.info("FraudLLMAgent initialised (model=%s).", OLLAMA_MODEL)
    return agent


@st.cache_data(show_spinner=False)
def load_default_csv() -> pd.DataFrame | None:
    """Load transactions.csv if it exists."""
    if DEFAULT_CSV_PATH.exists():
        df = pd.read_csv(DEFAULT_CSV_PATH)
        logger.info("Default CSV loaded: %d rows.", len(df))
        return df
    return None


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    """Initialise all session state keys on first load."""
    defaults = {
        "active_page": "Dataset Overview",
        "analysis_history": [],
        "upload_validation": None,
        # CSV pipeline
        "rule_done": False,
        "llm_done": False,
        "last_transaction_id": None,
        "last_transaction_dict": None,
        "last_selected_row": None,
        "last_rule_result": None,
        "last_llm_output": None,
        "rule_elapsed": None,
        "llm_elapsed": None,
        # Manual entry pipeline
        "me_rule_done": False,
        "me_llm_done": False,
        "me_transaction_dict": None,
        "me_rule_result": None,
        "me_llm_output": None,
        "me_rule_elapsed": None,
        "me_llm_elapsed": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def _append_to_history(
    transaction_dict: dict,
    rule_result: RuleEngineResult,
    llm_output: dict,
) -> None:
    """Append a completed manual analysis to the session history list."""
    entry = {
        "transaction_id": transaction_dict.get("transaction_id", "N/A"),
        "account_holder": transaction_dict.get("account_holder", "Unknown"),
        "amount": transaction_dict.get("amount", 0),
        "merchant_category": transaction_dict.get("merchant_category", "N/A"),
        "classification": llm_output.get("classification", "Suspicious"),
        "risk_score": rule_result.risk_score,
        "timestamp_analyzed": pd.Timestamp.now().strftime("%H:%M:%S"),
        "audit_json": json.dumps(
            {
                "transaction_id": transaction_dict.get("transaction_id"),
                "timestamp_analyzed": pd.Timestamp.now().isoformat(),
                "transaction_details": transaction_dict,
                "rule_engine": rule_result.to_summary_dict(),
                "llm_analysis": {
                    k: v for k, v in llm_output.items() if not k.startswith("_")
                },
            },
            indent=2,
            default=str,
        ),
    }
    st.session_state.analysis_history.insert(0, entry)
    st.session_state.analysis_history = st.session_state.analysis_history[:10]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _render_sidebar_system_status(agent: FraudLLMAgent, engine: RuleEngine) -> str:
    """Render system status block shared between both sidebar modes."""
    st.markdown("**System Status**")
    st.markdown(
        f'<span class="status-dot status-ok"></span>'
        f'<span style="font-size:0.82rem;">Rule Engine &nbsp;'
        f'<code style="font-size:0.75rem;">{engine.rule_count} rules</code></span>',
        unsafe_allow_html=True,
    )
    with st.spinner("Connecting to Ollama..."):
        healthy, health_msg = agent.health_check()
        
    if healthy:
        st.markdown(
            f'<span class="status-dot status-ok"></span>'
            f'<span style="font-size:0.82rem;">Ollama &nbsp;'
            f'<code style="font-size:0.75rem;">{agent.model_name}</code></span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-dot status-err"></span>'
            '<span style="font-size:0.82rem;">Ollama &nbsp; Offline</span>',
            unsafe_allow_html=True,
        )
        st.caption(health_msg)
        st.code(f"ollama serve\nollama pull {agent.model_name}", language="bash")
        
    return agent.model_name


def _render_sidebar_csv(
    agent: FraudLLMAgent,
    engine: RuleEngine,
) -> tuple[pd.DataFrame | None, str]:
    """Render the CSV-mode sidebar with data source selector."""
    with st.sidebar:
        st.markdown("### Fraud Detection Agent")
        st.markdown("---")
        model_name = _render_sidebar_system_status(agent, engine)
        st.markdown("---")
        st.markdown("**CSV Data Source**")
        data_source = st.radio(
            "data_source",
            options=["Default Mock CSV", "Upload CSV"],
            index=0,
            label_visibility="collapsed",
        )

        df: pd.DataFrame | None = None

        if data_source == "Default Mock CSV":
            df = load_default_csv()
            st.session_state.upload_validation = None
            if df is None:
                st.warning(
                    "transactions.csv not found.\n"
                    "Run:\n```\npython generate_mock_data.py\n```"
                )
            else:
                st.caption(f"Loaded transactions.csv — {len(df)} records")
        else:
            uploaded = st.file_uploader(
                "Upload CSV",
                type=["csv"],
                label_visibility="collapsed",
                help=(
                    "Required: transaction_id, amount, merchant_category, "
                    "is_foreign_transaction, rapid_succession, transaction_hour, "
                    "new_device, account_age_days, failed_auth_attempts. "
                    "Optional: previous_fraud_flag, avg_transaction_amount."
                ),
            )
            if uploaded is not None:
                try:
                    candidate_df = pd.read_csv(uploaded)
                    validation = validate_csv(candidate_df)
                    st.session_state.upload_validation = validation
                    if validation.is_valid:
                        df = candidate_df
                        if validation.warning_count > 0:
                            st.caption(
                                f"Loaded — {len(df)} records "
                                f"({validation.warning_count} warning(s), "
                                "see Dataset Overview)"
                            )
                        else:
                            st.caption(f"Loaded — {len(df)} records")
                    else:
                        st.error(
                            f"{validation.error_count} validation error(s). "
                            "See Dataset Overview for details."
                        )
                        df = None
                except Exception as exc:
                    st.error(f"Failed to parse CSV: {exc}")
                    df = None

        st.markdown("---")
        st.markdown("**Notice**")
        st.caption(
            "This system is a decision-support tool only. "
            "All outputs require mandatory human review before "
            "any operational action is taken."
        )

    return df, model_name


def _render_sidebar_manual(
    agent: FraudLLMAgent,
    engine: RuleEngine,
) -> str:
    """Render the Manual Entry sidebar with analysis history."""
    with st.sidebar:
        st.markdown("### Fraud Detection Agent")
        st.markdown("---")
        model_name = _render_sidebar_system_status(agent, engine)
        st.markdown("---")
        st.markdown("**Analysis History**")

        history = st.session_state.analysis_history
        if not history:
            st.caption("No analyses run yet in this session.")
        else:
            st.caption(f"{len(history)} record(s) — most recent first.")
            for i, entry in enumerate(history):
                classification = entry["classification"]
                badge_fg, badge_bg = _BADGE_COLORS.get(
                    classification, ("#2d3748", "#e2e8f0")
                )
                st.markdown(
                    f"""
                    <div class="history-item">
                        <div class="history-item-id">{entry['transaction_id']}</div>
                        <div class="history-item-meta">
                            {entry['account_holder']} &nbsp;|&nbsp;
                            ₹{float(entry['amount']):,.0f}
                        </div>
                        <div class="history-item-meta">
                            {entry['merchant_category']} &nbsp;|&nbsp;
                            {entry['timestamp_analyzed']}
                        </div>
                        <div style="margin-top:4px;">
                            <span class="history-badge"
                                  style="background:{badge_bg};color:{badge_fg};">
                                {classification}
                            </span>
                            <span style="font-size:0.65rem;
                                         color:{COLORS['history_meta_text']};
                                         margin-left:6px;">
                                Risk: {entry['risk_score']}/100
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(
                    f"Audit — {entry['transaction_id']}", expanded=False
                ):
                    st.code(entry["audit_json"], language="json")
                    st.download_button(
                        label="Download",
                        data=entry["audit_json"],
                        file_name=f"fraud_audit_{entry['transaction_id']}.json",
                        mime="application/json",
                        key=f"hist_dl_{i}",
                    )

        st.markdown("---")
        st.markdown("**Notice**")
        st.caption(
            "This system is a decision-support tool only. "
            "All outputs require mandatory human review before "
            "any operational action is taken."
        )

    return model_name


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------


def _render_navbar() -> str:
    """Render the tab-styled navigation bar.

    Uses on_change callback so active_page updates on the first click,
    triggering the correct sidebar without requiring a second interaction.

    Returns:
        Currently selected page name string.
    """
    def _on_nav_change() -> None:
        st.session_state.active_page = st.session_state["_nav_radio"]

    st.radio(
        "nav",
        options=_NAV_PAGES,
        index=_NAV_PAGES.index(st.session_state.active_page),
        horizontal=True,
        label_visibility="collapsed",
        key="_nav_radio",
        on_change=_on_nav_change,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    return st.session_state.active_page


# ---------------------------------------------------------------------------
# Shared UI components
# ---------------------------------------------------------------------------


def _render_header() -> None:
    """Render the top application header bar."""
    st.markdown(
        """
        <div class="app-header">
            <div class="app-header-title">Fraud Detection AI Agent</div>
            <div class="app-header-subtitle">
                Hybrid Rule Engine + LLM Decision-Support System &nbsp;&middot;&nbsp;
                Powered by LangChain &amp; Ollama &nbsp;&middot;&nbsp;
                Offline &amp; Privacy-First
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _stat_card(col, value: str, label: str) -> None:
    """Render a statistic card into a Streamlit column."""
    col.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-card-value">{value}</div>
            <div class="stat-card-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_validation_report(result: ValidationResult) -> None:
    """Render a structured validation report for an uploaded CSV.

    Args:
        result: ValidationResult from validate_csv().
    """
    if result.is_valid and result.warning_count == 0:
        st.success(
            f"CSV validated — {result.row_count} rows, "
            f"{result.column_count} columns, no issues found."
        )
        return

    if result.errors:
        st.error(
            f"**{result.error_count} validation error(s) found.** "
            "Analysis is blocked until these are resolved."
        )
        for issue in result.errors:
            col_label = f"`{issue.column}` — " if issue.column else ""
            st.markdown(
                f"""
                <div style="background:{COLORS['fraud_bg']};
                            border-left:4px solid {COLORS['fraud_color']};
                            border-radius:4px;padding:10px 14px;
                            margin-bottom:8px;font-size:0.82rem;
                            color:{COLORS['text_primary']};">
                    <strong>{col_label}</strong>{issue.message}
                    <div style="font-size:0.75rem;color:{COLORS['text_muted']};
                                margin-top:4px;">{issue.row_summary}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if result.warnings:
        st.warning(
            f"{result.warning_count} advisory warning(s) — analysis can proceed."
        )
        for issue in result.warnings:
            col_label = f"`{issue.column}` — " if issue.column else ""
            st.markdown(
                f"""
                <div style="background:{COLORS['susp_bg']};
                            border-left:4px solid {COLORS['susp_color']};
                            border-radius:4px;padding:10px 14px;
                            margin-bottom:8px;font-size:0.82rem;
                            color:{COLORS['text_primary']};">
                    <strong>{col_label}</strong>{issue.message}
                    <div style="font-size:0.75rem;color:{COLORS['text_muted']};
                                margin-top:4px;">{issue.row_summary}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_risk_gauge(risk_score: int) -> None:
    """Render a Plotly gauge chart for the risk score."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={
                "text": "Risk Score",
                "font": {"size": 13, "color": COLORS["text_label"]},
            },
            number={
                "suffix": " / 100",
                "font": {"size": 26, "color": COLORS["text_primary"]},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": COLORS["border_strong"],
                    "tickfont": {"size": 10},
                },
                "bar": {"color": COLORS["gauge_bar"]},
                "bgcolor": COLORS["surface_subtle"],
                "borderwidth": 1,
                "bordercolor": COLORS["border"],
                "steps": [
                    {"range": [0, 25], "color": COLORS["gauge_low"]},
                    {"range": [25, 60], "color": COLORS["gauge_mid"]},
                    {"range": [60, 100], "color": COLORS["gauge_high"]},
                ],
                "threshold": {
                    "line": {"color": COLORS["gauge_threshold"], "width": 2},
                    "thickness": 0.75,
                    "value": risk_score,
                },
            },
        )
    )
    fig.update_layout(
        height=220,
        margin=dict(t=30, b=10, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")


def _render_rule_engine_results(rule_result: RuleEngineResult) -> None:
    """Render the rule engine analysis panel."""
    st.markdown(
        '<div class="section-label">Rule Engine Analysis</div>',
        unsafe_allow_html=True,
    )

    gauge_col, metrics_col = st.columns([1, 1])
    with gauge_col:
        _render_risk_gauge(rule_result.risk_score)
    with metrics_col:
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Rules Evaluated", rule_result.total_rules_evaluated)
        m2.metric("Rules Triggered", rule_result.triggered_count)
        st.metric("Preliminary Classification", rule_result.classification)

    st.markdown("<br>", unsafe_allow_html=True)

    if rule_result.triggered_count == 0:
        st.success(
            "No fraud rules triggered. Transaction parameters are within "
            "normal operating bounds."
        )
        return

    st.markdown(
        '<div class="section-label">Triggered Rules</div>',
        unsafe_allow_html=True,
    )
    for rule in rule_result.triggered_rules:
        sev_color = _SEVERITY_COLORS.get(rule.severity, COLORS["text_secondary"])
        st.markdown(
            f"""
            <div class="rule-card">
                <div class="rule-card-title">
                    {rule.rule_id} &mdash; {rule.name} &nbsp;
                    <span class="severity-pill"
                          style="background:{sev_color}18;color:{sev_color};
                                 border:1px solid {sev_color}60;">
                        {rule.severity}
                    </span>
                    &nbsp;
                    <span style="font-size:0.72rem;
                                 color:{COLORS['text_muted']};
                                 font-weight:400;">
                        Weight: {rule.risk_weight} pts &nbsp;|&nbsp;
                        Category: {rule.category}
                    </span>
                </div>
                <div class="rule-card-desc">{rule.description}</div>
                <div style="margin-top:6px;font-size:0.75rem;
                            color:{COLORS['text_muted']};">
                    Field: <code>{rule.field}</code>
                    &rarr; <code>{rule.actual_value}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_llm_results(llm_output: dict, rule_result: RuleEngineResult) -> None:
    """Render the LLM agent analysis panel."""
    st.markdown(
        '<div class="section-label">AI Agent Analysis</div>',
        unsafe_allow_html=True,
    )

    if "_llm_error" in llm_output:
        st.warning(
            f"LLM service unavailable: {llm_output['_llm_error']} — "
            "displaying rule-engine assessment only. "
            "Start Ollama to enable full reasoning."
        )

    classification = llm_output.get("classification", "Suspicious")
    style = _CLASSIFICATION_STYLES.get(
        classification, _CLASSIFICATION_STYLES["Suspicious"]
    )
    action = llm_output.get("recommended_action", "Escalate to Senior Analyst")
    confidence = llm_output.get("confidence_level", "Medium")

    st.markdown(
        f"""
        <div class="result-banner"
             style="background:{style['bg']};
                    border-color:{style['border']};
                    border-left-color:{style['color']};">
            <div class="result-banner-classification" style="color:{style['color']};">
                {classification}
            </div>
            <div class="result-banner-meta">
                Confidence: <strong>{confidence}</strong>
                &nbsp;&nbsp;|&nbsp;&nbsp;
                Recommended Action: <strong>{action}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reasoning_col, action_col = st.columns([3, 2])

    with reasoning_col:
        st.markdown(
            '<div class="section-label">Reasoning Summary</div>',
            unsafe_allow_html=True,
        )
        st.info(llm_output.get("reasoning_summary", "No reasoning provided."))
        st.markdown(
            '<div class="section-label">Key Risk Factors</div>',
            unsafe_allow_html=True,
        )
        factors = llm_output.get("key_risk_factors", [])
        if factors:
            for factor in factors:
                st.markdown(
                    f'<div style="font-size:0.82rem;padding:3px 0;'
                    f'color:{COLORS["text_primary"]}">&ndash; {factor}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No specific risk factors identified.")

    with action_col:
        act_color = _ACTION_COLORS.get(action, COLORS["text_primary"])
        st.markdown(
            '<div class="section-label">Recommended Action</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="action-box"
                 style="background:{act_color}0d;border-color:{act_color}60;">
                <div class="action-box-label" style="color:{act_color};">
                    Analyst Recommendation
                </div>
                <div class="action-box-value" style="color:{act_color};">
                    {action}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-label">Action Rationale</div>',
            unsafe_allow_html=True,
        )
        st.caption(llm_output.get("action_rationale", ""))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="disclaimer">
            <div class="disclaimer-title">Compliance Notice</div>
            {llm_output.get("compliance_disclaimer", "")}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_transaction_detail(row: pd.Series) -> None:
    """Render a structured breakdown of a CSV-sourced transaction."""
    st.markdown(
        '<div class="section-label">Transaction Detail</div>',
        unsafe_allow_html=True,
    )
    fields = row.to_dict()
    c1, c2, c3 = st.columns(3)
    c1.metric("Transaction ID", fields.get("transaction_id", "N/A"))
    c2.metric("Amount (INR)", f"₹{float(fields.get('amount', 0)):,.2f}")
    c3.metric("Type", fields.get("transaction_type", "N/A"))

    with st.expander("Full Transaction Record", expanded=False):
        fc1, fc2 = st.columns(2)
        items = list(fields.items())
        mid = len(items) // 2
        for key, val in items[:mid]:
            fc1.markdown(
                f'<div style="font-size:0.8rem;padding:2px 0;">'
                f'<span style="color:{COLORS["text_label"]};">'
                f'{key.replace("_", " ").title()}:</span> '
                f'<code style="font-size:0.75rem;">{val}</code></div>',
                unsafe_allow_html=True,
            )
        for key, val in items[mid:]:
            fc2.markdown(
                f'<div style="font-size:0.8rem;padding:2px 0;">'
                f'<span style="color:{COLORS["text_label"]};">'
                f'{key.replace("_", " ").title()}:</span> '
                f'<code style="font-size:0.75rem;">{val}</code></div>',
                unsafe_allow_html=True,
            )


def _render_timing(rule_elapsed: float, llm_elapsed: float) -> None:
    """Render a compact timing summary row."""
    st.markdown(
        f'<div class="timing-row">'
        f'Rule engine: {rule_elapsed * 1000:.1f} ms'
        f'&nbsp;&nbsp;|&nbsp;&nbsp;'
        f'LLM response: {llm_elapsed:.1f} s'
        f'&nbsp;&nbsp;|&nbsp;&nbsp;'
        f'Total: {(rule_elapsed + llm_elapsed):.1f} s'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_audit_export(
    transaction_id: str,
    transaction_dict: dict,
    rule_result: RuleEngineResult,
    llm_output: dict,
) -> None:
    """Render the audit export section with a JSON download button."""
    st.markdown("---")
    st.markdown(
        '<div class="section-label">Audit Export</div>',
        unsafe_allow_html=True,
    )
    export_data = {
        "transaction_id": transaction_id,
        "timestamp_analyzed": pd.Timestamp.now().isoformat(),
        "transaction_details": transaction_dict,
        "rule_engine": rule_result.to_summary_dict(),
        "llm_analysis": {
            k: v for k, v in llm_output.items() if not k.startswith("_")
        },
    }
    st.download_button(
        label="Download JSON Audit Record",
        data=json.dumps(export_data, indent=2, default=str),
        file_name=(
            f"fraud_audit_{transaction_id}_"
            f"{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
        ),
        mime="application/json",
    )


# ---------------------------------------------------------------------------
# Page: Dataset Overview
# ---------------------------------------------------------------------------


def _page_dataset_overview(df: pd.DataFrame | None) -> None:
    """Render the Dataset Overview page."""
    if df is None:
        st.info(
            "No CSV loaded. Select a data source from the sidebar, "
            "or run: python generate_mock_data.py"
        )
        return

    # Show validation report for uploaded CSVs
    validation = st.session_state.get("upload_validation")
    if validation is not None:
        _render_validation_report(validation)
        if not validation.is_valid:
            return
        st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-label">Dataset Summary</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    _stat_card(c1, str(len(df)), "Total Records")
    if "historical_label" in df.columns:
        _stat_card(
            c2, str((df["historical_label"] == "Legitimate").sum()), "Legitimate"
        )
        _stat_card(
            c3, str((df["historical_label"] == "Suspicious").sum()), "Suspicious"
        )
        _stat_card(
            c4, str((df["historical_label"] == "Likely Fraud").sum()), "Likely Fraud"
        )
    if "amount" in df.columns:
        _stat_card(c5, f"₹{df['amount'].mean():,.0f}", "Avg Amount")

    st.markdown("<br>", unsafe_allow_html=True)

    if "historical_label" in df.columns and "amount" in df.columns:
        colour_map = {
            "Legitimate": COLORS["legit_color"],
            "Suspicious": COLORS["susp_color"],
            "Likely Fraud": COLORS["fraud_color"],
        }
        chart_c1, chart_c2 = st.columns(2)

        with chart_c1:
            label_counts = (
                df["historical_label"]
                .value_counts()
                .reset_index()
                .rename(
                    columns={"historical_label": "Classification", "count": "Count"}
                )
            )
            fig_pie = px.pie(
                label_counts,
                names="Classification",
                values="Count",
                color="Classification",
                color_discrete_map=colour_map,
                title="Label Distribution",
                hole=0.5,
            )
            fig_pie.update_traces(textposition="outside", textinfo="percent+label")
            fig_pie.update_layout(
                showlegend=False,
                margin=dict(t=40, b=10, l=10, r=10),
                height=260,
                title_font_size=13,
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pie, width="stretch")

        with chart_c2:
            fig_box = px.box(
                df,
                x="historical_label",
                y="amount",
                color="historical_label",
                color_discrete_map=colour_map,
                title="Amount by Classification",
                labels={
                    "historical_label": "Classification",
                    "amount": "Amount (INR)",
                },
            )
            fig_box.update_layout(
                showlegend=False,
                margin=dict(t=40, b=10, l=10, r=10),
                height=260,
                title_font_size=13,
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_box, width="stretch")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="section-label">Transaction Records</div>',
        unsafe_allow_html=True,
    )
    display_cols = [c for c in df.columns if c != "ip_address"]
    st.dataframe(df[display_cols], width="stretch", height=320)


# ---------------------------------------------------------------------------
# Page: Transaction Analysis
# ---------------------------------------------------------------------------


def _page_transaction_analysis(
    df: pd.DataFrame | None,
    engine: RuleEngine,
    agent: FraudLLMAgent,
    model_name: str,
) -> None:
    """Render the Transaction Analysis page."""
    if df is None:
        st.info(
            "No CSV loaded. Select a data source from the sidebar, "
            "or switch to Manual Entry to analyse a single transaction directly."
        )
        return

    required_cols = {
        "transaction_id", "amount", "merchant_category",
        "is_foreign_transaction", "rapid_succession",
        "transaction_hour", "new_device", "account_age_days",
        "failed_auth_attempts",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        st.error(
            f"Missing required columns: {', '.join(sorted(missing_cols))}. "
            "Ensure your CSV contains all required transaction fields."
        )
        return

    st.markdown(
        '<div class="section-label">Select Transaction</div>',
        unsafe_allow_html=True,
    )

    sel_col, btn_col = st.columns([4, 1])
    with sel_col:
        selected_id = st.selectbox(
            "Transaction ID",
            options=df["transaction_id"].tolist(),
            label_visibility="collapsed",
        )
    with btn_col:
        run_analysis = st.button(
            "Run Analysis",
            type="primary",
            use_container_width=True,
            key="csv_run_btn",
        )

    selected_row = df[df["transaction_id"] == selected_id].iloc[0]

    st.markdown(
        f'<div style="font-size:0.78rem;color:{COLORS["text_label"]};padding:4px 0;">'
        f'{selected_row.get("account_holder", "N/A")} &nbsp;|&nbsp; '
        f'₹{float(selected_row.get("amount", 0)):,.2f} &nbsp;|&nbsp; '
        f'{selected_row.get("merchant_category", "N/A")} &nbsp;|&nbsp; '
        f'{selected_row.get("country", "N/A")} &nbsp;|&nbsp; '
        f'{selected_row.get("timestamp", "N/A")}'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # Phase 0: button clicked
    if run_analysis:
        st.session_state.rule_done = False
        st.session_state.llm_done = False

        transaction_dict = selected_row.to_dict()

        for bool_field in (
            "is_foreign_transaction", "rapid_succession",
            "new_device", "previous_fraud_flag",
        ):
            raw_val = transaction_dict.get(bool_field)
            if isinstance(raw_val, str):
                transaction_dict[bool_field] = raw_val.strip().lower() == "true"

        for int_field in ("transaction_hour", "account_age_days", "failed_auth_attempts"):
            try:
                transaction_dict[int_field] = int(
                    transaction_dict.get(int_field, 0)
                )
            except (ValueError, TypeError):
                transaction_dict[int_field] = 0

        for float_field in ("amount", "avg_transaction_amount"):
            if float_field in transaction_dict:
                try:
                    transaction_dict[float_field] = float(
                        transaction_dict[float_field]
                    )
                except (ValueError, TypeError):
                    transaction_dict[float_field] = 0.0

        with st.spinner("Running rule engine..."):
            t0 = time.perf_counter()
            rule_result = engine.evaluate(transaction_dict)
            rule_elapsed = time.perf_counter() - t0

        st.session_state.last_transaction_id = selected_id
        st.session_state.last_transaction_dict = transaction_dict
        st.session_state.last_selected_row = selected_row
        st.session_state.last_rule_result = rule_result
        st.session_state.rule_elapsed = rule_elapsed
        st.session_state.rule_done = True
        st.rerun()

    # Phase 1: rule done, LLM pending
    if (
        st.session_state.rule_done
        and not st.session_state.llm_done
        and st.session_state.last_transaction_id == selected_id
    ):
        _render_transaction_detail(st.session_state.last_selected_row)
        st.divider()
        _render_rule_engine_results(st.session_state.last_rule_result)
        st.markdown(
            f'<div class="timing-row">'
            f'Rule engine: {st.session_state.rule_elapsed * 1000:.1f} ms'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        with st.spinner(
            f"Querying LLM ({model_name}) — response time varies by hardware..."
        ):
            t1 = time.perf_counter()
            llm_output = agent.analyze(
                st.session_state.last_transaction_dict,
                st.session_state.last_rule_result,
            )
            llm_elapsed = time.perf_counter() - t1

        st.session_state.last_llm_output = llm_output
        st.session_state.llm_elapsed = llm_elapsed
        st.session_state.llm_done = True
        st.rerun()

    # Phase 2: complete
    elif (
        st.session_state.rule_done
        and st.session_state.llm_done
        and st.session_state.last_transaction_id == selected_id
    ):
        _render_transaction_detail(st.session_state.last_selected_row)
        st.divider()
        _render_rule_engine_results(st.session_state.last_rule_result)
        st.markdown(
            f'<div class="timing-row">'
            f'Rule engine: {st.session_state.rule_elapsed * 1000:.1f} ms'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        _render_llm_results(
            st.session_state.last_llm_output,
            st.session_state.last_rule_result,
        )
        _render_timing(
            st.session_state.rule_elapsed,
            st.session_state.llm_elapsed,
        )
        _render_audit_export(
            st.session_state.last_transaction_id,
            st.session_state.last_transaction_dict,
            st.session_state.last_rule_result,
            st.session_state.last_llm_output,
        )

    elif (
        st.session_state.last_rule_result is not None
        and st.session_state.last_transaction_id != selected_id
    ):
        st.markdown(
            f'<div style="text-align:center;padding:32px 0;'
            f'color:{COLORS["text_muted"]};font-size:0.9rem;">'
            "Transaction selection changed. "
            "Click Run Analysis to analyse the selected transaction."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="text-align:center;padding:48px 0;'
            f'color:{COLORS["text_muted"]};font-size:0.9rem;">'
            "Select a transaction and click Run Analysis to begin."
            "</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page: Manual Entry
# ---------------------------------------------------------------------------


def _render_manual_entry_form() -> dict | None:
    """Render the manual transaction entry form.

    Returns:
        Dict of transaction fields if Analyse is clicked, else None.
    """
    st.markdown(
        '<div class="section-label">Enter Transaction Details</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Fill in the known details of the transaction. "
        "All fields have sensible defaults — only update what you know."
    )

    # ---- Financial Details -----------------------------------------------
    st.markdown(
        '<div class="form-section">'
        '<div class="form-section-title">Financial Details</div>',
        unsafe_allow_html=True,
    )
    fin_c1, fin_c2, fin_c3, fin_c4 = st.columns(4)

    with fin_c1:
        amount = st.number_input(
            "Transaction Amount (₹ INR)",
            min_value=0.0, max_value=10_000_000.0,
            value=10_000.0, step=500.0, format="%.2f",
        )

    with fin_c2:
        avg_transaction_amount = st.number_input(
            "Account Avg Transaction (₹ INR)",
            min_value=0.0, max_value=10_000_000.0,
            value=8_000.0, step=500.0, format="%.2f",
            help=(
                "The account holder's typical average transaction amount. "
                "If this transaction is more than 3x this value, RULE_010 triggers."
            ),
        )
        # Live RULE_010 indicator — computed here, not pre-stored
        exceeds_3x = amount > (3 * avg_transaction_amount) if avg_transaction_amount > 0 else False
        if exceeds_3x:
            st.markdown(
                f'<div class="inline-indicator" '
                f'style="background:{COLORS["susp_bg"]};color:{COLORS["susp_color"]};'
                f'border:1px solid {COLORS["susp_border"]};">'
                f'₹{amount:,.0f} &gt; 3 &times; ₹{avg_transaction_amount:,.0f} — RULE_010 triggers'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="inline-indicator" '
                f'style="background:{COLORS["legit_bg"]};color:{COLORS["legit_color"]};'
                f'border:1px solid {COLORS["legit_border"]};">'
                f'Within 3× average'
                f'</div>',
                unsafe_allow_html=True,
            )

    with fin_c3:
        transaction_type = st.selectbox(
            "Transaction Type", options=KNOWN_TRANSACTION_TYPES, index=0
        )

    with fin_c4:
        bank = st.selectbox("Bank", options=KNOWN_BANKS, index=0)

    st.markdown("</div>", unsafe_allow_html=True)

    # ---- Transaction Context ---------------------------------------------
    st.markdown(
        '<div class="form-section">'
        '<div class="form-section-title">Transaction Context</div>',
        unsafe_allow_html=True,
    )
    ctx_c1, ctx_c2, ctx_c3 = st.columns(3)

    with ctx_c1:
        merchant_category = st.selectbox(
            "Merchant Category", options=KNOWN_MERCHANT_CATEGORIES, index=0
        )
        account_holder = st.text_input(
            "Account Holder Name", value="Unknown",
            help="Optional — used for display and audit record only.",
        )

    with ctx_c2:
        country = st.selectbox(
            "Transaction Country",
            options=KNOWN_COUNTRIES,
            index=0,
            help="Any country other than India automatically flags cross-border.",
        )
        is_foreign = country != "India"
        if is_foreign:
            st.markdown(
                f'<div class="inline-indicator" '
                f'style="background:{COLORS["fraud_bg"]};color:{COLORS["fraud_color"]};'
                f'border:1px solid {COLORS["fraud_border"]};">'
                'Cross-border — RULE_002 will trigger'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="inline-indicator" '
                f'style="background:{COLORS["legit_bg"]};color:{COLORS["legit_color"]};'
                f'border:1px solid {COLORS["legit_border"]};">'
                'Domestic transaction'
                '</div>',
                unsafe_allow_html=True,
            )
        account_age_days = st.number_input(
            "Account Age (days)",
            min_value=0, max_value=10000, value=365, step=30,
            help="Accounts younger than 30 days trigger RULE_007.",
        )

    with ctx_c3:
        st.markdown(
            '<div class="time-label">Time of Transaction</div>',
            unsafe_allow_html=True,
        )
        hour_options = [f"{h:02d}" for h in range(24)]
        minute_options = [f"{m:02d}" for m in range(60)]
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            selected_hour_str = st.selectbox(
                "Hour", options=hour_options, index=14, key="txn_hour"
            )
        with t_col2:
            selected_minute_str = st.selectbox(
                "Minute", options=minute_options, index=0, key="txn_minute"
            )
        transaction_hour = int(selected_hour_str)
        if transaction_hour <= 5:
            st.markdown(
                f'<div class="inline-indicator" '
                f'style="background:{COLORS["susp_bg"]};color:{COLORS["susp_color"]};'
                f'border:1px solid {COLORS["susp_border"]};">'
                f'{selected_hour_str}:{selected_minute_str} — RULE_005 will trigger'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="inline-indicator" '
                f'style="background:{COLORS["legit_bg"]};color:{COLORS["legit_color"]};'
                f'border:1px solid {COLORS["legit_border"]};">'
                f'{selected_hour_str}:{selected_minute_str} — Normal hours'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("</div>", unsafe_allow_html=True)

    # ---- Risk Signals ----------------------------------------------------
    st.markdown(
        '<div class="form-section">'
        '<div class="form-section-title">Risk Signals</div>',
        unsafe_allow_html=True,
    )
    rs_c1, rs_c2, rs_c3, rs_c4, rs_c5 = st.columns(5)

    with rs_c1:
        rapid_succession = st.checkbox(
            "Rapid Succession",
            value=False,
            help="Multiple transactions within a 5-minute window on this account.",
        )
    with rs_c2:
        new_device = st.checkbox(
            "New / Unrecognised Device",
            value=False,
            help="Transaction from a device not previously associated with this account.",
        )
    with rs_c3:
        previous_fraud_flag = st.checkbox(
            "Previously Flagged for Fraud",
            value=False,
            help="Check if this account has been previously confirmed or flagged for fraud.",
        )
    with rs_c4:
        failed_auth_attempts = st.number_input(
            "Failed Auth Attempts",
            min_value=0, max_value=10, value=0, step=1,
            help="Any value above 0 triggers RULE_008.",
        )
    with rs_c5:
        if previous_fraud_flag:
            st.markdown(
                f'<div class="inline-indicator" '
                f'style="background:{COLORS["fraud_bg"]};color:{COLORS["fraud_color"]};'
                f'border:1px solid {COLORS["fraud_border"]};margin-top:28px;">'
                'RULE_009 will trigger'
                '</div>',
                unsafe_allow_html=True,
            )

    st.markdown("</div>", unsafe_allow_html=True)

    _, btn_col = st.columns([4, 1])
    with btn_col:
        submit = st.button(
            "Analyse",
            type="primary",
            use_container_width=True,
            key="me_analyse_btn",
        )

    if submit:
        return {
            "transaction_id": f"MANUAL-{pd.Timestamp.now().strftime('%H%M%S')}",
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "account_holder": account_holder.strip() or "Unknown",
            "bank": bank,
            "transaction_type": transaction_type,
            "amount": float(amount),
            "currency": "INR",
            "avg_transaction_amount": float(avg_transaction_amount),
            "merchant_name": "Manually Entered",
            "merchant_category": merchant_category,
            "country": country,
            "is_foreign_transaction": is_foreign,
            "rapid_succession": rapid_succession,
            "transaction_hour": transaction_hour,
            "new_device": new_device,
            "account_age_days": int(account_age_days),
            "failed_auth_attempts": int(failed_auth_attempts),
            "previous_fraud_flag": previous_fraud_flag,
            "ip_address": "N/A",
            "historical_label": "N/A",
        }
    return None


def _page_manual_entry(
    engine: RuleEngine,
    agent: FraudLLMAgent,
    model_name: str,
) -> None:
    """Render the Manual Entry page with full two-phase analysis pipeline."""
    submitted_dict = _render_manual_entry_form()
    st.divider()

    if submitted_dict is not None:
        st.session_state.me_rule_done = False
        st.session_state.me_llm_done = False
        with st.spinner("Running rule engine..."):
            t0 = time.perf_counter()
            rule_result = engine.evaluate(submitted_dict)
            rule_elapsed = time.perf_counter() - t0
        st.session_state.me_transaction_dict = submitted_dict
        st.session_state.me_rule_result = rule_result
        st.session_state.me_rule_elapsed = rule_elapsed
        st.session_state.me_rule_done = True
        st.rerun()

    if st.session_state.me_rule_done and not st.session_state.me_llm_done:
        _render_rule_engine_results(st.session_state.me_rule_result)
        st.markdown(
            f'<div class="timing-row">'
            f'Rule engine: {st.session_state.me_rule_elapsed * 1000:.1f} ms'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        with st.spinner(
            f"Querying LLM ({model_name}) — response time varies by hardware..."
        ):
            t1 = time.perf_counter()
            llm_output = agent.analyze(
                st.session_state.me_transaction_dict,
                st.session_state.me_rule_result,
            )
            llm_elapsed = time.perf_counter() - t1
        st.session_state.me_llm_output = llm_output
        st.session_state.me_llm_elapsed = llm_elapsed
        st.session_state.me_llm_done = True
        _append_to_history(
            st.session_state.me_transaction_dict,
            st.session_state.me_rule_result,
            st.session_state.me_llm_output,
        )
        st.rerun()

    elif st.session_state.me_rule_done and st.session_state.me_llm_done:
        _render_rule_engine_results(st.session_state.me_rule_result)
        st.markdown(
            f'<div class="timing-row">'
            f'Rule engine: {st.session_state.me_rule_elapsed * 1000:.1f} ms'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        _render_llm_results(
            st.session_state.me_llm_output,
            st.session_state.me_rule_result,
        )
        _render_timing(
            st.session_state.me_rule_elapsed,
            st.session_state.me_llm_elapsed,
        )
        _render_audit_export(
            st.session_state.me_transaction_dict["transaction_id"],
            st.session_state.me_transaction_dict,
            st.session_state.me_rule_result,
            st.session_state.me_llm_output,
        )
    else:
        st.markdown(
            f'<div style="text-align:center;padding:48px 0;'
            f'color:{COLORS["text_muted"]};font-size:0.9rem;">'
            "Fill in the transaction details above and click Analyse to begin."
            "</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point — orchestrates layout, analysis pipeline, and rendering."""
    engine = load_rule_engine()
    agent = load_llm_agent(engine)
    _init_session_state()
    _render_header()

    active_page = _render_navbar()

    if active_page == "Manual Entry":
        model_name = _render_sidebar_manual(agent, engine)
        df = load_default_csv()
    else:
        df, model_name = _render_sidebar_csv(agent, engine)

    if active_page == "Dataset Overview":
        _page_dataset_overview(df)
    elif active_page == "Transaction Analysis":
        _page_transaction_analysis(df, engine, agent, model_name)
    elif active_page == "Manual Entry":
        _page_manual_entry(engine, agent, model_name)


if __name__ == "__main__":
    main()
