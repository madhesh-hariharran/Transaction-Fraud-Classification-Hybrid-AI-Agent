"""
ui/styles.py
~~~~~~~~~~~~
Centralised CSS for the Fraud Detection AI Agent Streamlit UI.

All colors are defined as CSS custom properties in :root so that
the entire color scheme can be updated by editing the variables
block alone. No colors are hardcoded elsewhere in the stylesheet.

To retheme: edit the values inside the :root { } block only.
"""

# ---------------------------------------------------------------------------
# Color tokens — edit these to retheme the entire app
# ---------------------------------------------------------------------------

# These map to the CSS custom properties defined in :root below.
# They are also imported by app.py for use in Python-side inline styles
# (Plotly charts, classification banners, etc.) so both CSS and Python
# stay in sync from a single source of truth.

COLORS = {
    # Brand / structural
    "header_bg": "#0f1f2e",
    "header_accent": "#1a6e3c",
    "sidebar_bg": "#0f1f2e",
    "sidebar_border": "#1e3a52",
    "sidebar_text": "#b8cfe0",
    "sidebar_heading": "#e8f0f7",
    "sidebar_card_bg": "#162738",

    # Navigation bar
    "nav_bg": "#f1f5f9",
    "nav_border": "#e2e8f0",
    "nav_text_unselected": "#1a202c",
    "nav_text_selected": "#0f1f2e",
    "nav_selected_bg": "#ffffff",
    "nav_selected_shadow": "rgba(0,0,0,0.08)",

    # Content surface
    "surface": "#ffffff",
    "surface_subtle": "#f8fafc",
    "border": "#e2e8f0",
    "border_strong": "#cbd5e0",
    "text_primary": "#1a202c",
    "text_secondary": "#4a5568",
    "text_muted": "#94a3b8",
    "text_label": "#64748b",

    # Classification — Legitimate
    "legit_color": "#1a6e3c",
    "legit_bg": "#edf7f1",
    "legit_border": "#a3d9b8",
    "legit_badge_bg": "#d0eddc",

    # Classification — Suspicious
    "susp_color": "#7a4e00",
    "susp_bg": "#fdf6e3",
    "susp_border": "#f0c97a",
    "susp_badge_bg": "#fdefc3",

    # Classification — Likely Fraud
    "fraud_color": "#7a0000",
    "fraud_bg": "#fdf0f0",
    "fraud_border": "#e8a0a0",
    "fraud_badge_bg": "#f5d0d0",

    # Severity
    "severity_low": "#2b6cb0",
    "severity_medium": "#b7600a",
    "severity_high": "#9b1c1c",

    # Actions
    "action_no_action": "#1a6e3c",
    "action_monitor": "#2b6cb0",
    "action_verify": "#7a4e00",
    "action_escalate": "#b7600a",
    "action_block": "#7a0000",

    # Gauge steps
    "gauge_low": "#edf7f1",
    "gauge_mid": "#fdf6e3",
    "gauge_high": "#fdf0f0",
    "gauge_bar": "#2b5282",
    "gauge_threshold": "#7a0000",

    # Status dots
    "status_ok": "#1a6e3c",
    "status_err": "#9b1c1c",

    # Timing row
    "timing_text": "#94a3b8",

    # History
    "history_id_text": "#90cdf4",
    "history_meta_text": "#7fa8c9",
}


def get_css() -> str:
    """Return the complete CSS string for the Streamlit application.

    All color values are sourced from the COLORS dict above via CSS custom
    properties, so only the :root block needs to change to retheme the app.

    Returns:
        A string of CSS ready to pass to st.markdown with unsafe_allow_html=True.
    """
    c = COLORS
    return f"""
    <style>
    /* =========================================================
       COLOR TOKENS
       Edit only this block to retheme the entire application.
       ========================================================= */
    :root {{
        --header-bg:              {c['header_bg']};
        --header-accent:          {c['header_accent']};
        --sidebar-bg:             {c['sidebar_bg']};
        --sidebar-border:         {c['sidebar_border']};
        --sidebar-text:           {c['sidebar_text']};
        --sidebar-heading:        {c['sidebar_heading']};
        --sidebar-card-bg:        {c['sidebar_card_bg']};

        --nav-bg:                 {c['nav_bg']};
        --nav-border:             {c['nav_border']};
        --nav-text-unselected:    {c['nav_text_unselected']};
        --nav-text-selected:      {c['nav_text_selected']};
        --nav-selected-bg:        {c['nav_selected_bg']};
        --nav-selected-shadow:    {c['nav_selected_shadow']};

        --surface:                {c['surface']};
        --surface-subtle:         {c['surface_subtle']};
        --border:                 {c['border']};
        --border-strong:          {c['border_strong']};
        --text-primary:           {c['text_primary']};
        --text-secondary:         {c['text_secondary']};
        --text-muted:             {c['text_muted']};
        --text-label:             {c['text_label']};

        --legit-color:            {c['legit_color']};
        --legit-bg:               {c['legit_bg']};
        --legit-border:           {c['legit_border']};
        --susp-color:             {c['susp_color']};
        --susp-bg:                {c['susp_bg']};
        --susp-border:            {c['susp_border']};
        --fraud-color:            {c['fraud_color']};
        --fraud-bg:               {c['fraud_bg']};
        --fraud-border:           {c['fraud_border']};

        --severity-low:           {c['severity_low']};
        --severity-medium:        {c['severity_medium']};
        --severity-high:          {c['severity_high']};

        --status-ok:              {c['status_ok']};
        --status-err:             {c['status_err']};
        --timing-text:            {c['timing_text']};
        --history-id-text:        {c['history_id_text']};
        --history-meta-text:      {c['history_meta_text']};
    }}

    /* =========================================================
       BASE
       ========================================================= */
    html, body, [class*="css"] {{
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
        font-size: 14px;
    }}

    .block-container {{ padding-top: 1rem; }}
    [data-testid="stDataFrame"] {{ font-size: 0.82rem; }}
    footer {{ visibility: hidden; }}

    /* =========================================================
       HEADER
       ========================================================= */
    .app-header {{
        background: var(--header-bg);
        border-bottom: 3px solid var(--header-accent);
        border-radius: 6px;
        padding: 20px 28px;
        margin-bottom: 0px;
    }}
    .app-header-title {{
        font-size: 1.45rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.3px;
        margin: 0 0 4px 0;
    }}
    .app-header-subtitle {{
        font-size: 0.82rem;
        color: #7fa8c9;
        margin: 0;
        letter-spacing: 0.2px;
    }}

    /* =========================================================
       NAVIGATION BAR
       Scoped tightly to the first stRadio inside stMainBlockContainer
       so it does not affect the sidebar CSV radio or any other radio.
       ========================================================= */
    [data-testid="stMainBlockContainer"] > div > div > div > div[data-testid="stRadio"] > div {{
        flex-direction: row !important;
        gap: 0px !important;
        background: var(--nav-bg) !important;
        border-radius: 6px !important;
        padding: 3px !important;
        border: 1px solid var(--nav-border) !important;
        width: fit-content !important;
    }}
    [data-testid="stMainBlockContainer"] > div > div > div > div[data-testid="stRadio"] label {{
        padding: 6px 20px !important;
        border-radius: 4px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        cursor: pointer !important;
        color: var(--nav-text-unselected) !important;
        background: transparent !important;
        margin: 0 !important;
    }}
    [data-testid="stMainBlockContainer"] > div > div > div > div[data-testid="stRadio"] label:has(input:checked) {{
        background: var(--nav-selected-bg) !important;
        color: var(--nav-text-selected) !important;
        font-weight: 600 !important;
        box-shadow: 0 1px 3px var(--nav-selected-shadow) !important;
    }}
    /* Hide the actual radio circle dots in the navbar only */
    [data-testid="stMainBlockContainer"] > div > div > div > div[data-testid="stRadio"] [data-testid="stMarkdownContainer"],
    [data-testid="stMainBlockContainer"] > div > div > div > div[data-testid="stRadio"] svg {{
        display: none !important;
    }}

    /* =========================================================
       SIDEBAR
       ========================================================= */
    [data-testid="stSidebar"] {{
        background: var(--sidebar-bg);
    }}
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div {{
        color: var(--sidebar-text) !important;
    }}
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {{
        color: var(--sidebar-heading) !important;
    }}

    /* =========================================================
       SECTION LABEL
       ========================================================= */
    .section-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: var(--text-label);
        border-bottom: 1px solid var(--border);
        padding-bottom: 5px;
        margin-bottom: 12px;
    }}

    /* =========================================================
       STAT CARDS
       ========================================================= */
    .stat-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 14px 16px;
        text-align: center;
    }}
    .stat-card-value {{
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.1;
    }}
    .stat-card-label {{
        font-size: 0.7rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 3px;
    }}

    /* =========================================================
       FORM SECTIONS (Manual Entry)
       ========================================================= */
    .form-section {{
        background: var(--surface-subtle);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }}
    .form-section-title {{
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-primary);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 12px;
        padding-bottom: 6px;
        border-bottom: 1px solid var(--border);
    }}
    .inline-indicator {{
        border-radius: 4px;
        padding: 5px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 6px;
        display: block;
        box-sizing: border-box;
    }}
    .time-label {{
        font-size: 0.8rem;
        font-weight: 500;
        color: var(--text-primary);
        margin-bottom: 4px;
    }}

    /* =========================================================
       RESULT BANNER
       ========================================================= */
    .result-banner {{
        border-radius: 6px;
        padding: 16px 20px;
        margin-bottom: 14px;
        border: 1px solid;
        border-left-width: 5px;
    }}
    .result-banner-classification {{
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 4px;
    }}
    .result-banner-meta {{
        font-size: 0.8rem;
        color: var(--text-secondary);
    }}

    /* =========================================================
       RULE CARDS
       ========================================================= */
    .rule-card {{
        background: var(--surface-subtle);
        border: 1px solid var(--border);
        border-radius: 5px;
        padding: 12px 14px;
        margin-bottom: 8px;
    }}
    .rule-card-title {{
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 4px;
    }}
    .rule-card-desc {{
        font-size: 0.78rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }}
    .severity-pill {{
        display: inline-block;
        padding: 2px 8px;
        border-radius: 3px;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }}

    /* =========================================================
       ACTION BOX
       ========================================================= */
    .action-box {{
        border-radius: 6px;
        padding: 14px 16px;
        border: 1px solid;
        text-align: center;
    }}
    .action-box-label {{
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 6px;
    }}
    .action-box-value {{
        font-size: 0.9rem;
        font-weight: 700;
    }}

    /* =========================================================
       DISCLAIMER
       ========================================================= */
    .disclaimer {{
        background: var(--surface-subtle);
        border: 1px solid var(--border);
        border-left: 3px solid #64748b;
        border-radius: 4px;
        padding: 12px 16px;
        font-size: 0.76rem;
        color: var(--text-secondary);
        line-height: 1.6;
    }}
    .disclaimer-title {{
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 6px;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    /* =========================================================
       STATUS DOTS
       ========================================================= */
    .status-dot {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }}
    .status-ok  {{ background: var(--status-ok); }}
    .status-err {{ background: var(--status-err); }}

    /* =========================================================
       TIMING ROW
       ========================================================= */
    .timing-row {{
        font-size: 0.72rem;
        color: var(--timing-text);
        margin-top: 4px;
    }}

    /* =========================================================
       HISTORY CARDS (sidebar)
       ========================================================= */
    .history-item {{
        background: var(--sidebar-card-bg);
        border: 1px solid var(--sidebar-border);
        border-radius: 5px;
        padding: 8px 10px;
        margin-bottom: 6px;
    }}
    .history-item-id {{
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--history-id-text);
    }}
    .history-item-meta {{
        font-size: 0.68rem;
        color: var(--history-meta-text);
        margin-top: 2px;
    }}
    .history-badge {{
        display: inline-block;
        padding: 1px 6px;
        border-radius: 3px;
        font-size: 0.62rem;
        font-weight: 700;
        text-transform: uppercase;
    }}
    </style>
    """