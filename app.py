"""
app.py
-------
CorrelateX Streamlit dashboard. Ties together data_generator.py,
feature_engineering.py, and risk_engine.py into one interactive UI:

  1. RISK LEADERBOARD  - every user ranked by fused_risk_score
  2. ALERT DETAIL PANEL - why the selected user was flagged
  3. TIMELINE DRILLDOWN - that user's actual auth + transaction events,
     with the anomalous ones visually called out

Run with:  streamlit run app.py
(data_generator.py must have been run at least once already, so that
data/auth_logs.csv and data/transactions.csv exist.)

DESIGN NOTE
------------
This is deliberately built as a SOC (security operations center) style
tool, not a generic admin dashboard: dark background, monospace for
IDs/timestamps/technical values, a restrained amber-to-red risk scale
(the one visual metaphor the whole app is organized around) instead of
a rainbow of chart colors. Everything else stays quiet so the risk
scale is the thing your eye is drawn to.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

import feature_engineering as fe
import risk_engine as re_engine

# narrative.py is optional -- the whole app must work even if this
# import fails (e.g. no `anthropic` package installed, no API key set).
try:
    from narrative import generate_narrative, NARRATIVE_AVAILABLE
except Exception:
    NARRATIVE_AVAILABLE = False
    def generate_narrative(*args, **kwargs):
        return None


# ----------------------------------------------------------------------------
# PAGE CONFIG + THEME
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="CorrelateX — Insider Risk Engine",
    page_icon="\u25C9",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Risk color scale used EVERYWHERE (leaderboard badges, gauges, timeline
# markers) so risk level reads instantly no matter where you look on
# the page. Deliberately just 4 stops, not a continuous rainbow.
RISK_COLORS = {
    "critical": "#E85C4A",   # flagged, act now
    "high":     "#E8A23C",   # amber, investigate
    "medium":   "#D9C46B",   # muted yellow, keep an eye on
    "low":      "#4A7A6B",   # muted teal-green, normal
}

def risk_tier(score: float) -> str:
    if score >= 75:
        return "critical"
    elif score >= 50:
        return "high"
    elif score >= 25:
        return "medium"
    return "low"


CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: #12151A;
        color: #E4E4E0;
    }}
    section[data-testid="stSidebar"] {{
        background-color: #181B21;
        border-right: 1px solid #262A32;
    }}
    h1, h2, h3 {{
        font-family: 'IBM Plex Sans', 'Helvetica Neue', sans-serif;
        letter-spacing: -0.01em;
        color: #F2F1ED;
    }}
    .mono {{
        font-family: 'IBM Plex Mono', 'SFMono-Regular', monospace;
    }}
    div[data-testid="stMetricValue"] {{
        font-family: 'IBM Plex Mono', monospace;
    }}
    .risk-badge {{
        display: inline-block;
        padding: 2px 10px;
        border-radius: 3px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }}
    .reason-card {{
        background-color: #181B21;
        border: 1px solid #262A32;
        border-left: 3px solid {RISK_COLORS['high']};
        border-radius: 4px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }}
    .fusion-line {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.85rem;
        color: #9A9A94;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# DATA LOADING (cached so the dashboard doesn't re-run IsolationForest
# on every single click/interaction -- only when the underlying CSVs
# change, thanks to Streamlit's file-hash-based caching)
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    auth_df = pd.read_csv("data/auth_logs.csv", parse_dates=["timestamp"])
    txn_df = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    return auth_df, txn_df


@st.cache_data
def load_risk_scores(auth_df: pd.DataFrame, txn_df: pd.DataFrame) -> pd.DataFrame:
    return re_engine.compute_risk_scores(auth_df, txn_df)


try:
    auth_df, txn_df = load_data()
except FileNotFoundError:
    st.error(
        "No data found. Run `python3 data_generator.py` once first to create "
        "`data/auth_logs.csv` and `data/transactions.csv`, then reload this page."
    )
    st.stop()

risk_df = load_risk_scores(auth_df, txn_df)


# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### CorrelateX")
    st.caption("Fused insider & transaction risk engine")

    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown(
        f"<span class='mono'>{auth_df['user_id'].nunique()} users &middot; "
        f"{len(auth_df):,} auth events &middot; {len(txn_df):,} transactions &middot; "
        f"{(auth_df['timestamp'].max() - auth_df['timestamp'].min()).days}-day window</span>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    show_validation = st.toggle(
        "Show detection validation",
        value=True,
        help="Uses the ground-truth labels planted by data_generator.py to score "
             "how well the engine performed. This label would NOT exist in a real "
             "deployment -- it's a dev/demo-only feature.",
    )

    enable_narrative = st.toggle(
        "Enable AI narrative summaries",
        value=False,
        help="Calls the Anthropic API to generate a one-sentence plain-English "
             "summary for the selected alert. Optional -- everything else works "
             "without it.",
    )
    if enable_narrative and not NARRATIVE_AVAILABLE:
        st.caption("⚠️ narrative.py could not reach the API (missing key or package). "
                   "The rest of the dashboard is unaffected.")

    st.markdown("---")
    st.caption(
        "Weights: 40% auth anomaly + 40% transaction anomaly + 20% time-proximity "
        "bonus. See risk_engine.py for the full formula."
    )


# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
st.markdown("## CorrelateX")
st.markdown(
    "<span style='color:#9A9A94'>Correlating authentication telemetry with "
    "transactional behavior to surface insider threats neither stream reveals alone.</span>",
    unsafe_allow_html=True,
)

if show_validation:
    n_known = int(risk_df["is_true_positive_case"].sum())
    top_n = max(n_known, 5)
    hits_in_top_n = int(risk_df.head(top_n)["is_true_positive_case"].sum())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Users monitored", f"{len(risk_df)}")
    col2.metric("Known planted scenarios", f"{n_known}")
    col3.metric(f"Caught in Top {top_n} by fused score", f"{hits_in_top_n}/{n_known}")
    col4.metric("Detection rate", f"{hits_in_top_n/max(n_known,1)*100:.0f}%")
    st.caption(
        "'Known planted scenarios' are the synthetic insider cases seeded by "
        "data_generator.py so we can measure our own recall. A real deployment "
        "would not have this ground truth up front."
    )

st.markdown("---")


# ----------------------------------------------------------------------------
# SECTION 1 — RISK LEADERBOARD
# ----------------------------------------------------------------------------
st.markdown("### Risk Leaderboard")

leaderboard = risk_df.reset_index().rename(columns={"index": "user_id"})
leaderboard["rank"] = np.arange(1, len(leaderboard) + 1)
leaderboard["tier"] = leaderboard["fused_risk_score"].apply(risk_tier)

n_show = st.slider("Show top N users", min_value=5, max_value=50, value=15, step=5)
display_cols = ["rank", "user_id", "role", "is_privileged",
                "auth_risk_score", "txn_risk_score", "time_proximity_bonus", "fused_risk_score"]

table_df = leaderboard.head(n_show)[display_cols + ["tier"]].copy()


def style_tier(val):
    color = RISK_COLORS.get(val, "#9A9A94")
    return f"background-color: {color}22; color: {color}; font-weight: 600;"


def _fused_score_color(val: float) -> str:
    """
    Manual red-intensity gradient for the fused_risk_score column,
    written by hand instead of using pandas Styler.background_gradient
    -- that method silently requires matplotlib as an extra dependency,
    which we'd rather not add just to color one column.
    """
    intensity = max(0.0, min(1.0, val / 100.0))
    # Blend from a dark neutral background toward the "critical" red as
    # intensity increases -- same red used in RISK_COLORS for consistency.
    r = int(30 + intensity * (0xE8 - 30))
    g = int(33 + intensity * (0x5C - 33))
    b = int(40 + intensity * (0x4A - 40))
    text_color = "#F2F1ED" if intensity > 0.4 else "#E4E4E0"
    return f"background-color: rgb({r},{g},{b}); color: {text_color};"


styled = (
    table_df.drop(columns=["tier"])
    .style
    .map(_fused_score_color, subset=["fused_risk_score"])
    .format({
        "auth_risk_score": "{:.1f}",
        "txn_risk_score": "{:.1f}",
        "time_proximity_bonus": "{:.0f}",
        "fused_risk_score": "{:.1f}",
    })
)
st.dataframe(styled, width='stretch', hide_index=True, height=min(35 * (n_show + 1), 560))

st.markdown("---")


# ----------------------------------------------------------------------------
# SECTION 2 — ALERT DETAIL + TIMELINE DRILLDOWN
# ----------------------------------------------------------------------------
st.markdown("### Alert Detail & Timeline Drilldown")

user_options = leaderboard["user_id"].tolist()
default_idx = 0  # highest-ranked user by default
selected_user = st.selectbox(
    "Select a user to investigate",
    options=user_options,
    index=default_idx,
    format_func=lambda uid: f"{uid}  —  rank #{leaderboard.loc[leaderboard.user_id==uid,'rank'].values[0]}  "
                            f"(fused risk {leaderboard.loc[leaderboard.user_id==uid,'fused_risk_score'].values[0]:.1f})",
)

row = risk_df.loc[selected_user]
tier = risk_tier(row["fused_risk_score"])

left, right = st.columns([1, 2])

with left:
    st.markdown(
        f"<span class='risk-badge' style='background-color:{RISK_COLORS[tier]}22; "
        f"color:{RISK_COLORS[tier]}'>{tier}</span>",
        unsafe_allow_html=True,
    )
    st.markdown(f"#### {selected_user}")
    st.caption(f"{row['role']}  ·  {'privileged' if row['is_privileged'] else 'standard access'}  ·  "
               f"home country: {row['home_country']}")

    st.metric("Fused risk score", f"{row['fused_risk_score']:.1f} / 100")

    # Fusion breakdown — show the math, don't hide it
    st.markdown(
        f"<div class='fusion-line'>"
        f"0.4 × {row['auth_risk_score']:.1f} (auth) "
        f"+ 0.4 × {row['txn_risk_score']:.1f} (txn) "
        f"+ 0.2 × {row['time_proximity_bonus']:.0f} (time proximity) "
        f"= {row['fused_risk_score']:.1f}</div>",
        unsafe_allow_html=True,
    )

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=row["fused_risk_score"],
        number={"suffix": " /100", "font": {"size": 28, "family": "IBM Plex Mono"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#9A9A94"},
            "bar": {"color": RISK_COLORS[tier]},
            "bgcolor": "#181B21",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "#1E2128"},
                {"range": [25, 50], "color": "#232620"},
                {"range": [50, 75], "color": "#2A2620"},
                {"range": [75, 100], "color": "#2A2020"},
            ],
        },
    ))
    gauge.update_layout(
        height=200, margin=dict(l=20, r=20, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E4E4E0"},
    )
    st.plotly_chart(gauge, width='stretch')

    if row["is_true_positive_case"] and show_validation:
        st.success(f"✓ Ground truth: this user matches planted scenario `{row['true_scenario_id']}`")

with right:
    st.markdown("**Why this user was flagged**")
    st.markdown(
        f"<div class='reason-card'><b>Auth signal</b><br>{row['top_auth_reason']}<br>"
        f"<span style='color:#9A9A94;font-size:0.85rem'>Top contributing features: {row['auth_top_features']}</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='reason-card'><b>Transaction signal</b><br>{row['top_txn_reason']}<br>"
        f"<span style='color:#9A9A94;font-size:0.85rem'>Top contributing features: {row['txn_top_features']}</span></div>",
        unsafe_allow_html=True,
    )

    if row["time_proximity_bonus"] > 0 and pd.notna(row["top_auth_event_time"]) and pd.notna(row["top_txn_event_time"]):
        gap = abs((row["top_auth_event_time"] - row["top_txn_event_time"]).total_seconds()) / 60
        st.markdown(
            f"<div class='reason-card' style='border-left-color:{RISK_COLORS['critical']}'>"
            f"<b>Time-proximity signal</b><br>The flagged login and the flagged transaction "
            f"occurred only <b>{gap:.0f} minutes apart</b> — strong evidence they're the "
            f"same incident, not two coincidences.</div>",
            unsafe_allow_html=True,
        )

    if enable_narrative:
        with st.spinner("Generating narrative summary..."):
            narrative_text = generate_narrative(
                user_id=selected_user,
                role=row["role"],
                auth_reason=row["top_auth_reason"],
                txn_reason=row["top_txn_reason"],
                fused_score=row["fused_risk_score"],
                time_proximity_bonus=row["time_proximity_bonus"],
            )
        if narrative_text:
            st.info(f"**AI summary:** {narrative_text}")
        else:
            st.caption("Narrative unavailable right now (API call failed or skipped) — "
                       "the reason cards above already explain the alert.")

st.markdown("---")
st.markdown(f"**Timeline for {selected_user}**")

user_auth = auth_df[auth_df["user_id"] == selected_user].sort_values("timestamp")
user_txn = txn_df[txn_df["user_id"] == selected_user].sort_values("timestamp")

fig = go.Figure()

# Auth events on one lane (y=1), transactions on another (y=0), colored
# by whether they're the "top anomalous" event we identified for this
# user, so the eye is drawn straight to the one that matters.
auth_colors = [
    RISK_COLORS["critical"] if ts == row["top_auth_event_time"] else "#4A6A8A"
    for ts in user_auth["timestamp"]
]
txn_colors = [
    RISK_COLORS["critical"] if ts == row["top_txn_event_time"] else "#5A7A5A"
    for ts in user_txn["timestamp"]
]

fig.add_trace(go.Scatter(
    x=user_auth["timestamp"], y=[1] * len(user_auth),
    mode="markers", name="Auth events",
    marker=dict(size=10, color=auth_colors, line=dict(width=0)),
    text=user_auth.apply(lambda r: f"{r['event_type']} · {r['country']} · {r['device_type']}", axis=1),
    hovertemplate="%{text}<br>%{x}<extra></extra>",
))
fig.add_trace(go.Scatter(
    x=user_txn["timestamp"], y=[0] * len(user_txn),
    mode="markers", name="Transactions",
    marker=dict(size=10, color=txn_colors, symbol="diamond", line=dict(width=0)),
    text=user_txn.apply(
        lambda r: f"{r['txn_type']} · "
                  f"{'$'+format(r['amount_usd'],',.0f') if pd.notna(r['amount_usd']) else str(r['data_volume_mb'])+'MB'} "
                  f"· {r['destination']}", axis=1),
    hovertemplate="%{text}<br>%{x}<extra></extra>",
))

fig.update_layout(
    height=260,
    margin=dict(l=10, r=10, t=10, b=10),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font={"color": "#E4E4E0"},
    yaxis=dict(
        tickmode="array", tickvals=[0, 1], ticktext=["Transactions", "Auth events"],
        range=[-0.5, 1.5], showgrid=False, zeroline=False,
    ),
    xaxis=dict(showgrid=True, gridcolor="#262A32"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig, width='stretch')
st.caption(
    "Red markers are the single most anomalous auth/transaction event for this user "
    "(the ones driving auth_risk_score / txn_risk_score and the time-proximity bonus)."
)

with st.expander("Raw events for this user"):
    tab1, tab2 = st.tabs(["Auth log", "Transactions"])
    with tab1:
        st.dataframe(user_auth.drop(columns=["is_injected_anomaly", "scenario_id"], errors="ignore"),
                     width='stretch', hide_index=True)
    with tab2:
        st.dataframe(user_txn.drop(columns=["is_injected_anomaly", "scenario_id"], errors="ignore"),
                     width='stretch', hide_index=True)
