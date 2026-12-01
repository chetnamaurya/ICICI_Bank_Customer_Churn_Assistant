"""
app.py: ICICI Bank Customer Churn Assistant (unofficial demo)
=============================================================
One scrolling page:
    1. Navigation bar + welcome banner + headline KPI cards
    2. "Ask AI": Gemini answers questions by running SQL on the SQLite database (no RAG)
    3. Interactive dashboards (filters -> trends -> who leaves -> why -> complaints -> where -> retention -> at-risk)

Run:   streamlit run app.py
The bank name, colours and disclaimer come from brand.py. All data is SYNTHETIC (see generate_bank_data.py).
"""

# ============================================================
# STEP 0: IMPORTS & PATHS
# ============================================================
import os
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai_assistant import DEFAULT_MODELS, BankAI
from auth_gate import require_login, sign_out
from brand import ACCENT, AI_NAME, APP_NAME, BANK_SHORT, DISCLAIMER, DISCLAIMER_SHORT, PRIMARY, PRIMARY_DARK

HERE = Path(__file__).parent
CLEAN_DB = HERE / "data" / "bank_clean.db"

# ============================================================
# STEP 1: PAGE SETUP, COLOURS, STYLE
# ============================================================
st.set_page_config(page_title=f"{APP_NAME} (demo)", page_icon="🏦", layout="wide",
                   initial_sidebar_state="collapsed")

# Brand chrome (header, borders, buttons) comes from brand.py: navy & brass
WINE, WINE_DARK, GOLD, CREAM = PRIMARY, PRIMARY_DARK, ACCENT, "#FBF7F2"
# Data colours (validated colour-blind-safe palette, same meaning as the notebook)
ACTIVE, CLOSED, NEUTRAL = "#257de0", "#f47230", "#cfc8bf"
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#ece6de", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # categorical slots, fixed order
RISK_COLORS = {"High": "#dc3c3d", "Medium": "#fbb315", "Low": "#0aac23"}       # status colours, always with labels
REASONS = ["Changed job (salary moved)", "Hidden charges", "Moved city", "Poor app experience",
           "Better interest rate elsewhere", "Fraud concern"]
REASON_COLORS = dict(zip(REASONS, SERIES))

st.markdown(f"""
<style>
  .stApp {{ background: {CREAM}; }}
  .block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1380px; }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  #MainMenu, footer {{ visibility: hidden; }}

  /* ---- navigation bar ---- */
  .tb-nav {{ display:flex; align-items:center; justify-content:space-between; gap:16px;
            background: linear-gradient(90deg, {WINE_DARK}, {WINE}); color:#fff; padding: 12px 24px;
            border-radius: 14px; box-shadow: 0 8px 22px rgba(12,36,64,.22); }}
  .tb-logo {{ display:flex; align-items:center; gap:10px; font-weight:800; letter-spacing:.14em; font-size:1.05rem; }}
  .tb-logo b {{ color:{GOLD}; font-weight:800; }}
  .tb-mark {{ width:36px; height:36px; border-radius:10px; background:{GOLD}; color:{WINE_DARK};
             display:inline-flex; align-items:center; justify-content:center; font-size:1.15rem; font-weight:900; }}
  .tb-links a {{ color:#f3e3d3 !important; text-decoration:none !important; margin:0 10px; font-size:.9rem; font-weight:500; }}
  .tb-links a:hover {{ color:{GOLD} !important; }}
  .tb-user {{ font-size:.82rem; color:#f6e9dc; background:rgba(255,255,255,.12); padding:6px 12px; border-radius:999px; white-space:nowrap; }}

  /* ---- welcome banner ---- */
  .tb-hero {{ margin-top:16px; background: linear-gradient(115deg, #ffffff 0%, #ffffff 55%, #f8e7cf 100%);
             border:1px solid {GRID}; border-left:6px solid {GOLD}; border-radius:16px; padding:20px 26px;
             display:flex; justify-content:space-between; align-items:center; gap:20px; }}
  .tb-hello {{ color:{WINE}; font-weight:600; font-size:.95rem; }}
  .tb-title {{ font-size:1.85rem; font-weight:750; color:{INK}; margin:2px 0 4px 0; line-height:1.2; }}
  .tb-text {{ color:{INK_SOFT}; font-size:.95rem; margin:0; }}
  .tb-pills {{ display:flex; flex-direction:column; gap:8px; align-items:flex-end; }}
  .tb-pill {{ font-size:.78rem; padding:5px 12px; border-radius:999px; background:#fff; border:1px solid {GRID}; color:{INK_SOFT}; white-space:nowrap; }}
  .tb-pill.warn {{ background:#fff6e5; border-color:#f3d9a4; color:#7a5300; }}

  /* ---- KPI cards ---- */
  .kpi-grid {{ display:grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap:14px; margin:16px 0 6px 0; }}
  .kpi {{ background:#fff; border:1px solid {GRID}; border-radius:14px; padding:14px 16px 12px 16px;
         box-shadow:0 2px 10px rgba(60,30,10,.04); border-top:4px solid {WINE}; }}
  .kpi.gold {{ border-top-color:{GOLD}; }}
  .kpi .label {{ font-size:.74rem; color:{INK_SOFT}; text-transform:uppercase; letter-spacing:.07em; font-weight:600; }}
  .kpi .value {{ font-size:1.65rem; font-weight:750; color:{INK}; margin-top:4px; line-height:1.15; }}
  .kpi .sub {{ font-size:.78rem; color:{INK_SOFT}; margin-top:3px; }}

  /* ---- section headings and cards ---- */
  .sec {{ margin:30px 0 8px 2px; scroll-margin-top: 20px; }}
  .sec-title {{ font-size:1.3rem; font-weight:750; color:{WINE_DARK}; }}
  .sec-sub {{ font-size:.9rem; color:{INK_SOFT}; }}
  [class*="st-key-card_"] {{ background:#fff; border-radius:14px !important; box-shadow:0 2px 10px rgba(60,30,10,.04); }}
  .card-title {{ font-weight:650; color:{INK}; font-size:1rem; line-height:1.3; }}
  .card-sub {{ color:{INK_SOFT}; font-size:.8rem; margin-bottom:2px; }}
  .risk-card {{ background:#fff; border:1px solid {GRID}; border-radius:14px; padding:14px 16px; }}
  .risk-card .t {{ font-size:.8rem; color:{INK_SOFT}; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }}
  .risk-card .v {{ font-size:1.5rem; font-weight:750; color:{INK}; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:middle; }}

  /* ---- chat ---- */
  .st-key-card_ai {{ border-top:4px solid {GOLD} !important; }}
  .ai-title {{ font-size:1.25rem; font-weight:750; color:{WINE_DARK}; }}
  .ai-badge {{ font-size:.72rem; background:{WINE}; color:#fff; padding:3px 9px; border-radius:999px; margin-left:8px; vertical-align:middle; }}

  .tb-footer {{ margin-top:36px; padding:18px 4px; border-top:1px solid {GRID}; color:{INK_SOFT}; font-size:.82rem; text-align:center; }}
  @media (max-width: 1100px) {{ .kpi-grid {{ grid-template-columns: repeat(3, minmax(0,1fr)); }} .tb-links {{ display:none; }} }}
</style>
""", unsafe_allow_html=True)

# Login first: nothing below (data, AI client, Gemini quota) runs until the visitor signs in
user = require_login()


# ============================================================
# STEP 2: LOAD THE CLEAN DATA (cached: read once, reused on every interaction)
# ============================================================
@st.cache_data
def load_data():
    con = sqlite3.connect(f"file:{CLEAN_DB.as_posix()}?mode=ro", uri=True)    # read-only
    c360 = pd.read_sql("SELECT * FROM customer_360", con)
    complaints = pd.read_sql("SELECT * FROM complaints", con)
    con.close()
    for col in ["open_date", "closure_date", "kyc_due_date", "last_complaint_date"]:
        c360[col] = pd.to_datetime(c360[col])
    complaints["complaint_date"] = pd.to_datetime(complaints["complaint_date"])
    c360["closed"] = (c360["status"] == "Closed").astype(int)
    c360["complaint_experience"] = np.select(
        [c360["escalations_count"] > 0, c360["worst_csat"] <= 40, c360["complaints_count"] > 0],
        ["Escalated", "Unhappy", "Satisfied"], "None")
    return c360, complaints


if not CLEAN_DB.exists():
    st.error("Clean database not found. Run `python generate_bank_data.py` then `python build_clean_db.py`.")
    st.stop()
data, complaints = load_data()


# ============================================================
# STEP 3: SMALL HELPERS (formatting, chart style, rates, survival curve)
# ============================================================
def inr(x: float) -> str:
    """Indian-style rupee formatting: Rs. 1.2 L (lakh) / Rs. 3.45 Cr (crore)."""
    if x >= 1e7:
        return f"₹{x / 1e7:.2f} Cr"
    if x >= 1e5:
        return f"₹{x / 1e5:.1f} L"
    return f"₹{x:,.0f}"


def style(fig, height=320, legend=False):
    """One consistent look for every Plotly chart."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Inter, system-ui, sans-serif", size=12.5, color=INK_SOFT),
        hoverlabel=dict(bgcolor="white", bordercolor="#ddd", font=dict(size=13, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        bargap=0.35)
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="", title=None, automargin=True)   # automargin: room for labels
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, title=None, automargin=True)
    return fig


def show(fig, key):
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


def card(key, title, subtitle=None):
    """White rounded card with a headline-style title."""
    box = st.container(border=True, key=f"card_{key}")
    box.markdown(f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{subtitle}</div>' if subtitle else ""),
                 unsafe_allow_html=True)
    return box


def section(anchor, title, subtitle):
    st.markdown(f'<div class="sec" id="{anchor}"><div class="sec-title">{title}</div>'
                f'<div class="sec-sub">{subtitle}</div></div>', unsafe_allow_html=True)


def rate_by(df, col, order=None):
    t = (df.groupby(col, observed=True)["closed"].agg(customers="size", closed="sum").reset_index())
    t["rate"] = 100 * t["closed"] / t["customers"]
    if order:
        t = t.set_index(col).reindex([o for o in order if o in set(t[col])]).reset_index()
    return t


def rate_bar(df, col, order=None, horizontal=False, height=300, min_n=1):
    """Attrition-rate bars: the riskiest group in orange, the rest grey, overall rate as a reference line."""
    t = rate_by(df, col, order)
    t = t[t["customers"] >= min_n]
    if not order:
        t = t.sort_values("rate", ascending=horizontal)
    colors = [CLOSED if v == t["rate"].max() else NEUTRAL for v in t["rate"]]
    overall = 100 * df["closed"].mean()
    labels = [f"{r:.0f}%" for r in t["rate"]]
    custom = np.stack([t["closed"], t["customers"]], axis=1)
    if horizontal:
        fig = go.Bar(y=t[col].astype(str), x=t["rate"], orientation="h", marker_color=colors, text=labels,
                     textposition="outside", customdata=custom, cliponaxis=False,
                     hovertemplate="<b>%{y}</b><br>Attrition %{x:.1f}%<br>%{customdata[0]} of %{customdata[1]} closed<extra></extra>")
        fig = go.Figure(fig)
        fig.add_vline(x=overall, line_width=1, line_color=INK_SOFT)
        fig.update_xaxes(ticksuffix="%", range=[0, t["rate"].max() * 1.25], showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
    else:
        fig = go.Figure(go.Bar(x=t[col].astype(str), y=t["rate"], marker_color=colors, text=labels,
                               textposition="outside", customdata=custom, cliponaxis=False,
                               hovertemplate="<b>%{x}</b><br>Attrition %{y:.1f}%<br>%{customdata[0]} of %{customdata[1]} closed<extra></extra>"))
        fig.add_hline(y=overall, line_width=1, line_color=INK_SOFT)
        fig.update_yaxes(ticksuffix="%", range=[0, t["rate"].max() * 1.25])
    style(fig, height)
    fig.update_traces(marker_line_color="white", marker_line_width=2, textfont=dict(color=INK, size=12))
    return fig, t


def km_curve(months, closed):
    """Kaplan-Meier survival curve: % of accounts still open after N months (handles accounts still open)."""
    d = pd.DataFrame({"t": months, "e": closed})
    s, pts = 1.0, [(0.0, 100.0)]
    for u in np.sort(d.loc[d["e"] == 1, "t"].unique()):
        at_risk = (d["t"] >= u).sum()
        deaths = ((d["t"] == u) & (d["e"] == 1)).sum()
        s *= 1 - deaths / at_risk
        pts.append((u, 100 * s))
    pts.append((d["t"].max(), 100 * s))
    return pd.DataFrame(pts, columns=["months", "still_open_pct"])


# ============================================================
# STEP 4: NAVIGATION BAR + WELCOME BANNER + KPI CARDS
# ============================================================
st.markdown(f"""
<div class="tb-nav">
  <div class="tb-logo"><span class="tb-mark">₹</span>{BANK_SHORT} <b>BANK</b></div>
  <div class="tb-links">
    <a href="#ask-ai">Ask AI</a><a href="#trends">Trends</a><a href="#who">Who leaves</a>
    <a href="#why">Why</a><a href="#complaints">Complaints</a><a href="#retention">Retention</a><a href="#at-risk">At-risk</a>
  </div>
  <div class="tb-user">👤 {user["display_name"]} · Retention Desk</div>
</div>
<div class="tb-hero">
  <div>
    <div class="tb-hello">Namaste, {user["display_name"]} 🙏</div>
    <div class="tb-title">{APP_NAME}</div>
    <p class="tb-text">See who is closing accounts, why they leave and who to call next, or simply ask {AI_NAME}.</p>
  </div>
  <div class="tb-pills">
    <span class="tb-pill">📅 Data as of 31 Dec 2025</span>
    <span class="tb-pill warn" title="{DISCLAIMER}">⚠️ {DISCLAIMER_SHORT}</span>
  </div>
</div>
""", unsafe_allow_html=True)
_, signout_col = st.columns([9, 1])
signout_col.button("Sign out", on_click=sign_out, key="sign_out", width="stretch")

total = len(data)
active = data[data["status"] == "Active"]
closed = data[data["status"] == "Closed"]
closed_2025 = int((closed["closure_date"].dt.year == 2025).sum())
closed_2024 = int((closed["closure_date"].dt.year == 2024).sum())
at_risk_all = active[active["risk_tier"].isin(["High", "Medium"])]
kpis = [
    ("Customers", f"{total:,}", "accounts opened since 2019", ""),
    ("Active accounts", f"{len(active):,}", f"{len(active) / total:.0%} of all accounts", ""),
    ("Attrition rate", f"{len(closed) / total:.1%}", f"{len(closed):,} accounts closed", "gold"),
    ("Closed in 2025", f"{closed_2025}", f"{closed_2025 - closed_2024:+d} vs 2024 ({closed_2024})", ""),
    ("Monthly fees lost", inr(closed["monthly_fees_inr"].sum()), "fees no longer collected", ""),
    ("Value at risk", inr(at_risk_all["lifetime_value_inr"].sum()), f"{len(at_risk_all)} high/medium-risk customers", "gold"),
]
st.markdown('<div class="kpi-grid">' + "".join(
    f'<div class="kpi {cls}"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'
    for label, value, sub, cls in kpis) + "</div>", unsafe_allow_html=True)


# ============================================================
# STEP 5: ASK AI (Gemini -> SQL -> SQLite -> answer + recommendations)
# ============================================================
@st.cache_resource
def get_ai():
    """Create the assistant once. The key comes from .streamlit/secrets.toml (or the GEMINI_API_KEY env var)."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        preferred = st.secrets.get("GEMINI_MODEL")
    except Exception:
        key, preferred = None, None
    key = key or os.environ.get("GEMINI_API_KEY")                 # Hugging Face Spaces pass secrets this way
    preferred = preferred or os.environ.get("GEMINI_MODEL")
    if not key:
        return None
    models = [preferred] + [m for m in DEFAULT_MODELS if m != preferred] if preferred else None
    return BankAI(key, CLEAN_DB, models)


def ai_chart(ans, i):
    """Turn the AI's chart suggestion into a Plotly chart (falls back to a sensible default)."""
    if not ans.queries:
        return None
    spec = ans.chart or {}
    idx = spec.get("query_index", 0) if isinstance(spec.get("query_index", 0), int) else 0
    q = ans.queries[idx] if idx < len(ans.queries) else ans.queries[0]
    df = q.data
    if df is None or len(df) < 2 or spec.get("kind") == "none":
        return None
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    other = [c for c in df.columns if c not in numeric]
    x, y = spec.get("x"), spec.get("y")
    if x not in df.columns:
        x = other[0] if other else df.columns[0]
    if y not in df.columns or y not in numeric:
        y = next((c for c in numeric if c != x), None)
    if y is None or len(df) > 40:
        return None
    kind = spec.get("kind", "bar")
    if kind == "line":
        fig = px.line(df, x=x, y=y, markers=True)
        fig.update_traces(line_color=WINE, line_width=2.5, marker_size=8)
    elif kind == "pie" and len(df) <= 6:
        fig = px.pie(df, names=x, values=y, color_discrete_sequence=SERIES)
        fig.update_traces(textinfo="label+percent", marker_line_color="white", marker_line_width=2)
    else:
        horizontal = df[x].astype(str).str.len().max() > 14 or len(df) > 8
        plot = df.sort_values(y, ascending=horizontal) if horizontal else df
        fig = px.bar(plot, x=y if horizontal else x, y=x if horizontal else y, orientation="h" if horizontal else "v",
                     text_auto=".3~s")
        fig.update_traces(marker_color=WINE, marker_line_color="white", marker_line_width=1.5, textposition="outside",
                          cliponaxis=False)
    style(fig, height=300 if len(df) <= 8 else 380, legend=False)
    if kind == "line" and not pd.api.types.is_numeric_dtype(df[x]):
        fig.update_xaxes(type="category")                  # '2025-03' stays a month label, not a weekly date axis
    return fig


def render_answer(ans, i):
    st.markdown(ans.text.replace("$", "\\$"))                     # '$' would otherwise switch on maths mode
    if ans.queries:
        fig = ai_chart(ans, i)
        tabs = st.tabs((["📊 Chart"] if fig else []) + ["🧾 Data", "🛠️ SQL"])
        offset = 1 if fig else 0
        if fig:
            with tabs[0]:
                show(fig, key=f"ai_fig_{i}")
        with tabs[offset]:
            for q in ans.queries:
                st.caption(q.purpose)
                if q.error:
                    st.warning(f"Query failed: {q.error}")
                else:
                    st.dataframe(q.data, hide_index=True, height=min(38 * (len(q.data) + 1), 300))
        with tabs[offset + 1]:
            for q in ans.queries:
                st.caption(q.purpose)
                st.code(q.sql, language="sql")
    if ans.model:
        st.caption(f"⚡ {ans.model} · {ans.seconds:.1f}s · every number comes from a SQL query on the bank database")


# ------------------------------------------------------------
# Public-demo quota guard: once the app is live, EVERY visitor shares ONE Gemini key
# ------------------------------------------------------------
@st.cache_resource
def usage_log():
    """One log shared by ALL visitors (st.cache_resource = one object per server process, not per browser tab).
    It holds the times (epoch seconds) of questions sent to Gemini during the last 24 hours."""
    return {"lock": threading.Lock(), "times": []}


def chat_allowed(asked_this_session: int, times_last_24h: list[float], now: float) -> tuple[bool, str]:
    """Decide whether one more question may be sent to Gemini.

    asked_this_session : questions THIS visitor already sent (resets when they reload the page)
    times_last_24h     : epoch seconds of every question sent by ALL visitors in the last 24 h, oldest first
    now                : current epoch seconds (time.time())
    Return (True, "") to allow it, or (False, "a friendly message for the visitor") to refuse it.
    """
    PER_VISITOR, PER_HOUR, PER_DAY = 8, 30, 100     # tune to your Gemini tier: each question uses ~2 Gemini calls
    if asked_this_session >= PER_VISITOR:
        return False, f"You've reached this demo's limit of {PER_VISITOR} questions per visit. Thanks for trying it!"
    if len(times_last_24h) >= PER_DAY:
        hours = max(1, round((times_last_24h[0] + 86_400 - now) / 3600))     # when the oldest question expires
        return False, f"The demo's daily question limit is used up. Please try again in about {hours} hour(s)."
    if sum(now - t < 3600 for t in times_last_24h) >= PER_HOUR:
        return False, "The demo is busy right now. Please try again in a few minutes."
    return True, ""


def take_quota_slot() -> tuple[bool, str]:
    """Apply chat_allowed() and record the question if allowed. The lock stops two visitors racing past a limit."""
    log, now = usage_log(), time.time()
    with log["lock"]:
        log["times"] = [t for t in log["times"] if now - t < 86_400]          # keep the last 24 h only
        allowed, reason = chat_allowed(st.session_state.get("asked", 0), log["times"], now)
        if allowed:
            log["times"].append(now)
            st.session_state["asked"] = st.session_state.get("asked", 0) + 1
    return allowed, reason


ai = get_ai()
st.session_state.setdefault("chat", [])
SUGGESTIONS = ["Why did closures rise in late 2024?",
               "Which account type loses the most customers?",
               "Top 10 high-risk customers with unresolved complaints",
               "How did the March 2025 app outage affect us?",
               "Which states have the highest attrition?",
               "How can we retain Basic Savings customers?"]


def use_suggestion():
    if st.session_state.get("suggest"):
        st.session_state["pending"] = st.session_state["suggest"]
    st.session_state["suggest"] = None


st.markdown('<div id="ask-ai" style="scroll-margin-top:20px"></div>', unsafe_allow_html=True)
with st.container(border=True, key="card_ai"):
    head_l, head_r = st.columns([5, 1], vertical_alignment="center")
    head_l.markdown(f'<span class="ai-title">💬 Ask {AI_NAME}</span><span class="ai-badge">Gemini + SQL</span>'
                    '<div class="card-sub">Ask anything about customers, closures, complaints or revenue. '
                    f'{AI_NAME} writes SQL, runs it on the bank\'s SQLite database and explains the result with recommendations.</div>',
                    unsafe_allow_html=True)
    if head_r.button("🧹 Clear chat", width="stretch", disabled=not st.session_state["chat"]):
        st.session_state["chat"] = []
        st.rerun()

    if ai is None:
        st.info("Add your Gemini key to `.streamlit/secrets.toml` as `GEMINI_API_KEY = \"...\"` to enable the assistant.")
    st.pills("Try asking", SUGGESTIONS, key="suggest", on_change=use_suggestion, disabled=ai is None)

    # Empty chat = compact; once a conversation starts it becomes a fixed-height scrolling window
    history = st.container(height=520 if st.session_state["chat"] else "content", border=False,
                           autoscroll=True, key="chat_history")
    with history:
        if not st.session_state["chat"]:
            with st.chat_message("assistant", avatar="🏦"):
                st.markdown(f"**Namaste! I'm {AI_NAME}.** Ask me about attrition, complaints, account types, states, "
                            "fees or risky customers. I'll query the database and suggest what to do. "
                            "Pick a question above or type your own below.")
        for i, msg in enumerate(st.session_state["chat"]):
            with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "🏦"):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    render_answer(msg["answer"], i)

    question = st.chat_input("Ask about customers, closures, complaints, revenue…", key="chat_box", disabled=ai is None)
    question = question or st.session_state.pop("pending", None)
    if question and ai is not None:
        allowed, reason = take_quota_slot()
        if not allowed:
            st.warning(reason or "The demo's question limit has been reached. Please try again later.", icon="⏳")
            question = None
    if question and ai is not None:
        past = [{"question": m["answer"].question, "answer": m["answer"].text,
                 "sql": m["answer"].queries[0].sql if m["answer"].queries else ""}
                for m in st.session_state["chat"] if m["role"] == "assistant"]
        st.session_state["chat"].append({"role": "user", "content": question})
        with history:
            with st.chat_message("user", avatar="🧑‍💼"):
                st.markdown(question)
            with st.chat_message("assistant", avatar="🏦"):
                with st.spinner(f"{AI_NAME} is writing SQL and querying the database…"):
                    answer = ai.ask(question, past)
        st.session_state["chat"].append({"role": "assistant", "answer": answer})
        st.rerun()


# ============================================================
# STEP 6: DASHBOARD FILTERS (apply to every chart below)
# ============================================================
section("trends", "📊 Portfolio dashboard", "Use the filters to slice every chart below. Hover over any chart for details.")
with st.container(border=True, key="card_filters"):
    f1, f2, f3, f4, f5, f6 = st.columns([1.2, 1.1, 1, 1.1, 1.3, 1.4])
    sel_type = f1.multiselect("Account type", sorted(data["account_type"].unique()), placeholder="All")
    sel_rel = f2.multiselect("Relationship", sorted(data["relationship"].unique()), placeholder="All")
    sel_chan = f3.multiselect("Channel", sorted(data["acquisition_channel"].unique()), placeholder="All")
    sel_occ = f4.multiselect("Occupation", sorted(data["occupation"].unique()), placeholder="All")
    sel_state = f5.multiselect("State", sorted(data["state"].unique()), placeholder="All")
    yr_min, yr_max = int(data["open_year"].min()), int(data["open_year"].max())
    sel_years = f6.slider("Account opened", yr_min, yr_max, (yr_min, yr_max))

f = data.copy()
for col, sel in [("account_type", sel_type), ("relationship", sel_rel), ("acquisition_channel", sel_chan),
                 ("occupation", sel_occ), ("state", sel_state)]:
    if sel:
        f = f[f[col].isin(sel)]
f = f[f["open_year"].between(*sel_years)]
fc = complaints[complaints["customer_id"].isin(f["customer_id"])]

if f.empty:
    st.warning("No customers match these filters. Remove a filter to see the dashboards.")
    st.stop()

st.caption(f"Showing **{len(f):,}** customers · attrition **{f['closed'].mean():.1%}** · "
           f"**{int(f['closed'].sum()):,}** closed · **{len(fc):,}** complaints")

# ============================================================
# STEP 7: TRENDS: when do customers leave?
# ============================================================
months = pd.period_range("2023-01", "2025-12", freq="M")
trend = pd.DataFrame({"month": months.to_timestamp()})
trend["closures"] = [((f["closure_date"] >= m.start_time) & (f["closure_date"] <= m.end_time)).sum() for m in months]
trend["active_start"] = [((f["open_date"] < m.start_time) & (f["closure_date"].isna() | (f["closure_date"] >= m.start_time))).sum()
                         for m in months]
trend["rate"] = 100 * trend["closures"] / trend["active_start"].replace(0, np.nan)
peak = trend.loc[trend["closures"].idxmax()]

c1, c2 = st.columns([2, 1])
with c1:
    with card("trend", f"Closures peaked in {peak['month']:%b %Y} ({int(peak['closures'])} accounts)",
              "Accounts closed per month. Lines mark the Basic Savings fee hike and the app/UPI outage."):
        fig = go.Figure(go.Bar(x=trend["month"], y=trend["closures"], marker_color=CLOSED, customdata=trend["rate"],
                               hovertemplate="<b>%{x|%b %Y}</b><br>%{y} accounts closed<br>%{customdata:.1f}% of active base<extra></extra>"))
        for when, label in [("2024-07-01", "Fee hike"), ("2025-03-10", "App outage")]:
            fig.add_shape(type="line", x0=when, x1=when, y0=0, y1=1, yref="paper", line=dict(color=WINE, width=1.5))
            fig.add_annotation(x=when, y=1, yref="paper", text=label, showarrow=False, xanchor="left", yanchor="top",
                               xshift=4, font=dict(color=WINE, size=12))
        style(fig, 320)
        fig.update_traces(marker_line_color="white", marker_line_width=1)
        show(fig, "trend")
with c2:
    yearly = pd.DataFrame({"year": range(2019, 2026)})
    yearly["Opened"] = [(f["open_date"].dt.year == y).sum() for y in yearly["year"]]
    yearly["Closed"] = [(f["closure_date"].dt.year == y).sum() for y in yearly["year"]]
    with card("yearly", "New accounts vs closures each year", "Is the book growing or shrinking?"):
        fig = go.Figure()
        fig.add_bar(x=yearly["year"], y=yearly["Opened"], name="Opened", marker_color=ACTIVE,
                    hovertemplate="%{x}: %{y} opened<extra></extra>")
        fig.add_bar(x=yearly["year"], y=yearly["Closed"], name="Closed", marker_color=CLOSED,
                    hovertemplate="%{x}: %{y} closed<extra></extra>")
        style(fig, 320, legend=True)
        fig.update_layout(bargap=0.25, bargroupgap=0.08)
        fig.update_traces(marker_line_color="white", marker_line_width=1.5)
        show(fig, "yearly")

# ============================================================
# STEP 8: WHO LEAVES?
# ============================================================
section("who", "👥 Who leaves?", "Attrition rate by segment. Orange = the riskiest group, grey line = overall rate.")
r1 = st.columns(3)
for col_box, (col, label, order) in zip(r1, [("account_type", "account type", ["Basic Savings", "Salary Account", "Wealth Account"]),
                                             ("relationship", "relationship", ["Single product", "Multi-product"]),
                                             ("acquisition_channel", "channel", ["Branch", "Digital", "Referral"])]):
    with col_box:
        fig, t = rate_bar(f, col, order, height=270)
        top = t.loc[t["rate"].idxmax()]
        with card(f"who_{col}", f"{top[col]}: {top['rate']:.0f}% attrition", f"By {label}"):
            show(fig, f"who_{col}")
r2 = st.columns([1, 1, 1.2])
with r2[0]:
    fig, t = rate_bar(f, "occupation", ["Student", "Salaried", "Self-employed", "Retired", "Not specified"], height=270)
    top = t.loc[t["rate"].idxmax()]
    with card("who_occ", f"{top['occupation']}s leave most often ({top['rate']:.0f}%)", "By occupation"):
        show(fig, "who_occ")
with r2[1]:
    fig, t = rate_bar(f, "age_group", ["18-25", "26-35", "36-45", "46-60", "60+"], height=270)
    top = t.loc[t["rate"].idxmax()]
    with card("who_age", f"Age {top['age_group']} has the highest attrition ({top['rate']:.0f}%)", "By age group"):
        show(fig, "who_age")
with r2[2]:
    heat = f.pivot_table(index="account_type", columns="relationship", values="closed", aggfunc="mean") * 100
    counts = f.pivot_table(index="account_type", columns="relationship", values="closed", aggfunc="size")
    with card("who_heat", "Single-product customers are the weak spot in every account type",
              "Attrition rate: account type × relationship"):
        fig = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index, zmin=0, zmax=max(60, np.nanmax(heat.values)),
                                   colorscale=[[0, "#fff3ec"], [0.35, "#f9b893"], [0.7, "#f47230"], [1, "#a9461a"]],
                                   text=[[f"{v:.0f}%<br>n={int(n)}" if not np.isnan(v) else "" for v, n in zip(rv, rn)]
                                         for rv, rn in zip(heat.values, counts.fillna(0).values)],
                                   texttemplate="%{text}", textfont=dict(size=13), xgap=3, ygap=3, showscale=False,
                                   hovertemplate="%{y} · %{x}<br>Attrition %{z:.1f}%<extra></extra>"))
        style(fig, 270)
        show(fig, "who_heat")

# ============================================================
# STEP 9: WHY DO THEY LEAVE?
# ============================================================
section("why", "❓ Why do they leave?", "Reasons customers gave when closing their account.")
gone = f[f["closed"] == 1]
w1, w2 = st.columns([1, 1.6])
with w1:
    reasons = gone["closure_reason"].value_counts().sort_values()
    top_reason = reasons.index[-1] if len(reasons) else "-"
    with card("why_rank", f"Top reason: {top_reason}", "Share of all closures"):
        fig = go.Figure(go.Bar(y=reasons.index, x=reasons.values, orientation="h", marker_color=CLOSED,
                               text=[f"{v} ({v / reasons.sum():.0%})" for v in reasons.values], textposition="outside",
                               cliponaxis=False, hovertemplate="%{y}: %{x} closures<extra></extra>"))
        style(fig, 330)
        fig.update_xaxes(range=[0, reasons.max() * 1.35] if len(reasons) else None, showgrid=True, gridcolor=GRID)
        fig.update_traces(marker_line_color="white", marker_line_width=2)
        show(fig, "why_rank")
with w2:
    q = gone[gone["closure_date"] >= "2023-01-01"].copy()
    q["quarter"] = q["closure_date"].dt.to_period("Q").astype(str)
    by_q = q.groupby(["quarter", "closure_reason"]).size().reset_index(name="closures")
    with card("why_time", "'Hidden charges' jumped after the fee hike; 'Poor app experience' after the outage",
              "Closures per quarter by reason (click a legend item to hide it)"):
        fig = px.bar(by_q, x="quarter", y="closures", color="closure_reason", color_discrete_map=REASON_COLORS,
                     category_orders={"closure_reason": REASONS, "quarter": sorted(by_q["quarter"].unique())})
        style(fig, 330, legend=True)
        fig.update_traces(marker_line_color="white", marker_line_width=1,
                          hovertemplate="%{x}<br>%{fullData.name}: %{y}<extra></extra>")
        show(fig, "why_time")

# ============================================================
# STEP 10: COMPLAINTS -> CLOSURES
# ============================================================
section("complaints", "📞 Do complaints lead to closures?", "How the support experience relates to attrition.")
k1, k2, k3 = st.columns([1, 1.15, 1])
with k1:
    fig, t = rate_bar(f, "complaint_experience", ["None", "Satisfied", "Unhappy", "Escalated"], height=300)
    esc = t.set_index("complaint_experience")["rate"].get("Escalated", np.nan)
    none = t.set_index("complaint_experience")["rate"].get("None", np.nan)
    with card("cmp_exp", f"Escalated complaints: {esc:.0f}% attrition vs {none:.0f}% with none",
              "Attrition by complaint experience (Unhappy = CSAT 40 or below)"):
        show(fig, "cmp_exp")
with k2:
    cc = fc.merge(f[["customer_id", "closed"]], on="customer_id")
    cc = cc[cc["category"] != "Not recorded"]
    cat = (cc.drop_duplicates(["customer_id", "category"]).groupby("category")
             .agg(customers=("customer_id", "size"), rate=("closed", "mean")).reset_index())
    stats = cc.groupby("category").agg(n=("complaint_id", "size"), esc=("escalated", "mean"), csat=("csat_score", "mean"))
    cat = cat.merge(stats, on="category").sort_values("rate")
    cat["rate"] *= 100
    with card("cmp_cat", f"'{cat.iloc[-1]['category']}' complaints end in closure most often" if len(cat) else "Complaint categories",
              "% of customers who raised this complaint and later closed their account"):
        fig = go.Figure(go.Bar(y=cat["category"], x=cat["rate"], orientation="h",
                               marker_color=[CLOSED if v == cat["rate"].max() else NEUTRAL for v in cat["rate"]],
                               text=[f"{v:.0f}%" for v in cat["rate"]], textposition="outside", cliponaxis=False,
                               customdata=np.stack([cat["n"], cat["esc"] * 100, cat["csat"]], axis=1),
                               hovertemplate="<b>%{y}</b><br>%{x:.0f}% later closed<br>%{customdata[0]} complaints · "
                                             "%{customdata[1]:.0f}% escalated · avg CSAT %{customdata[2]:.0f}<extra></extra>"))
        style(fig, 300)
        fig.update_xaxes(ticksuffix="%", range=[0, max(cat["rate"].max() * 1.25, 10)] if len(cat) else None,
                         showgrid=True, gridcolor=GRID)
        fig.update_traces(marker_line_color="white", marker_line_width=1.5)
        show(fig, "cmp_cat")
with k3:
    lag = gone["days_last_complaint_to_closure"].dropna()
    lag = lag[lag.between(0, 180)]
    med = lag.median() if len(lag) else 0
    with card("cmp_lag", f"Customers close a median {med:.0f} days after complaining",
              "Closures with a complaint in the 6 months before closing"):
        fig = go.Figure(go.Histogram(x=lag, xbins=dict(start=0, end=180, size=10), marker_color=CLOSED))
        fig.add_vline(x=med, line_width=1.5, line_color=WINE)
        fig.add_annotation(x=med, y=1, yref="paper", text=f"median {med:.0f} days", showarrow=False,
                           xanchor="left", xshift=4, yanchor="top", font=dict(color=WINE))
        style(fig, 300)
        fig.update_traces(marker_line_color="white", marker_line_width=1.5,
                          hovertemplate="%{x} days: %{y} customers<extra></extra>")
        fig.update_xaxes(title="days from last complaint to closure")
        show(fig, "cmp_lag")

# ============================================================
# STEP 11: WHERE + RETENTION CURVE
# ============================================================
section("retention", "🗺️ Where they are & how long they stay", "State-level attrition and the survival curve of accounts.")
g1, g2 = st.columns([1, 1.25])
with g1:
    fig, t = rate_bar(f, "state", horizontal=True, height=430)
    top = t.loc[t["rate"].idxmax()]
    with card("where", f"{top['state']} has the highest attrition ({top['rate']:.0f}%, n={int(top['customers'])})",
              "Attrition rate by state. Small states have few customers, so hover to see counts."):
        show(fig, "where")
with g2:
    with card("km", "How long do accounts stay open?", "Kaplan-Meier survival curve: % of accounts still open after N months"):
        compare = st.segmented_control("Compare by", ["Relationship", "Account type", "Channel"], default="Relationship",
                                       key="km_by", label_visibility="collapsed")
        col = {"Relationship": "relationship", "Account type": "account_type", "Channel": "acquisition_channel"}[compare or "Relationship"]
        fig = go.Figure()
        for i, (grp, sub) in enumerate(f.groupby(col)):
            curve = km_curve(sub["tenure_months"].values, sub["closed"].values)
            at24 = curve.loc[curve["months"] <= 24, "still_open_pct"].iloc[-1]
            fig.add_trace(go.Scatter(x=curve["months"], y=curve["still_open_pct"], mode="lines", line_shape="hv",
                                     name=f"{grp} ({at24:.0f}% open at 2 yrs)", line=dict(color=SERIES[i % 6], width=2.5),
                                     hovertemplate=f"<b>{grp}</b><br>%{{x:.0f}} months: %{{y:.1f}}% still open<extra></extra>"))
        style(fig, 360, legend=True)
        fig.update_yaxes(ticksuffix="%", range=[0, 102])
        fig.update_xaxes(title="months since account opened")
        show(fig, "km")

# ============================================================
# STEP 12: AT-RISK CUSTOMERS: who to call next
# ============================================================
section("at-risk", "🚨 At-risk customers: who to call next", "Active customers ranked by attrition risk score.")
act = f[f["status"] == "Active"].copy()
tiers = st.columns(3)
for box, tier in zip(tiers, ["High", "Medium", "Low"]):
    sub = act[act["risk_tier"] == tier]
    box.markdown(f'<div class="risk-card"><div class="t"><span class="dot" style="background:{RISK_COLORS[tier]}"></span>'
                 f'{tier} risk</div><div class="v">{len(sub):,} customers</div>'
                 f'<div class="card-sub">{inr(sub["lifetime_value_inr"].sum())} lifetime value</div></div>',
                 unsafe_allow_html=True)


def why_flagged(r):
    flags = []
    if r["escalations_count"] > 0 and pd.notna(r["last_complaint_date"]) and r["last_complaint_date"] >= pd.Timestamp("2025-09-01"):
        flags.append("Recent escalation")
    if pd.notna(r["worst_csat"]) and r["worst_csat"] <= 40:
        flags.append(f"Unhappy complaint (CSAT {int(r['worst_csat'])})")
    if r["relationship"] == "Single product":
        flags.append("Single product")
    if r["kyc_overdue"] == 1:
        flags.append("KYC overdue")
    if r["account_type"] == "Basic Savings" and r["monthly_fees_inr"] > 250:
        flags.append("High fees")
    if r["occupation"] == "Student":
        flags.append("Student")
    return " · ".join(flags) if flags else "Profile-based score"


risky = act[act["risk_tier"].isin(["High", "Medium"])].sort_values("attrition_risk_score", ascending=False).copy()
risky["why"] = risky.apply(why_flagged, axis=1)
table = risky[["customer_id", "name", "account_type", "relationship", "acquisition_channel", "state",
               "attrition_risk_score", "risk_tier", "lifetime_value_inr", "complaints_count", "why"]]
with card("risk_table", f"{len(risky)} customers need attention: {inr(risky['lifetime_value_inr'].sum())} of lifetime value",
          "Sorted by risk score. Download the list for the retention team."):
    st.dataframe(table, hide_index=True, height=420, column_config={
        "customer_id": "Customer ID", "name": "Name", "account_type": "Account", "relationship": "Relationship",
        "acquisition_channel": "Channel", "state": "State",
        "attrition_risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%d"),
        "risk_tier": "Tier", "lifetime_value_inr": st.column_config.NumberColumn("Lifetime value (₹)", format="localized"),
        "complaints_count": "Complaints", "why": st.column_config.TextColumn("Why flagged", width="large")})
    st.download_button("⬇️ Download call list (CSV)", table.to_csv(index=False).encode("utf-8"),
                       "demo_at_risk_customers.csv", "text/csv")

# ============================================================
# STEP 13: FOOTER
# ============================================================
st.markdown(f'<div class="tb-footer"><b>{DISCLAIMER}</b><br>Built with Python · SQLite · Streamlit · Plotly · '
            'Google Gemini.</div>', unsafe_allow_html=True)
