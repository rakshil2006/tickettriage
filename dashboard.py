"""
Support Ticket Triage Dashboard
Run with: streamlit run dashboard.py
"""

import json
import os
import csv
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ticket Triage Dashboard",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label { color: #94a3b8 !important; font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem 1.25rem;
}
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; }
[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-size: 2rem; font-weight: 700; }
[data-testid="stMetricDelta"] { font-size: 0.8rem; }

/* ── Main background ── */
.main .block-container { background: #0f172a; padding-top: 1.5rem; }

/* ── Section headers ── */
.section-header {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
    margin: 1.5rem 0 0.75rem;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 0.4rem;
}

/* ── Priority badges ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.badge-urgent  { background: #450a0a; color: #fca5a5; border: 1px solid #7f1d1d; }
.badge-high    { background: #431407; color: #fdba74; border: 1px solid #7c2d12; }
.badge-medium  { background: #1e3a5f; color: #93c5fd; border: 1px solid #1e40af; }
.badge-low     { background: #052e16; color: #86efac; border: 1px solid #14532d; }
.badge-review  { background: #2e1065; color: #d8b4fe; border: 1px solid #4c1d95; }
.badge-auto    { background: #052e16; color: #86efac; border: 1px solid #14532d; }

/* ── Table ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }
[data-testid="stDataFrameResizable"] { border: 1px solid #334155 !important; border-radius: 10px; }

/* ── Review card ── */
.review-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-left: 3px solid #818cf8;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
}
.review-card h4 { color: #e2e8f0; margin: 0 0 0.3rem; font-size: 0.9rem; font-weight: 600; }
.review-card p  { color: #94a3b8; margin: 0; font-size: 0.8rem; line-height: 1.5; }
.review-card .meta { display: flex; gap: 0.6rem; margin-top: 0.5rem; align-items: center; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background: #1e293b; border-radius: 10px; padding: 4px; gap: 2px; }
.stTabs [data-baseweb="tab"] { background: transparent; color: #64748b; border-radius: 7px; font-size: 0.85rem; }
.stTabs [aria-selected="true"] { background: #334155 !important; color: #f1f5f9 !important; }

/* ── Plotly chart backgrounds ── */
.js-plotly-plot .plotly { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Colour palettes ─────────────────────────────────────────────────────────────
PRIORITY_COLORS = {
    "Urgent": "#ef4444",
    "High":   "#f97316",
    "Medium": "#3b82f6",
    "Low":    "#22c55e",
}
CATEGORY_COLORS = {
    "Billing":   "#a78bfa",
    "Technical": "#38bdf8",
    "Account":   "#fb923c",
    "Shipping":  "#34d399",
    "Other":     "#94a3b8",
}
PLOTLY_TEMPLATE = dict(
    paper_bgcolor="#1e293b",
    plot_bgcolor="#1e293b",
    font=dict(color="#94a3b8", family="Inter"),
)
_GRID    = dict(gridcolor="#334155",        zerolinecolor="#334155")
_NO_GRID = dict(gridcolor="rgba(0,0,0,0)", zerolinecolor="rgba(0,0,0,0)")

# ── Data loading ────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent

@st.cache_data
def load_data():
    results_path = BASE / "results.csv"
    tickets_path = BASE / "tickets.csv"
    review_path  = BASE / "review_log.json"

    if not results_path.exists():
        return None, None, None

    results = pd.read_csv(results_path)

    tickets = None
    if tickets_path.exists():
        tickets = pd.read_csv(tickets_path)
        results = results.merge(
            tickets[["id", "received_at", "customer", "subject"]],
            on="id", how="left"
        )

    review = []
    if review_path.exists():
        with open(review_path, encoding="utf-8") as f:
            review = json.load(f)

    return results, tickets, review

results, tickets, review_log = load_data()

# ── Guard ───────────────────────────────────────────────────────────────────────
if results is None:
    st.title("🎫 Support Ticket Triage")
    st.info(
        "The dashboard is ready, but no results dataset is included in this "
        "deployment. Ticket data is excluded from the public repository to "
        "protect customer information."
    )
    st.stop()

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎫 Triage Dashboard")
    st.markdown("<p style='color:#475569;font-size:0.78rem;margin-top:-8px'>gemini-3.5-flash-lite</p>", unsafe_allow_html=True)
    st.divider()

    st.markdown("<p class='section-header'>Filters</p>", unsafe_allow_html=True)

    priority_opts = ["All"] + sorted(results["priority"].dropna().unique().tolist(),
                                     key=lambda x: ["Urgent","High","Medium","Low"].index(x) if x in ["Urgent","High","Medium","Low"] else 99)
    sel_priority = st.selectbox("Priority", priority_opts)

    category_opts = ["All"] + sorted(results["category"].dropna().unique().tolist())
    sel_category = st.selectbox("Category", category_opts)

    sel_review = st.selectbox("Review status", ["All", "Needs review", "Auto-triaged"])

    if "subject" in results.columns:
        search = st.text_input("Search subject / ID", placeholder="e.g. T-0072 or billing")
    else:
        search = ""

    st.divider()
    st.markdown(f"<p style='color:#475569;font-size:0.75rem'>Total tickets: <b style='color:#94a3b8'>{len(results)}</b></p>", unsafe_allow_html=True)

# ── Apply filters ───────────────────────────────────────────────────────────────
df = results.copy()
if sel_priority != "All":
    df = df[df["priority"] == sel_priority]
if sel_category != "All":
    df = df[df["category"] == sel_category]
if sel_review == "Needs review":
    df = df[df["needs_review"] == "yes"]
elif sel_review == "Auto-triaged":
    df = df[df["needs_review"] == "no"]
if search:
    mask = df["id"].str.contains(search, case=False, na=False)
    if "subject" in df.columns:
        mask |= df["subject"].str.contains(search, case=False, na=False)
    df = df[mask]

# ── Header ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='display:flex;align-items:center;gap:12px;margin-bottom:0.5rem'>
  <div style='font-size:2rem'>🎫</div>
  <div>
    <h1 style='margin:0;color:#f1f5f9;font-size:1.6rem;font-weight:700'>Support Ticket Triage</h1>
    <p style='margin:0;color:#475569;font-size:0.82rem'>AI-powered classification dashboard · gemini-3.5-flash-lite</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── KPI row ─────────────────────────────────────────────────────────────────────
total      = len(results)
auto_count = (results["needs_review"] == "no").sum()
rev_count  = (results["needs_review"] == "yes").sum()
urgent_count = (results["priority"] == "Urgent").sum()
auto_pct   = auto_count / total * 100

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Tickets",    f"{total}")
k2.metric("Auto-triaged",     f"{auto_count}", f"{auto_pct:.1f}%")
k3.metric("Needs Review",     f"{rev_count}",  f"{rev_count/total*100:.1f}%")
k4.metric("Urgent",           f"{urgent_count}")
k5.metric("Filtered View",    f"{len(df)}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ─────────────────────────────────────────────────────────────────────────
tab_overview, tab_tickets, tab_review = st.tabs([
    "📊  Overview", "📋  Tickets", "🔍  Review Queue"
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
with tab_overview:
    col_l, col_r = st.columns(2, gap="medium")

    # Priority donut
    with col_l:
        st.markdown("<p class='section-header'>By Priority</p>", unsafe_allow_html=True)
        prio_df = results[results["needs_review"]=="no"]["priority"].value_counts().reset_index()
        prio_df.columns = ["Priority","Count"]
        order = ["Urgent","High","Medium","Low"]
        prio_df["Priority"] = pd.Categorical(prio_df["Priority"], categories=order, ordered=True)
        prio_df = prio_df.sort_values("Priority")
        fig_p = px.pie(
            prio_df, names="Priority", values="Count",
            hole=0.55,
            color="Priority",
            color_discrete_map=PRIORITY_COLORS,
        )
        fig_p.update_traces(textposition="outside", textinfo="percent+label",
                            marker=dict(line=dict(color="#0f172a", width=2)))
        fig_p.update_layout(**PLOTLY_TEMPLATE, showlegend=False,
                            margin=dict(t=10, b=10, l=10, r=10), height=300)
        fig_p.update_xaxes(**_GRID)
        fig_p.update_yaxes(**_GRID)
        st.plotly_chart(fig_p, use_container_width=True)

    # Category bar
    with col_r:
        st.markdown("<p class='section-header'>By Category</p>", unsafe_allow_html=True)
        cat_df = results[results["needs_review"]=="no"]["category"].value_counts().reset_index()
        cat_df.columns = ["Category","Count"]
        fig_c = px.bar(
            cat_df, x="Count", y="Category", orientation="h",
            color="Category", color_discrete_map=CATEGORY_COLORS,
            text="Count",
        )
        fig_c.update_traces(textposition="outside",
                            marker_line_color="#0f172a", marker_line_width=1.5)
        fig_c.update_layout(**PLOTLY_TEMPLATE, showlegend=False,
                            margin=dict(t=10, b=10, l=10, r=120), height=300)
        fig_c.update_xaxes(**_GRID)
        fig_c.update_yaxes(categoryorder="total ascending", **_NO_GRID)
        st.plotly_chart(fig_c, use_container_width=True)

    # Priority × Category heatmap
    st.markdown("<p class='section-header'>Priority × Category Heat Map</p>", unsafe_allow_html=True)
    heat = results[results["needs_review"]=="no"].groupby(["category","priority"]).size().reset_index(name="n")
    heat_pivot = heat.pivot(index="category", columns="priority", values="n").fillna(0)
    for col in ["Urgent","High","Medium","Low"]:
        if col not in heat_pivot.columns:
            heat_pivot[col] = 0
    heat_pivot = heat_pivot[["Urgent","High","Medium","Low"]]

    fig_h = go.Figure(go.Heatmap(
        z=heat_pivot.values,
        x=heat_pivot.columns.tolist(),
        y=heat_pivot.index.tolist(),
        colorscale=[[0,"#1e293b"],[0.3,"#312e81"],[0.6,"#4f46e5"],[1,"#818cf8"]],
        text=heat_pivot.values.astype(int),
        texttemplate="%{text}",
        textfont=dict(color="#f1f5f9", size=14),
        showscale=False,
        hoverongaps=False,
    ))
    fig_h.update_layout(**PLOTLY_TEMPLATE, height=240,
                        margin=dict(t=10, b=10, l=10, r=10))
    fig_h.update_xaxes(side="top", **_NO_GRID)
    fig_h.update_yaxes(**_NO_GRID)
    st.plotly_chart(fig_h, use_container_width=True)

    # Review trigger breakdown
    if review_log:
        st.markdown("<p class='section-header'>Review Trigger Breakdown</p>", unsafe_allow_html=True)
        trigger_counts: dict = {}
        for e in review_log:
            r = e.get("review_reason","unknown")
            key = "low_confidence" if r.startswith("low_confidence") else \
                  "urgent_low_confidence" if r.startswith("urgent_low_confidence") else r
            trigger_counts[key] = trigger_counts.get(key, 0) + 1

        trig_df = pd.DataFrame(list(trigger_counts.items()), columns=["Trigger","Count"])
        trig_df = trig_df.sort_values("Count", ascending=False)
        fig_t = px.bar(
            trig_df, x="Trigger", y="Count",
            color="Count",
            color_continuous_scale=["#312e81","#818cf8"],
            text="Count",
        )
        fig_t.update_traces(textposition="outside", marker_line_color="#0f172a", marker_line_width=1)
        fig_t.update_layout(**PLOTLY_TEMPLATE, showlegend=False, coloraxis_showscale=False,
                            height=240, margin=dict(t=10,b=10,l=10,r=10))
        fig_t.update_xaxes(**_NO_GRID)
        fig_t.update_yaxes(**_GRID)
        st.plotly_chart(fig_t, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — TICKETS TABLE
# ════════════════════════════════════════════════════════════════════════════════
with tab_tickets:
    st.markdown(f"<p class='section-header'>Showing {len(df)} tickets</p>", unsafe_allow_html=True)

    # Build display dataframe
    display_cols = ["id"]
    if "received_at" in df.columns: display_cols.append("received_at")
    if "customer"    in df.columns: display_cols.append("customer")
    if "subject"     in df.columns: display_cols.append("subject")
    display_cols += ["category","priority","needs_review"]

    show_df = df[display_cols].copy()

    # Colour-map columns
    def style_priority(val):
        colors = {"Urgent":"#450a0a","High":"#431407","Medium":"#1e3a5f","Low":"#052e16"}
        text   = {"Urgent":"#fca5a5","High":"#fdba74","Medium":"#93c5fd","Low":"#86efac"}
        bg = colors.get(val,"#1e293b")
        fg = text.get(val,"#e2e8f0")
        return f"background-color:{bg};color:{fg};font-weight:600;border-radius:4px"

    def style_review(val):
        if val == "yes":
            return "background-color:#2e1065;color:#d8b4fe;font-weight:600"
        return "background-color:#052e16;color:#86efac;font-weight:600"

    styled = (
        show_df.style
        .applymap(style_priority, subset=["priority"])
        .applymap(style_review,   subset=["needs_review"])
        .set_properties(**{"background-color":"#1e293b","color":"#e2e8f0","border":"1px solid #334155"})
    )

    st.dataframe(styled, use_container_width=True, height=520, hide_index=True)

    # Download button
    csv_bytes = df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️  Download filtered CSV",
        data=csv_bytes,
        file_name="filtered_results.csv",
        mime="text/csv",
    )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — REVIEW QUEUE
# ════════════════════════════════════════════════════════════════════════════════
with tab_review:
    if not review_log:
        st.info("No tickets in the review queue.")
    else:
        st.markdown(f"<p class='section-header'>{len(review_log)} tickets flagged for human review</p>",
                    unsafe_allow_html=True)

        # Build review dataframe for quick filtering
        rev_df = pd.DataFrame(review_log)
        rev_df = rev_df.merge(
            results[["id","category","priority"]].rename(columns={"category":"cat","priority":"prio"}),
            on="id", how="left"
        )

        # Filter controls
        fc1, fc2 = st.columns([2,1])
        with fc1:
            trig_opts = ["All"] + sorted(rev_df["review_reason"].apply(
                lambda r: "low_confidence" if str(r).startswith("low_confidence") else
                          "urgent_low_confidence" if str(r).startswith("urgent_low_confidence") else r
            ).unique().tolist())
            sel_trig = st.selectbox("Filter by trigger", trig_opts, key="rev_trig")
        with fc2:
            conf_min = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.05, key="rev_conf")

        rev_show = rev_df.copy()
        if sel_trig != "All":
            rev_show = rev_show[rev_show["review_reason"].str.startswith(
                sel_trig.replace("low_confidence","low_confidence").replace("urgent","urgent")
            )]
        rev_show = rev_show[rev_show["confidence"].fillna(0) >= conf_min]

        st.markdown(f"<p style='color:#475569;font-size:0.78rem;margin-bottom:0.75rem'>"
                    f"Showing {len(rev_show)} entries</p>", unsafe_allow_html=True)

        for _, row in rev_show.iterrows():
            conf_val  = row.get("confidence")
            conf_disp = f"{conf_val:.0%}" if conf_val is not None else "—"
            reason    = row.get("review_reason","—")
            reasoning = row.get("reasoning","—")
            cat       = row.get("cat","—")
            prio      = row.get("prio","—")

            prio_badge_cls = {
                "Urgent":"badge-urgent","High":"badge-high",
                "Medium":"badge-medium","Low":"badge-low"
            }.get(prio,"badge-low")

            st.markdown(f"""
<div class="review-card">
  <h4>{row['id']}</h4>
  <p>{reasoning}</p>
  <div class="meta">
    <span class="badge {prio_badge_cls}">{prio}</span>
    <span class="badge" style="background:#1e293b;color:#94a3b8;border:1px solid #334155">{cat}</span>
    <span class="badge badge-review">🔍 {reason}</span>
    <span style="color:#64748b;font-size:0.75rem;margin-left:auto">confidence: <b style='color:#94a3b8'>{conf_disp}</b></span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;color:#334155;font-size:0.72rem;margin-top:2rem;padding-top:1rem;border-top:1px solid #1e293b'>
  Triage Dashboard · gemini-3.5-flash-lite · google-genai 3.6.1
</div>
""", unsafe_allow_html=True)
