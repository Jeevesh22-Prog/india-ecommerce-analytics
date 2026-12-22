"""Amazon India Sales Analytics Dashboard - Streamlit + DuckDB + Plotly."""

from datetime import timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from analytics import ai_analyst, insights, llm as llm_mod
from analytics.db import QUERIES, SIZE_ORDER, Analytics, Filters
from analytics.insights import inr
from analytics.anomaly import flag_anomalies
from analytics.ml import CATEGORICAL, LABELS, CancellationModel
from analytics.whatif import simulate

st.set_page_config(page_title="Amazon India Sales Analytics", page_icon="📊", layout="wide")

st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; max-width: 1500px; }
  /* KPI tiles */
  [data-testid="stMetric"] {
    background: #1a1d24; border: 1px solid #2a2e37; border-radius: 12px; padding: 14px 16px 10px;
  }
  [data-testid="stMetricLabel"] p { color: #9c9c9c; font-size: 0.82rem; letter-spacing: .02em; }
  [data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 650; }
  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #2a2e37; flex-wrap: wrap; }
  .stTabs [data-baseweb="tab"] { padding: 8px 12px; border-radius: 8px 8px 0 0; }
  .stTabs [aria-selected="true"] { background: #1a1d24; }
  /* Header */
  .hero { padding: 18px 22px; border-radius: 14px; margin-bottom: 14px;
          background: linear-gradient(120deg, #142338 0%, #1a1d24 55%, #24192a 100%); border: 1px solid #2a2e37; }
  .hero h1 { font-size: 1.9rem; margin: 0 0 4px 0; padding: 0; color: #efefef; }
  .hero p { color: #b8bcc6; margin: 0 0 10px 0; font-size: 0.95rem; }
  .pill { display: inline-block; padding: 3px 10px; margin: 0 6px 4px 0; border-radius: 999px; font-size: 0.78rem;
          background: #0f1a2b; border: 1px solid #23476f; color: #9dc8f7; }
  [data-testid="stSidebar"] { border-right: 1px solid #2a2e37; }
  [data-testid="stSidebar"] h2 { font-size: 1.1rem; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- Chart style -------------------------------- #
# Dark theme. Categorical palette stepped for a dark surface, colour-blind safe in this order
# (validated on #111318); sequential ramp runs dark (near zero) -> light (high) so low values recede.
SURFACE, CARD = "#111318", "#1a1d24"
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
SEQ_BLUE = ["#16243a", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"]
TEXT, MUTED, GRID, AXIS = "#efefef", "#9c9c9c", "#2a2e37", "#474747"

pio.templates["clean"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=TEXT),
        colorway=[BLUE, ORANGE, AQUA, "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=15, color=TEXT)),
        xaxis=dict(showgrid=False, linecolor=AXIS, ticks="", tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, zeroline=False, ticks="", tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor=CARD, font_color=TEXT, bordercolor=AXIS),
        coloraxis=dict(colorbar=dict(tickfont=dict(color=MUTED), outlinewidth=0)),
        margin=dict(l=10, r=10, t=40, b=10),
        bargap=0.35,
        legend=dict(orientation="h", y=1.08, x=0, title_text=""),
    )
)
pio.templates.default = "clean"

STATE_CENTROIDS = {  # approximate lat/lon of each state / UT, for the bubble map
    "Andaman & Nicobar": (11.7, 92.7), "Andhra Pradesh": (15.9, 79.7), "Arunachal Pradesh": (28.2, 94.7),
    "Assam": (26.2, 92.9), "Bihar": (25.6, 85.6), "Chandigarh": (30.7, 76.8), "Chhattisgarh": (21.3, 81.9),
    "Dadra & Nagar Haveli and Daman & Diu": (20.4, 72.9), "Delhi": (28.7, 77.1), "Goa": (15.4, 74.0),
    "Gujarat": (22.3, 71.2), "Haryana": (29.1, 76.1), "Himachal Pradesh": (31.9, 77.2), "Jammu & Kashmir": (33.8, 75.1),
    "Jharkhand": (23.6, 85.3), "Karnataka": (15.3, 75.7), "Kerala": (10.5, 76.3), "Ladakh": (34.2, 77.6),
    "Lakshadweep": (10.6, 72.6), "Madhya Pradesh": (23.5, 77.9), "Maharashtra": (19.4, 75.7), "Manipur": (24.7, 93.9),
    "Meghalaya": (25.5, 91.4), "Mizoram": (23.2, 92.9), "Nagaland": (26.2, 94.6), "Odisha": (20.5, 84.4),
    "Puducherry": (11.9, 79.8), "Punjab": (31.1, 75.3), "Rajasthan": (27.0, 74.2), "Sikkim": (27.5, 88.5),
    "Tamil Nadu": (11.1, 78.7), "Telangana": (18.1, 79.0), "Tripura": (23.9, 91.9), "Uttar Pradesh": (26.8, 80.9),
    "Uttarakhand": (30.1, 79.0), "West Bengal": (22.99, 87.9),
}


def show(fig, height=360):
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def get_analytics() -> Analytics:
    # One DuckDB connection per browser session, so users' filters never collide.
    if "analytics" not in st.session_state:
        st.session_state.analytics = Analytics()
    return st.session_state.analytics


@st.cache_resource(show_spinner="Training the cancellation model (about 5 seconds, once)...")
def get_model(data_file: str) -> CancellationModel:
    # Trained on all orders (not the sidebar filters), shared by every session.
    return CancellationModel(Analytics(data_file))


def get_llm():
    if "llm" not in st.session_state:
        st.session_state.llm = llm_mod.from_env()
    return st.session_state.llm


a = get_analytics()
llm = get_llm()

# -------------------------------- Filters --------------------------------- #
with st.sidebar:
    st.header("🔎 Filters")
    period = st.date_input("Order date", value=(a.min_date, a.max_date), min_value=a.min_date, max_value=a.max_date)
    start, end = period if isinstance(period, tuple) and len(period) == 2 else (a.min_date, a.max_date)
    states = st.multiselect("Ship-to state", a.all_states, placeholder="All states")
    categories = st.multiselect("Category", a.all_categories, placeholder="All categories")
    fulfilment = st.multiselect("Fulfilment", a.all_fulfilment, placeholder="Amazon and merchant",
                                help="Amazon = fulfilled by Amazon (FBA). Merchant = shipped by the seller via Easy Ship.")
    st.caption("Data: Amazon India sales report of an ethnic-wear seller, 31 Mar – 29 Jun 2022 (129k order lines). "
               "Amounts in ₹ (L = lakh, Cr = crore).")
    st.divider()
    if llm:
        st.caption(f"🤖 AI: {llm.label}")
    else:
        pasted = st.text_input("🤖 Gemini API key (optional)", type="password", placeholder="AIza...",
                               help="Turns on the AI Analyst. Free key, no card: https://aistudio.google.com/apikey. "
                                    "Kept only in this browser session, never saved.")
        if pasted.strip():
            st.session_state.llm = llm_mod.LLM(provider="gemini", model=llm_mod.PROVIDERS["gemini"]["model"],
                                               api_key=pasted.strip())
            st.rerun()
        st.caption("Or put GEMINI_API_KEY in a .env file (see README).")

current = Filters(start=start, end=end, states=tuple(states), categories=tuple(categories), fulfilment=tuple(fulfilment))
span = (end - start).days + 1
previous = Filters(start=start - timedelta(days=span), end=start - timedelta(days=1),
                   states=current.states, categories=current.categories, fulfilment=current.fulfilment)

a.apply(previous)
prev_k = a.query("kpis").iloc[0]
a.apply(current)
k = a.query("kpis").iloc[0]

# -------------------------------- Header ---------------------------------- #
st.markdown(
    '<div class="hero"><h1>📊 Amazon India Sales Analytics</h1>'
    "<p>129k real orders of an ethnic-wear seller on Amazon.in · cleaned and analysed with SQL, explained by AI, "
    "with a model that flags orders likely to be cancelled.</p>"
    '<span class="pill">SQL · DuckDB</span><span class="pill">Python · pandas</span><span class="pill">Streamlit · Plotly</span>'
    '<span class="pill">🤖 LLM analyst (Gemini)</span><span class="pill">🎯 scikit-learn</span></div>',
    unsafe_allow_html=True,
)
if a.is_sample:
    st.info("You're looking at a small **synthetic sample** (made-up orders), because the real Kaggle file isn't in "
            "`data/raw/`. Download it to see the real numbers: see *Data* in README.md.", icon="ℹ️")
st.caption(
    f"{start:%d %b %Y} – {end:%d %b %Y}"
    + (f" · {', '.join(states)}" if states else " · all of India")
    + (f" · {', '.join(categories)}" if categories else "")
    + (f" · {', '.join(fulfilment)}-fulfilled" if fulfilment else "")
)

if not k["orders"]:
    st.warning("No orders match these filters. Widen the date range or clear a filter.")
    st.stop()

COMPARE = prev_k["orders"] >= max(500, 0.2 * k["orders"])  # previous period must have enough data


def delta(cur, prev, fmt="pct"):
    if not COMPARE or pd.isna(prev) or not prev or pd.isna(cur):
        return None
    return f"{(cur - prev) * 100:+.1f} pp" if fmt == "pp" else f"{(cur / prev - 1):+.1%}"


if COMPARE:
    st.caption("Arrows compare with the previous period of the same length.")
c = st.columns(6)
c[0].metric("Net revenue", inr(k["revenue"]), delta(k["revenue"], prev_k["revenue"]))
c[1].metric("Orders", f"{int(k['orders']):,}", delta(k["orders"], prev_k["orders"]))
c[2].metric("Avg order value", inr(k["avg_order_value"]), delta(k["avg_order_value"], prev_k["avg_order_value"]))
c[3].metric("Units sold", f"{int(k['units'] or 0):,}", delta(k["units"], prev_k["units"]))
c[4].metric("Cancellation rate", f"{k['cancel_rate']:.1%}", delta(k["cancel_rate"], prev_k["cancel_rate"], "pp"), delta_color="inverse")
c[5].metric("Amazon-fulfilled", f"{k['amazon_fulfilled_share']:.0%}", delta(k["amazon_fulfilled_share"], prev_k["amazon_fulfilled_share"], "pp"))

tabs = st.tabs(["📈 Overview", "🤖 AI Analyst", "🗺️ States & cities", "👗 Products & sizes", "🚚 Fulfilment & cancellations",
                "🏷️ Promotions & B2B", "💡 Insights", "🎯 Cancellation risk (ML)", "🧮 SQL explorer"])

# ------------------------------- Overview --------------------------------- #
with tabs[0]:
    daily = a.query("daily_trend")
    fig = go.Figure()
    fig.add_bar(x=daily["order_date"], y=daily["revenue"], name="Daily revenue", marker_color="#1d3a5f",
                hovertemplate="%{x|%d %b}<br>₹%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=daily["order_date"], y=daily["revenue_7d_avg"], name="7-day average", line=dict(color=BLUE, width=2),
                    hovertemplate="%{x|%d %b}<br>7-day avg ₹%{y:,.0f}<extra></extra>")
    sens = st.session_state.get("anomaly_sens", 2.5)
    flagged = flag_anomalies(daily, threshold=sens)
    odd = flagged[flagged["is_anomaly"]]
    if not odd.empty:
        fig.add_scatter(x=odd["order_date"], y=odd["revenue"], mode="markers", name="Unusual day",
                        marker=dict(color=ORANGE, size=11, symbol="diamond", line=dict(color=SURFACE, width=2)),
                        customdata=odd[["expected", "robust_z"]],
                        hovertemplate="%{x|%d %b}: ₹%{y:,.0f}<br>expected ≈ ₹%{customdata[0]:,.0f} "
                                      "(z = %{customdata[1]:.1f})<extra>Unusual day</extra>")
    fig.update_layout(title="Daily net revenue (₹) with 7-day moving average and unusual days", bargap=0.15)
    show(fig, 380)
    a1, a2 = st.columns([3, 1])
    if odd.empty:
        a1.caption("No unusual days at this sensitivity.")
    else:
        a1.caption("◆ Unusual days (vs the median of the previous 7 days, robust z-score): " + " · ".join(
            f"{r.order_date:%d %b} {'▲' if r.direction == 'spike' else '▼'} {inr(r.revenue)} vs ≈{inr(r.expected)}"
            for r in odd.itertuples()))
    a2.select_slider("Anomaly sensitivity", options=[2.0, 2.5, 3.0, 3.5], value=2.5, key="anomaly_sens",
                     help="Robust z-score a day must exceed to be flagged. Lower = more days flagged.")
    left, right = st.columns(2)
    with left:
        monthly = a.query("monthly_summary")
        if not monthly.empty:
            monthly["label"] = pd.to_datetime(monthly["month"]).dt.strftime("%B")
            fig = px.bar(monthly, x="label", y="revenue_per_day", title="Revenue per day by month (₹)",
                         text=monthly["revenue_per_day"].map(inr), labels={"label": "", "revenue_per_day": "₹ per day"},
                         color_discrete_sequence=[BLUE])
            fig.update_traces(textposition="outside", marker_cornerradius=4, hovertemplate="%{x}: ₹%{y:,.0f} per day<extra></extra>")
            show(fig)
            st.caption("Per-day revenue is used because the months have different numbers of days in the data.")
    with right:
        wk = a.query("weekday_pattern")
        fig = px.bar(wk, x="weekday", y="avg_orders", title="Average orders by day of week",
                     labels={"weekday": "", "avg_orders": "Orders per day"}, color_discrete_sequence=[BLUE])
        fig.update_traces(marker_cornerradius=4, hovertemplate="%{x}: %{y:,.0f} orders<extra></extra>")
        show(fig)
    status = a.query("status_breakdown")
    fig = px.bar(status, x="share", y="status_group", orientation="h", title="Where order lines end up",
                 text=status["share"].map("{:.1%}".format), labels={"share": "", "status_group": ""},
                 color_discrete_sequence=[BLUE])
    fig.update_traces(textposition="outside", marker_cornerradius=4, cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>")
    fig.update_layout(xaxis_tickformat=".0%", yaxis_categoryorder="total ascending", xaxis_range=[0, status["share"].max() * 1.15])
    show(fig, 280)
    st.caption("'Shipped' = in transit or delivered by Amazon without a detailed status (Amazon-fulfilled orders report only 'Shipped').")

# ------------------------------ AI Analyst -------------------------------- #
EXAMPLE_QUESTIONS = [
    "Which 5 cities bring the most revenue?",
    "Compare the cancellation rate of Amazon and merchant orders by month",
    "Which size has the highest return rate for merchant orders?",
    "Kurta vs Set: revenue and average price by region",
    "Karnataka mein sabse zyada kaunsi category bikti hai?",
]


def render_ai_chart(res) -> None:
    df, spec = res.data, res.chart or {}
    kind, x, y = spec.get("type", "none"), spec.get("x"), spec.get("y")
    if df is None or df.empty or kind == "none" or x not in df.columns or y not in df.columns:
        return
    if not pd.api.types.is_numeric_dtype(df[y]) or len(df) < 2:
        return
    data = df.head(30)
    is_rate = any(w in y.lower() for w in ("rate", "share", "pct", "percent")) and data[y].abs().max() <= 1
    if kind == "line":
        fig = px.line(data.sort_values(x), x=x, y=y, markers=len(data) <= 40, color_discrete_sequence=[BLUE])
        fig.update_traces(line_width=2)
    elif kind == "pie" and len(data) <= 8:
        fig = px.pie(data, names=x, values=y, hole=0.55)
    else:
        fig = px.bar(data, x=x, y=y, color_discrete_sequence=[BLUE])
        fig.update_traces(marker_cornerradius=4)
    if is_rate and kind != "pie":
        fig.update_layout(yaxis_tickformat=".0%")
    fig.update_layout(title=res.title, xaxis_title=x.replace("_", " "), yaxis_title=y.replace("_", " "))
    show(fig, 340)


with tabs[1]:
    st.markdown("Ask a question about the sales data in plain English (Hindi and Hinglish work too). The AI writes "
                "the SQL, runs it on DuckDB, draws a chart and explains the result. The sidebar filters apply.")
    if llm is None:
        st.warning("AI is off because no API key is set, so questions are matched to the closest built-in analysis. "
                   "Paste a free Gemini key in the sidebar (get one at https://aistudio.google.com/apikey), "
                   "or put `GEMINI_API_KEY=...` in a `.env` file in the project folder.", icon="🔑")
    history = st.session_state.setdefault("ai_history", [])

    st.caption("Try one:")
    ex_cols = st.columns(len(EXAMPLE_QUESTIONS))
    clicked = None
    for col, q in zip(ex_cols, EXAMPLE_QUESTIONS):
        if col.button(q, key=f"ex_{q}", width="stretch"):
            clicked = q
    with st.form("ask_form", clear_on_submit=True):
        typed = st.text_input("Your question", placeholder="e.g. Which state has the highest cancellation rate?")
        c1, c2 = st.columns([1, 6])
        submitted = c1.form_submit_button("Ask ✨", type="primary")
    question = clicked or (typed if submitted else None)
    if question:
        with st.spinner("Writing SQL, running it and reading the result..."):
            history.append(ai_analyst.ask(a, llm, question, history=[h for h in history if h.ok]))
    if history and st.button("Clear conversation"):
        history.clear()
        st.rerun()

    for i, res in enumerate(reversed(history)):
        with st.container(border=True):
            st.markdown(f"**🙋 {res.question}**")
            if not res.ok:
                st.error(res.error)
                continue
            st.markdown(res.answer)
            if res.unverified_numbers:
                st.warning("Couldn't match these numbers to the query result, so double-check them in the table: "
                           + ", ".join(res.unverified_numbers), icon="⚠️")
            elif res.mode == "ai":
                st.caption("✅ Every number in this answer was found in the query result.")
            render_ai_chart(res)
            with st.expander(f"SQL and data ({len(res.data):,} rows)" + (f" · fixed after {res.attempts - 1} error" if res.attempts > 1 else "")):
                st.code(res.sql, language="sql")
                st.dataframe(res.data, width="stretch", hide_index=True)
                st.download_button("Download CSV", res.data.to_csv(index=False).encode("utf-8"),
                                   file_name="ai_query_result.csv", mime="text/csv", key=f"dl_{len(history) - i}")

# --------------------------- States & cities ------------------------------ #
with tabs[2]:
    geo = a.query("state_performance").dropna(subset=["revenue"])
    reg = a.query("region_summary")
    if not reg.empty:
        st.markdown(" · ".join(f"**{r.region}** {r.revenue_share:.0%}" for r in reg.itertuples()) + " of revenue")
    geo["lat"] = geo["state"].map(lambda s: STATE_CENTROIDS.get(s, (None, None))[0])
    geo["lon"] = geo["state"].map(lambda s: STATE_CENTROIDS.get(s, (None, None))[1])
    left, right = st.columns([3, 2])
    with left:
        fig = px.scatter_geo(geo, lat="lat", lon="lon", size="revenue", hover_name="state", size_max=48,
                             title="Net revenue by state (bubble size)", color_discrete_sequence=[BLUE],
                             custom_data=["revenue", "orders", "cancel_rate"])
        fig.update_traces(marker_line_color=SURFACE, marker_line_width=2, marker_opacity=0.85,
                          hovertemplate="<b>%{hovertext}</b><br>%{customdata[1]:,} orders · ₹%{customdata[0]:,.0f}"
                                        "<br>%{customdata[2]:.1%} cancelled<extra></extra>")
        fig.update_geos(scope="asia", center=dict(lat=22.5, lon=82), projection_scale=4.2, showcountries=True,
                        countrycolor=AXIS, showland=True, landcolor=CARD, showframe=False, showocean=False,
                        bgcolor="rgba(0,0,0,0)", showlakes=False, coastlinecolor=AXIS)
        show(fig, 560)
    with right:
        top = geo.head(15)
        fig = px.bar(top, x="revenue", y="state", orientation="h", title="Top 15 states by net revenue",
                     labels={"revenue": "₹", "state": ""}, color_discrete_sequence=[BLUE])
        fig.update_traces(marker_cornerradius=4, hovertemplate="%{y}: ₹%{x:,.0f}<extra></extra>")
        fig.update_layout(yaxis_categoryorder="total ascending")
        show(fig, 560)
    cities = a.query("city_performance").head(15)
    fig = px.bar(cities, x="city", y="revenue", title="Top 15 cities by net revenue", hover_data=["state"],
                 labels={"city": "", "revenue": "₹"}, color_discrete_sequence=[BLUE])
    fig.update_traces(marker_cornerradius=4, hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>")
    show(fig, 340)
    st.dataframe(geo.drop(columns=["lat", "lon"]), hide_index=True, width="stretch", column_config={
        "state": "State / UT", "region": "Region", "orders": st.column_config.NumberColumn("Orders", format="%d"),
        "revenue": st.column_config.NumberColumn("Net revenue (₹)", format="%.0f"),
        "revenue_share": st.column_config.ProgressColumn("Share", format="percent", min_value=0, max_value=float(geo["revenue_share"].max())),
        "avg_order_value": st.column_config.NumberColumn("AOV (₹)", format="%.0f"),
        "cancel_rate": st.column_config.NumberColumn("Cancelled", format="percent"), "cities": "Cities / towns"})

# ---------------------------- Products & sizes ---------------------------- #
with tabs[3]:
    cats = a.query("category_performance")
    left, right = st.columns(2)
    with left:
        fig = px.bar(cats, x="revenue", y="category", orientation="h", title="Net revenue by category",
                     text=cats["revenue_share"].map("{:.1%}".format), labels={"revenue": "₹", "category": ""},
                     color_discrete_sequence=[BLUE])
        fig.update_traces(textposition="outside", marker_cornerradius=4, cliponaxis=False, hovertemplate="%{y}: ₹%{x:,.0f}<extra></extra>")
        fig.update_layout(yaxis_categoryorder="total ascending", xaxis_range=[0, cats["revenue"].max() * 1.18])
        show(fig, 380)
    with right:
        size = a.query("size_performance")
        size = size[size["units"].fillna(0) > 0]
        fig = px.bar(size, x="size", y="units", title="Units sold by size", labels={"size": "", "units": "Units"},
                     category_orders={"size": SIZE_ORDER}, color_discrete_sequence=[BLUE])
        fig.update_traces(marker_cornerradius=4, hovertemplate="%{x}: %{y:,} units<extra></extra>")
        show(fig, 380)
    left, right = st.columns(2)
    with left:
        main = size[size["units"] >= 1000]
        fig = px.line(main, x="size", y="cancel_rate", markers=True, title="Cancellation rate by size (sizes with 1,000+ units)",
                      labels={"size": "", "cancel_rate": ""}, category_orders={"size": SIZE_ORDER}, color_discrete_sequence=[ORANGE])
        fig.update_traces(line_width=2, marker_size=8, hovertemplate="%{x}: %{y:.1%} cancelled<extra></extra>")
        fig.update_layout(yaxis_tickformat=".0%")
        show(fig)
        st.caption("Smaller sizes are cancelled (and returned) more often: a sign of fit problems.")
    with right:
        cs = a.query("category_size")
        grid = cs.pivot_table(index="category", columns="size", values="units", aggfunc="sum")
        grid = grid.reindex(columns=[s for s in SIZE_ORDER if s in grid.columns])
        grid = grid.loc[grid.sum(axis=1).sort_values(ascending=False).index]
        fig = px.imshow(grid, color_continuous_scale=SEQ_BLUE, aspect="auto", title="Units sold: category × size",
                        labels={"x": "", "y": "", "color": "Units"})
        fig.update_traces(xgap=2, ygap=2, hovertemplate="%{y} · %{x}: %{z:,} units<extra></extra>")
        show(fig)
    sku = a.query("sku_concentration")
    if not sku.empty:
        n80 = int((sku["cumulative_share"] < 0.8).sum()) + 1
        st.markdown(f"**{n80:,} of {len(sku):,} SKUs ({n80 / len(sku):.0%})** generate 80% of revenue.")
        fig = px.line(sku, x="rank", y="cumulative_share", title="Pareto curve: cumulative share of revenue across SKUs",
                      labels={"rank": "SKUs ranked by revenue", "cumulative_share": ""}, color_discrete_sequence=[BLUE],
                      hover_name="sku")
        fig.update_traces(line_width=2, hovertemplate="%{hovertext}<br>top %{x:,} SKUs = %{y:.1%}<extra></extra>")
        fig.add_hline(y=0.8, line_dash="dot", line_color=MUTED, annotation_text="80%", annotation_position="bottom right")
        fig.update_layout(yaxis_tickformat=".0%")
        show(fig, 320)
        st.markdown("**Top 10 SKUs**")
        st.dataframe(sku.head(10)[["rank", "sku", "category", "size", "units", "revenue"]], hide_index=True, width="stretch",
                     column_config={"revenue": st.column_config.NumberColumn("Net revenue (₹)", format="%.0f"),
                                    "units": st.column_config.NumberColumn("Units", format="%d")})

# ------------------------ Fulfilment & cancellations ---------------------- #
with tabs[4]:
    ful = a.query("fulfilment_comparison")
    cols = st.columns(len(ful))
    for col, row in zip(cols, ful.itertuples()):
        with col.container(border=True):
            st.markdown(f"#### {'📦 Amazon-fulfilled (FBA)' if row.fulfilment == 'Amazon' else '🚚 Merchant-shipped (Easy Ship)'}")
            m = st.columns(3)
            m[0].metric("Orders", f"{row.orders:,}", help=f"{row.order_share:.0%} of all orders")
            m[1].metric("Cancelled", f"{row.cancel_rate:.1%}")
            m[2].metric("Returned", f"{row.return_rate:.1%}" if pd.notna(row.return_rate) else "n/a",
                        help="Return statuses are only reported for merchant-shipped orders.")
            st.caption(f"{row.order_share:.0%} of orders · avg order {inr(row.avg_order_value)} · {row.expedited_share:.0%} Expedited shipping")
    if set(ful["fulfilment"]) >= {"Amazon", "Merchant"}:
        with st.container(border=True):
            st.markdown("#### 🧪 What if more merchant orders were fulfilled by Amazon?")
            w1, w2 = st.columns(2)
            share = w1.slider("Share of merchant orders moved to Amazon fulfilment", 0, 100, 50, 5, format="%d%%") / 100
            gap = w2.slider("How much of the cancellation gap would close", 0, 100, 50, 10, format="%d%%",
                            help="The gap is a correlation, not proof that FBA causes fewer cancellations, so a "
                                 "cautious 50% is the default.") / 100
            merchant_aov = a.run_sql("SELECT AVG(revenue) AS v FROM f_orders WHERE fulfilment = 'Merchant' AND revenue > 0")["v"].iloc[0]
            w = simulate(ful, float(merchant_aov or 0), span, share, gap)
            m = st.columns(4)
            m[0].metric("Orders moved", f"{w.orders_moved:,.0f}")
            m[1].metric("Cancellations avoided", f"{w.cancellations_avoided:,.0f}")
            m[2].metric("Revenue saved (this period)", inr(w.revenue_saved), f"≈ {inr(w.revenue_saved_per_year)} per year",
                        delta_color="off")
            m[3].metric("Overall cancellation rate", f"{w.new_cancel_rate:.1%}",
                        f"{(w.new_cancel_rate - w.old_cancel_rate) * 100:+.1f} pp", delta_color="inverse")
            st.caption(f"Saved orders are valued at the merchant average order value ({inr(merchant_aov)}). "
                       "Amazon's FBA fees and storage costs are not included: compare them with this before deciding.")
    fig = px.bar(ful, x="fulfilment", y="cancel_rate", title="Cancellation rate by fulfilment method",
                 text=ful["cancel_rate"].map("{:.1%}".format), labels={"fulfilment": "", "cancel_rate": ""},
                 color_discrete_sequence=[ORANGE])
    fig.update_traces(textposition="outside", marker_cornerradius=4, width=0.4, hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, max(0.25, ful["cancel_rate"].max() * 1.3)])
    show(fig, 320)
    daily = a.query("daily_trend")
    daily["cancel_7d"] = daily["cancel_rate"].rolling(7, min_periods=1).mean()
    fig = px.line(daily, x="order_date", y="cancel_7d", title="Cancellation rate over time (7-day average)",
                  labels={"order_date": "", "cancel_7d": ""}, color_discrete_sequence=[ORANGE])
    fig.update_traces(line_width=2, hovertemplate="%{x|%d %b}: %{y:.1%}<extra></extra>")
    fig.update_layout(yaxis_tickformat=".0%")
    show(fig, 300)

# --------------------------- Promotions & B2B ----------------------------- #
with tabs[5]:
    promo = a.query("promotion_effect")
    left, right = st.columns(2)
    with left:
        fig = px.bar(promo, x="promotion", y="avg_order_value", title="Average order value: with vs without promotion",
                     text=promo["avg_order_value"].map(inr), labels={"promotion": "", "avg_order_value": "₹"},
                     color_discrete_sequence=[BLUE])
        fig.update_traces(textposition="outside", marker_cornerradius=4, width=0.45, hovertemplate="%{x}: ₹%{y:,.0f}<extra></extra>")
        show(fig)
        st.caption("Completed orders only: cancelled orders never carry promotion IDs in this data. Non-promoted orders "
                   "are almost all Amazon-fulfilled, so this is a correlation, not proof that promotions cause bigger orders.")
    with right:
        b2b = a.query("b2b_summary")
        st.markdown("**Business (B2B) vs consumer (B2C) orders**")
        st.dataframe(b2b, hide_index=True, width="stretch", column_config={
            "segment": "Segment", "orders": st.column_config.NumberColumn("Orders", format="%d"),
            "revenue": st.column_config.NumberColumn("Net revenue (₹)", format="%.0f"),
            "revenue_share": st.column_config.NumberColumn("Share", format="percent"),
            "avg_order_value": st.column_config.NumberColumn("AOV (₹)", format="%.0f"),
            "avg_units": st.column_config.NumberColumn("Units / order", format="%.2f")})
        st.caption("B2B is under 1% of revenue: this seller is almost entirely consumer-facing.")

# -------------------------------- Insights -------------------------------- #
with tabs[6]:
    st.markdown("Findings recalculate for the current filters.")
    found = insights.build(a)
    if llm is not None:
        if st.button("✨ Write an executive summary with AI"):
            with st.spinner("Writing..."):
                try:
                    st.session_state.exec_summary = ai_analyst.executive_summary(llm, found)
                except llm_mod.LLMError as exc:
                    st.session_state.exec_summary = None
                    st.error(str(exc))
        if st.session_state.get("exec_summary"):
            with st.container(border=True):
                st.markdown("**AI executive summary** (written from the findings below)")
                st.markdown(st.session_state.exec_summary)
    for i in range(0, len(found), 2):
        cols = st.columns(2)
        for col, ins in zip(cols, found[i : i + 2]):
            with col.container(border=True):
                st.markdown(f"### {ins.metric}")
                st.markdown(f"**{ins.title}**")
                st.write(ins.finding)
                st.markdown(f"➡️ *{ins.recommendation}*")

# --------------------------- Cancellation risk ---------------------------- #
with tabs[7]:
    model = get_model(str(a.data_file))
    r = model.report
    st.markdown(
        "A machine learning model that scores each **new order's risk of being cancelled**, using only what is "
        "known when the order is placed: fulfilment, shipping speed, location, category, size, day of week and "
        "number of items. It trains on older orders and is tested on the most recent 25% "
        f"(from {r.cutoff:%d %b %Y}), the way it would be used in practice. Trained on all data, not the sidebar filters."
    )
    best = r.metrics[r.metrics["chosen"]].iloc[0]
    c = st.columns(4)
    c[0].metric("ROC-AUC (test)", f"{best['roc_auc']:.3f}", help="0.5 = random guessing, 1.0 = perfect ranking")
    c[1].metric("Riskiest 10%: cancel rate", f"{r.top10_precision:.1%}", f"vs {r.base_rate:.1%} on average", delta_color="off")
    c[2].metric("Lift in riskiest 10%", f"{r.top10_lift:.2f}×", help="How much better than checking orders at random")
    c[3].metric("Cancellations caught in top 30%", f"{r.lift_table.loc[2, 'cumulative_capture']:.0%}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Real cancellation rate by risk group** (test orders, 1 = riskiest 10%)")
        lt = r.lift_table
        fig = px.bar(lt, x="decile", y="cancel_rate", color_discrete_sequence=[BLUE])
        fig.add_hline(y=r.base_rate, line_dash="dot", line_color=MUTED, annotation_text=f"average {r.base_rate:.1%}",
                      annotation_position="top right")
        fig.update_traces(marker_cornerradius=4, hovertemplate="Group %{x}: %{y:.1%}<extra></extra>")
        fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, float(lt["cancel_rate"].max()) * 1.25], title="Cancellation rate"),
                          xaxis=dict(dtick=1, title="Risk group (1 = riskiest 10%)"))
        show(fig, 320)
    with right:
        st.markdown("**What drives the prediction** (drop in ROC-AUC when a feature is shuffled)")
        imp = r.importance[r.importance["importance"] > 0].sort_values("importance")
        fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_traces(marker_cornerradius=4, hovertemplate="%{y}: %{x:.4f}<extra></extra>")
        fig.update_layout(xaxis_title="Importance", yaxis_title="")
        show(fig, 320)

    st.markdown("**Models compared on the same test orders**")
    st.dataframe(r.metrics, width="stretch", hide_index=True, column_config={
        "model": "Model", "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
        "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
        "top10_capture": st.column_config.NumberColumn("Caught in top 10%", format="percent"),
        "top10_lift": st.column_config.NumberColumn("Lift top 10%", format="%.2f×"),
        "chosen": st.column_config.CheckboxColumn("Used")})
    st.caption(f"Train: {r.train_rows:,} orders · test: {r.test_rows:,} orders. The simpler model is kept unless the "
               "complex one is better on the test orders.")

    st.markdown("#### Score an order")
    opts = r.options
    with st.form("score_form"):
        cols = st.columns(4)
        choice = {}
        defaults = {"fulfilment": "Merchant", "service_level": "Standard", "region": "South", "state": "Karnataka",
                    "category": "Set", "size": "XS", "weekday": "Monday"}
        for i, feat in enumerate(CATEGORICAL):
            values = opts[feat]
            default = defaults.get(feat)
            choice[feat] = cols[i % 4].selectbox(LABELS[feat], values, index=values.index(default) if default in values else 0)
        choice["lines"] = cols[3].number_input(LABELS["lines"], 1, 10, 1)
        choice["is_b2b"] = int(cols[0].checkbox(LABELS["is_b2b"]))
        go_score = st.form_submit_button("Score this order", type="primary")
    if go_score:
        score = float(model.predict(pd.DataFrame([choice]))[0])
        info = model.explain_score(score)
        icon = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}[info["level"]]
        st.markdown(f"### {icon} {info['level']} risk")
        st.write(f"Riskier than **{info['riskier_than']:.0%}** of recent orders. In the test period, orders in this "
                 f"risk group were cancelled **{info['expected_cancel_rate']:.1%}** of the time "
                 f"({info['lift']:.2f}× the average of {r.base_rate:.1%}).")
        if info["level"] == "High":
            st.markdown("➡️ *Confirm stock and dispatch this order quickly; for merchant-shipped orders, consider moving "
                        "this SKU to Amazon fulfilment.*")

    with st.expander("Honest limits of this model"):
        st.markdown(
            "- Cancellations in this data are **hard to predict from order details**: the ROC-AUC is modest. The "
            "model is useful for *prioritising* checks, not for deciding about a single order.\n"
            "- Amount, quantity and promotion flags are **left out on purpose**: in this data they are filled in "
            "differently after an order is cancelled, so using them would leak the answer and fake a high score.\n"
            "- Features from the SKU's recent cancellation history were tested and added nothing, so they were left out.\n"
            "- No customer history is available (the report has no customer ID), which is usually the strongest signal."
        )

# ------------------------------ SQL explorer ------------------------------ #
with tabs[8]:
    st.markdown(
        "Every chart is driven by a SQL file in `sql/`, run on **DuckDB**. Queries read the filtered views "
        "`f_sales` (order lines) and `f_orders` (one row per order); the full data is in `fact_sales`, "
        "`fact_orders` and `raw_sales`."
    )
    name = st.selectbox("Query", QUERIES, index=QUERIES.index("state_performance"))
    st.code(a.sql(name), language="sql")
    st.dataframe(a.query(name).head(500), width="stretch", hide_index=True)
    st.markdown("**Write your own query** (read-only)")
    custom = st.text_area("SQL", "SELECT city, state, COUNT(*) AS orders, ROUND(SUM(revenue)) AS revenue_inr\n"
                                 "FROM f_orders\nGROUP BY city, state\nORDER BY revenue_inr DESC NULLS LAST\nLIMIT 10",
                          height=150)
    if st.button("▶ Run query", type="primary"):
        try:
            st.dataframe(a.run_sql(custom), width="stretch", hide_index=True)
        except Exception as exc:  # show DuckDB's message to the user
            st.error(str(exc))
