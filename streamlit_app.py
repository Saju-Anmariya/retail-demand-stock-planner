"""Streamlit dashboard: Retail Demand Forecast & Stock Planner.

Run:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import json

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stockplanner import inventory
from stockplanner.config import load_config

st.set_page_config(page_title="Retail Demand & Stock Planner", page_icon="📦", layout="wide")

CFG = load_config()
WAREHOUSE = CFG.path("warehouse")

# ---- colours (status colours always travel with an icon + text label) ----
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#9c9c9c"
RISK_STYLE = {
    "Critical - runs out before resupply": ("🔴", "#dc3c3d"),
    "High - reorder now": ("🟠", "#f18a59"),
    "Medium - reorder at next review": ("🟡", "#fbb315"),
    "OK": ("🟢", "#0aac23"),
    "Overstock": ("🔵", VIOLET),
}


SHORT = {
    "Critical - runs out before resupply": "Critical",
    "High - reorder now": "Reorder now",
    "Medium - reorder at next review": "Next review",
    "OK": "OK",
    "Overstock": "Overstock",
}


def risk_label(level: str, short: bool = False) -> str:
    return f"{RISK_STYLE[level][0]} {SHORT[level] if short else level}"


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=80, b=10),
        font=dict(color=INK, size=13), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        title=dict(y=0.97, yanchor="top"),
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, tickfont_color=INK_2)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, tickfont_color=INK_2, zeroline=False)
    return fig


# ---------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_tables(mtime: float) -> dict[str, pd.DataFrame]:
    """Load everything the dashboard needs. `mtime` busts the cache after a re-run."""
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    try:
        q = lambda sql: con.execute(sql).df()  # noqa: E731
        t = {
            "plan": q("SELECT * FROM inventory_plan"),
            "forecast": q("SELECT * FROM forecast"),
            "products": q("SELECT * FROM products"),
            "plan_inputs": q("SELECT * FROM plan_inputs"),
            "metrics": q("SELECT * FROM metrics"),
            "metrics_by_category": q("SELECT * FROM metrics_by_category"),
            "importance": q("SELECT * FROM feature_importance"),
            "quality": q("SELECT * FROM data_quality"),
            "weekly": q("SELECT * FROM v_weekly_forecast"),
            "backtest_daily": q(
                "SELECT date, SUM(actual) AS actual, SUM(forecast) AS forecast, "
                "SUM(moving_avg_28) AS moving_avg_28 FROM backtest GROUP BY date ORDER BY date"),
            "info": q("SELECT json FROM run_info"),
        }
    finally:
        con.close()
    t["info"] = json.loads(t["info"]["json"].iloc[0])
    return t


@st.cache_data(show_spinner=False)
def load_history(mtime: float, series_id: str, days: int = 120) -> pd.DataFrame:
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    try:
        return con.execute(
            "SELECT date, sales, sell_price, probable_stockout FROM sales "
            "WHERE series_id = $s AND d_num > (SELECT MAX(d_num) FROM sales) - $n ORDER BY date",
            {"s": series_id, "n": days},
        ).df()
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def load_backtest(mtime: float, series_id: str) -> pd.DataFrame:
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    try:
        return con.execute(
            "SELECT date, actual, forecast FROM backtest WHERE series_id = $s ORDER BY date",
            {"s": series_id},
        ).df()
    finally:
        con.close()


# ---------------------------------------------------------------------
# first run: no warehouse yet
# ---------------------------------------------------------------------
if not WAREHOUSE.exists():
    st.title("📦 Retail Demand Forecast & Stock Planner")
    st.warning("No results yet. Download the Walmart data and run the pipeline first:")
    st.code("bash scripts/download_m5.sh        # or put m5-forecasting-accuracy.zip into data/raw/\n"
            "python -m stockplanner.pipeline     # clean -> forecast -> stock plan (~2-5 min)\n"
            "streamlit run streamlit_app.py      # then reload this page", language="bash")
    st.stop()

T = load_tables(WAREHOUSE.stat().st_mtime)
INFO = T["info"]
MTIME = WAREHOUSE.stat().st_mtime

# ---------------------------------------------------------------------
# sidebar: filters + what-if
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("🔎 Filters")
    plan_all = T["plan"]
    stores = st.multiselect("Store", sorted(plan_all["store_id"].unique()), placeholder="All stores")
    cats = st.multiselect("Category", sorted(plan_all["cat_id"].unique()), placeholder="All categories")
    dept_pool = plan_all[plan_all["cat_id"].isin(cats)] if cats else plan_all
    depts = st.multiselect("Department", sorted(dept_pool["dept_id"].unique()), placeholder="All departments")
    abcs = st.multiselect("ABC class", ["A", "B", "C"], placeholder="A, B and C",
                          help="A = products making 80% of store revenue, B = next 15%, C = the rest")

    st.header("🎛️ What-if planning")
    st.caption("Change the policy and the whole plan is recalculated instantly.")
    default_sl = CFG.inventory["service_level_by_abc"]
    sl = {
        k: st.slider(f"Service level – class {k}", 0.80, 0.995, float(default_sl[k]), 0.005,
                     format="%.3f", key=f"sl_{k}")
        for k in ("A", "B", "C")
    }
    default_lt = CFG.inventory["lead_time_days_by_category"]
    lt = {
        c: st.number_input(f"Lead time {c} (days)", 1, 28, int(default_lt[c]), key=f"lt_{c}")
        for c in sorted(plan_all["cat_id"].unique())
    }
    st.divider()
    st.caption(
        f"**Data:** {INFO['data_source']}  \n**Stock levels:** {INFO['stock_source']}  \n"
        f"**Stores:** {', '.join(INFO['stores'])}  \n**Last sales day:** {INFO['last_sales_date']}  \n"
        f"**Pipeline run:** {INFO['run_at_utc']} UTC"
    )

# recompute the plan only if a policy changed
policy_changed = sl != {k: float(v) for k, v in default_sl.items()} or lt != {
    c: int(default_lt[c]) for c in lt
}
if policy_changed:
    pi = T["plan_inputs"].set_index("series_id")
    plan = inventory.build_plan(
        T["forecast"], T["products"], pi["on_hand"], pi["sigma"], pi["abc"], CFG.inventory,
        service_levels=sl, lead_times={**default_lt, **lt},
        days_without_sales=pi["days_without_sales"] if "days_without_sales" in pi else None,
    )
else:
    plan = plan_all.copy()


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if stores:
        m &= df["store_id"].isin(stores)
    if cats:
        m &= df["cat_id"].isin(cats)
    if depts:
        m &= df["dept_id"].isin(depts)
    if abcs and "abc" in df:
        m &= df["abc"].isin(abcs)
    return df[m]


view = apply_filters(plan)
at_risk = view[view["risk_level"].isin(inventory.AT_RISK)]

# ---------------------------------------------------------------------
# header + KPIs
# ---------------------------------------------------------------------
st.title("📦 Retail Demand Forecast & Stock Planner")
st.markdown(
    f"Forecast for the next **{INFO['horizon_days']} days** "
    f"({INFO['forecast_start']} onward) and the stock actions it implies."
    + ("  ⚙️ *What-if policy active.*" if policy_changed else "")
)
if INFO["data_source"].startswith("synthetic"):
    st.error("These results come from synthetic TEST data, not Walmart data. Run "
             "`python -m stockplanner.pipeline` on the Kaggle M5 files.", icon="⚠️")

m = T["metrics"].set_index("model")
lgbm_wape = m.loc["LightGBM (this project)", "Monthly_WAPE_%"]
best_base = m.drop(index="LightGBM (this project)")["Monthly_WAPE_%"].min()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Products tracked", f"{len(view):,}")
k2.metric("At risk of running out", f"{len(at_risk):,}  ({100 * len(at_risk) / max(len(view), 1):.0f}%)",
          help="Critical + reorder-now products, and their share of all products shown")
k3.metric("Revenue at risk (before resupply)", f"${view['revenue_at_risk'].sum():,.0f}")
k4.metric("Forecast units, next 28 days", f"{view['forecast_next_28d'].sum():,.0f}")
k5.metric("Monthly forecast error (WAPE)", f"{lgbm_wape:.1f}%",
          f"{lgbm_wape - best_base:+.1f} pts vs best baseline", delta_color="inverse")

tab_risk, tab_item, tab_health, tab_acc, tab_method = st.tabs(
    ["🚨 At-risk products", "🔍 Product drill-down", "📊 Stock health", "🎯 Forecast accuracy", "📖 Method & data"]
)

# ---------------------------------------------------------------------
# tab 1: products at risk of running out
# ---------------------------------------------------------------------
with tab_risk:
    st.subheader("Products at risk of running out")
    st.caption("🔴 **Critical**: stock will run out before a new delivery can arrive, even if "
               "ordered today.  🟠 **High**: stock is at or below the reorder point – order now.")

    counts = view["risk_level"].value_counts().reindex(inventory.RISK_ORDER, fill_value=0)
    cols = st.columns(len(counts))
    for col, (level, n) in zip(cols, counts.items()):
        col.metric(risk_label(level, short=True), int(n), help=level)

    show = at_risk.copy()
    show["Risk"] = show["risk_level"].map(risk_label)
    show["Check"] = (show["check_supply"].map({True: "⚠️ check supply", False: ""})
                     if "check_supply" in show else "")
    table = show[[
        "Risk", "Check", "item_id", "store_id", "dept_id", "abc", "on_hand", "reorder_point",
        "safety_stock", "suggested_order_qty", "days_of_cover", "stockout_date",
        "stockout_risk_%", "revenue_at_risk", "forecast_next_28d",
    ]]
    st.dataframe(
        table, hide_index=True, width="stretch", height=480,
        column_config={
            "Check": st.column_config.TextColumn(
                "Check", width="medium", help="No sales for 8+ weeks: confirm with the supplier it is a stock-out, not a delisting"),
            "item_id": "Product", "store_id": "Store", "dept_id": "Department", "abc": "ABC",
            "on_hand": st.column_config.NumberColumn("On hand", format="%d"),
            "reorder_point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
            "safety_stock": st.column_config.NumberColumn("Safety stock", format="%.0f"),
            "suggested_order_qty": st.column_config.NumberColumn("Order now (units)", format="%d"),
            "days_of_cover": st.column_config.NumberColumn("Days of cover", format="%.1f"),
            "stockout_date": st.column_config.DateColumn("Projected stock-out"),
            "stockout_risk_%": st.column_config.ProgressColumn(
                "Stock-out risk", format="%.0f%%", min_value=0, max_value=100,
                help="Probability of running out before an order placed today arrives"),
            "revenue_at_risk": st.column_config.NumberColumn("Revenue at risk", format="$%.0f"),
            "forecast_next_28d": st.column_config.NumberColumn("Forecast 28d", format="%.0f"),
        },
    )
    st.download_button(
        "⬇️ Download the order list (CSV)",
        show.drop(columns=["Risk", "Check"]).to_csv(index=False).encode(),
        file_name="products_at_risk.csv", mime="text/csv",
    )

# ---------------------------------------------------------------------
# tab 2: product drill-down
# ---------------------------------------------------------------------
with tab_item:
    risky_ids = at_risk["series_id"].tolist()
    options = risky_ids + [s for s in view["series_id"] if s not in set(risky_ids)]
    if not options:
        st.info("No products match the filters.")
    else:
        sid = st.selectbox("Product × store (at-risk products listed first)", options)
        row = plan.set_index("series_id").loc[sid]
        st.markdown(f"### {risk_label(row['risk_level'])}")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("On hand", f"{row['on_hand']:,.0f}")
        c2.metric("Reorder point", f"{row['reorder_point']:,.0f}")
        c3.metric("Safety stock", f"{row['safety_stock']:,.0f}")
        c4.metric("Lead time", f"{row['lead_time_days']:.0f} days")
        c5.metric("Suggested order", f"{row['suggested_order_qty']:,} units")

        if row.get("check_supply", False):
            chk = INFO.get("no_sales_check", {})
            evidence = (f"In the back-test, {chk['sold_again']} of {chk['quiet_products']} products with "
                        f"{chk['days']}+ days without sales sold again within a month (long stock-outs), "
                        "so the forecast is kept. " if chk.get("quiet_products") else "")
            st.warning(
                f"**Check supply first: no sales for {int(row['days_without_sales'])} days.** {evidence}"
                "Confirm with the supplier / category manager that the product is not delisted before ordering.",
                icon="⚠️")
        if row["suggested_order_qty"] > 0:
            st.success(
                f"**Action:** order **{row['suggested_order_qty']:,} units** of {row['item_id']} for "
                f"{row['store_id']} today. It arrives in ~{row['lead_time_days']:.0f} days. Together with the "
                f"{row['on_hand']:,.0f} units on hand it covers the expected demand until the next order can "
                f"arrive ({row['lead_time_days']:.0f}-day lead time + {row['review_days']}-day review period) "
                f"plus {row['safety_stock']:,.0f} units of safety stock "
                f"({row['service_level']:.1%} service level, class {row['abc']}).",
                icon="✅",
            )

        hist = load_history(MTIME, sid)
        fc = T["forecast"][T["forecast"]["series_id"] == sid].sort_values("date")
        bt = load_backtest(MTIME, sid)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["date"], y=hist["sales"], name="Actual sales",
                                 line=dict(color=BLUE, width=2)))
        if len(bt):
            fig.add_trace(go.Scatter(x=bt["date"], y=bt["forecast"], name="Back-test forecast",
                                     line=dict(color=GREY, width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], name="Forecast (next 28 days)",
                                 line=dict(color=ORANGE, width=2)))
        fig.add_vline(x=pd.Timestamp(INFO["forecast_start"]), line=dict(color=INK_2, width=1, dash="dash"))
        fig.update_layout(title="Daily demand: history, back-test and forecast", hovermode="x unified",
                          yaxis_title="Units per day")
        st.plotly_chart(style_fig(fig), width="stretch")

        # day-by-day shelf simulation; unmet demand is lost (shelves can't go negative)
        start = pd.Timestamp(INFO["forecast_start"]) - pd.Timedelta(days=1)
        arrival = start + pd.Timedelta(days=float(row["lead_time_days"]))

        def simulate(order_qty: int) -> pd.DataFrame:
            stock, rows_ = float(row["on_hand"]), [(start, float(row["on_hand"]))]
            for d_, demand in zip(fc["date"], fc["forecast"]):
                if order_qty and d_ == arrival:
                    stock += order_qty
                stock = max(0.0, stock - demand)
                rows_.append((d_, stock))
            return pd.DataFrame(rows_, columns=["date", "stock"])

        proj = simulate(0)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=proj["date"], y=proj["stock"], name="Projected stock (no new order)",
                                  line=dict(color=BLUE, width=2), fill="tozeroy",
                                  fillcolor="rgba(37,125,224,0.10)"))
        fig2.add_hline(y=row["reorder_point"], line=dict(color=RISK_STYLE["High - reorder now"][1], width=2, dash="dash"),
                       annotation_text=f"Reorder point {row['reorder_point']:.0f}", annotation_position="top right")
        fig2.add_hline(y=row["safety_stock"], line=dict(color=INK_2, width=1, dash="dot"),
                       annotation_text=f"Safety stock {row['safety_stock']:.0f}", annotation_position="bottom right")
        if row["suggested_order_qty"] > 0:
            with_order = simulate(int(row["suggested_order_qty"]))
            fig2.add_trace(go.Scatter(x=with_order["date"], y=with_order["stock"],
                                      name=f"With suggested order ({row['suggested_order_qty']:,} units)",
                                      line=dict(color=ORANGE, width=2, shape="hv")))
        fig2.add_vline(x=arrival, line=dict(color=INK_2, width=1, dash="dash"))
        fig2.add_annotation(x=arrival, y=0.02, yref="paper", text=" Order placed today arrives",
                            showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=INK_2, size=12))
        if pd.notna(row["stockout_date"]):
            fig2.add_trace(go.Scatter(
                x=[row["stockout_date"]], y=[0], mode="markers+text", name="Projected stock-out",
                marker=dict(color=RISK_STYLE["Critical - runs out before resupply"][1], size=12, symbol="x"),
                text=["Stock-out"], textposition="top center"))
        fig2.update_layout(title="Projected shelf stock: do nothing vs. order now", yaxis_title="Units on hand",
                           hovermode="x unified")
        st.plotly_chart(style_fig(fig2), width="stretch")
        st.caption(f"Stock is reviewed every {row['review_days']} days, so the next order is placed at a "
                   "later review before the shelf empties again. Demand that can't be served is lost.")

        with st.expander("How these numbers were calculated"):
            st.markdown(
                f"""
| Step | Value |
|---|---|
| Average daily forecast *d* | {row['avg_daily_forecast']:.2f} units |
| Forecast error per day *σd* (from back-test) | {row['sigma_daily']:.2f} units |
| Lead time *L* ± *σL* | {row['lead_time_days']:.0f} ± {row['lead_time_std_days']:.1f} days |
| Demand during lead time *D_L* | {row['demand_lead_time']:.1f} units |
| Service level → *z* | {row['service_level']:.1%} → {row['z']:.2f} |
| Safety stock = z·√(L·σd² + d²·σL²) | {row['safety_stock']:.1f} units |
| Reorder point = D_L + safety stock | {row['reorder_point']:.1f} units |
| Order-up-to = demand over (L + {row['review_days']} days review) + safety stock | {row['order_up_to']:.1f} units |
| Probability of a stock-out before resupply | {row['stockout_risk_%']:.1f}% |
"""
            )

# ---------------------------------------------------------------------
# tab 3: stock health overview
# ---------------------------------------------------------------------
with tab_health:
    st.subheader("Where are the problems?")
    grp = view.groupby(["store_id", "cat_id", "risk_level"]).size().rename("n").reset_index()
    grp["group"] = grp["store_id"] + " · " + grp["cat_id"]
    fig3 = go.Figure()
    for level in inventory.RISK_ORDER:
        d = grp[grp["risk_level"] == level]
        fig3.add_trace(go.Bar(y=d["group"], x=d["n"], name=risk_label(level, short=True), orientation="h",
                              marker=dict(color=RISK_STYLE[level][1], line=dict(color="white", width=2))))
    order = sorted(grp["group"].unique())
    fig3.update_layout(barmode="stack", title="Products by risk level, per store and category",
                       xaxis_title="Number of products", bargap=0.35, legend_traceorder="normal",
                       yaxis=dict(categoryorder="array", categoryarray=order[::-1]))
    st.plotly_chart(style_fig(fig3, height=max(300, 45 * grp["group"].nunique() + 120)), width="stretch")

    summary = view.groupby(["store_id", "cat_id"]).agg(
        products=("series_id", "count"),
        at_risk=("risk_level", lambda s: int(s.isin(inventory.AT_RISK).sum())),
        overstock=("risk_level", lambda s: int((s == "Overstock").sum())),
        forecast_units_28d=("forecast_next_28d", "sum"),
        units_on_hand=("on_hand", "sum"),
        units_to_order=("suggested_order_qty", "sum"),
        revenue_at_risk=("revenue_at_risk", "sum"),
    ).reset_index()
    st.dataframe(summary, hide_index=True, width="stretch", column_config={
        "store_id": "Store", "cat_id": "Category", "products": "Products",
        "at_risk": "At risk", "overstock": "Overstock",
        "forecast_units_28d": st.column_config.NumberColumn("Forecast 28d", format="%.0f"),
        "units_on_hand": st.column_config.NumberColumn("On hand", format="%.0f"),
        "units_to_order": st.column_config.NumberColumn("Units to order", format="%d"),
        "revenue_at_risk": st.column_config.NumberColumn("Revenue at risk", format="$%.0f"),
    })

    st.subheader("Weekly forecast by department")
    wk = apply_filters(T["weekly"].merge(
        T["products"][["dept_id", "cat_id"]].drop_duplicates(), on="dept_id"))
    wk = wk.groupby(["week_start", "dept_id"], as_index=False)["forecast_units"].sum()
    palette = [BLUE, ORANGE, "#00b894", "#f2a600", "#ee7fac", "#008a17", VIOLET, "#ec4647"]
    fig4 = go.Figure()
    for i, dept in enumerate(sorted(wk["dept_id"].unique())):
        d = wk[wk["dept_id"] == dept]
        fig4.add_trace(go.Bar(x=d["week_start"], y=d["forecast_units"], name=dept,
                              marker_color=palette[i] if i < len(palette) else GREY))
    fig4.update_layout(barmode="group", yaxis_title="Units", xaxis_title="Week starting")
    st.plotly_chart(style_fig(fig4), width="stretch")

# ---------------------------------------------------------------------
# tab 4: forecast accuracy
# ---------------------------------------------------------------------
with tab_acc:
    st.subheader("Does the model beat the simple methods a planner would use?")
    st.caption("Back-test: the last 28 days of history were hidden from the model, forecast, and "
               "compared with what really sold. Lower error is better.")
    met = T["metrics"].copy()
    st.dataframe(met, hide_index=True, width="stretch", column_config={
        "model": "Method",
        "RMSE": st.column_config.NumberColumn("RMSE (daily)", format="%.2f"),
        "MAE": st.column_config.NumberColumn("MAE (daily)", format="%.2f"),
        "WAPE_%": st.column_config.NumberColumn("WAPE daily", format="%.1f%%"),
        "Bias_%": st.column_config.NumberColumn("Bias", format="%+.1f%%"),
        "Monthly_WAPE_%": st.column_config.NumberColumn("WAPE monthly (product)", format="%.1f%%"),
        "Dept_daily_WAPE_%": st.column_config.NumberColumn("WAPE daily (department)", format="%.1f%%"),
        "Dept_monthly_WAPE_%": st.column_config.NumberColumn("WAPE monthly (department)", format="%.1f%%"),
    })
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(
            "- **WAPE** = total absolute error ÷ total units sold.\n"
            "- **Monthly (product)** compares each product's 28-day total – the number used for store ordering. "
            "Daily single-product sales are mostly 0s and 1s, so the daily figure is naturally high.\n"
            "- **Department** level adds products up per store and department – the view a manufacturer "
            "or distribution centre plans with. Here the model's advantage is largest.\n"
            "- **Bias** > 0 means over-forecasting (excess stock); < 0 means under-forecasting (stock-outs)."
        )
    with c2:
        fig5 = go.Figure()
        for col, label, color in [("Monthly_WAPE_%", "Per product", BLUE),
                                  ("Dept_monthly_WAPE_%", "Per department", ORANGE)]:
            fig5.add_trace(go.Bar(
                x=met[col], y=met["model"], orientation="h", name=label, marker_color=color,
                text=[f"{v:.1f}%" for v in met[col]], textposition="outside", cliponaxis=False))
        fig5.update_layout(title="Monthly forecast error (WAPE)", barmode="group", bargap=0.3,
                           yaxis=dict(autorange="reversed"),
                           xaxis=dict(title="WAPE % (lower is better)",
                                      range=[0, met["Monthly_WAPE_%"].max() * 1.3]))
        st.plotly_chart(style_fig(fig5, 380), width="stretch")

    bd = T["backtest_daily"]
    fig6 = go.Figure()
    fig6.add_trace(go.Scatter(x=bd["date"], y=bd["actual"], name="Actual", line=dict(color=BLUE, width=2)))
    fig6.add_trace(go.Scatter(x=bd["date"], y=bd["forecast"], name="LightGBM", line=dict(color=ORANGE, width=2)))
    fig6.add_trace(go.Scatter(x=bd["date"], y=bd["moving_avg_28"], name="Moving average",
                              line=dict(color=GREY, width=2, dash="dot")))
    fig6.update_layout(title="Back-test month: total units per day, all products", hovermode="x unified",
                       yaxis_title="Units")
    st.plotly_chart(style_fig(fig6), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Accuracy by category (LightGBM, daily)**")
        st.dataframe(T["metrics_by_category"], hide_index=True, width="stretch", column_config={
            "cat_id": "Category",
            "RMSE": st.column_config.NumberColumn(format="%.2f"),
            "MAE": st.column_config.NumberColumn(format="%.2f"),
            "WAPE_%": st.column_config.NumberColumn("WAPE", format="%.1f%%"),
            "Bias_%": st.column_config.NumberColumn("Bias", format="%+.1f%%"),
        })
    with c4:
        imp = T["importance"].head(12).iloc[::-1]
        fig7 = go.Figure(go.Bar(x=imp["gain_share_%"], y=imp["feature"], orientation="h",
                                marker_color=BLUE))
        fig7.update_layout(title="What drives the forecast (top features, % of gain)",
                           xaxis_title="% of total gain", showlegend=False)
        st.plotly_chart(style_fig(fig7, 380), width="stretch")

# ---------------------------------------------------------------------
# tab 5: method & data
# ---------------------------------------------------------------------
with tab_method:
    st.subheader("How it works")
    st.markdown(
        f"""
1. **Clean (DuckDB SQL)** – the wide M5 sales file (one column per day) is unpivoted to one row per
   product × store × day, joined with the calendar and weekly prices. Days before a product's first sale
   are removed, store-closed days (Christmas) and probable stock-outs (≥ 7 zero days for a product that
   normally sells ≥ 2/day) are flagged and kept out of training.
2. **Forecast (LightGBM)** – one global model across all products learns from lagged sales
   (28–364 days back), rolling averages, price changes, promotions, SNAP days, holidays and weekday.
   All demand features are lagged ≥ 28 days so the full month is predicted in one pass.
   Tweedie loss suits zero-heavy retail counts.
3. **Plan stock** – products are ABC-classified by revenue; each class gets its own service level.
   Safety stock = z·√(L·σd² + d²·σL²), covering both forecast error (measured in the back-test) and
   supplier lead-time variability. Reorder point = demand during lead time + safety stock.
4. **Flag risk** – products whose stock won't last until a new delivery arrives are **critical**;
   those at or below the reorder point should be **reordered now**. Products with no sales for
   {CFG.inventory['flag_no_sales_days']}+ days get a **⚠️ check supply** flag: usually a long stock-out,
   sometimes a delisting – a planner confirms before ordering.

**Assumptions to be aware of**
- M5 contains sales and prices but **no inventory**. Current stock is **{INFO['stock_source']}**
  (put a real `data/raw/inventory.csv` with `store_id,item_id,on_hand` to replace it).
- Lead times per category are assumptions set in `config.yaml`.
- Sales are used as a proxy for demand; lost sales during stock-outs are not observed.
"""
    )
    st.subheader("Data quality checks")
    st.dataframe(T["quality"], hide_index=True, width="stretch",
                 column_config={"check_name": "Check", "value": st.column_config.NumberColumn("Value", format="localized")})
    st.subheader("Run details")
    st.json({k: v for k, v in INFO.items() if k != "config"}, expanded=False)
