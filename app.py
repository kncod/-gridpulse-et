"""GridPulse ET: Transformer Load & Connection Gatekeeper (demo on synthetic data).

Run:  streamlit run app.py
"""
import datetime as dt
import pathlib

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import generate_data
from estimator import PF, estimate_all, leave_one_out, validate

st.set_page_config(page_title="GridPulse ET", page_icon="⚡", layout="wide")
DATA = pathlib.Path(__file__).parent / "data"

GREEN, AMBER, RED = "#2E8B57", "#E0A100", "#C73E3A"
CONNECTION_TYPES = {  # name: (connected kW per connection, coincidence factor at peak)
    "House (single-phase)": (6.0, 0.5),
    "Apartment block (per flat)": (4.0, 0.6),
    "Small shop": (10.0, 0.7),
    "Workshop (three-phase)": (25.0, 0.6),
    "Cafe / restaurant": (18.0, 0.75),
}

st.markdown(
    """<style>
    .block-container {padding-top: 2rem; max-width: 1250px;}
    h1 {font-size: 1.9rem !important; margin-bottom: 0;}
    div[data-testid="stMetricValue"] {font-size: 1.7rem;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def load():
    if not (DATA / "transformers.csv").exists():
        generate_data.main()
    tx = pd.read_csv(DATA / "transformers.csv")
    logs = pd.read_csv(DATA / "metered_logs.csv", parse_dates=["timestamp"])
    truth = pd.read_csv(DATA / "hidden_truth_for_validation.csv")
    return tx, logs, truth


@st.cache_data
def run_model():
    tx, logs, truth = load()
    est, m = estimate_all(tx, logs)
    val = validate(est[est.source == "Estimated"], truth)
    loo = leave_one_out(tx, logs)
    return est, val, loo, m["names"]


tx, logs, truth = load()
est, val, loo, cluster_names = run_model()
margin = float(max(0.05, val.err_pct.abs().quantile(0.9) / 100))

# ---------- sidebar ----------
with st.sidebar:
    st.header("Alert thresholds")
    amber = st.slider("Watch from (% of capacity)", 60, 95, 80)
    red = st.slider("Overload risk from (% of capacity)", amber + 1, 110, 85)
    st.caption(f"Capacity = kVA x {PF} power factor. Estimates carry a +/-{margin * 100:.0f}% safety margin "
               "(90th-percentile error on the demo district).")
    st.divider()
    st.caption("Demo data is synthetic: 50 Addis Ababa transformers, 5 metered and 45 unmetered. "
               "Real EEU exports replace it in week 1 of the immersion.")

df = est.copy()
df["status"] = np.where(df.util_pct >= red, "Overload risk", np.where(df.util_pct >= amber, "Watch", "OK"))
df["color"] = df.status.map({"OK": GREEN, "Watch": AMBER, "Overload risk": RED})
df["hours_over"] = df.apply(lambda r: int((r.curve >= red / 100 * r.cap_kw).sum()), axis=1)
STATUS_SCALE = alt.Scale(domain=["OK", "Watch", "Overload risk"], range=[GREEN, AMBER, RED])

if "decisions" not in st.session_state:
    st.session_state.decisions = []

st.title("GridPulse ET")
st.caption("Know which transformers are close to burning out, and check every new connection before it is approved.")

tab1, tab2, tab3 = st.tabs(["District overview", "New-connection gatekeeper", "Alert log"])

# ---------- tab 1 ----------
with tab1:
    c = st.columns(5)
    c[0].metric("Transformers", len(df))
    c[1].metric("Metered / estimated", f"{(df.source == 'Measured').sum()} / {(df.source == 'Estimated').sum()}")
    c[2].metric("Overload risk", int((df.status == "Overload risk").sum()), help=f"At or above {red}% of capacity")
    c[3].metric("Watch", int((df.status == "Watch").sum()), help=f"{amber}% to {red}% of capacity")
    c[4].metric("Peak error on unmetered", f"{val.err_pct.abs().mean():.1f}%",
                help="Mean absolute error vs the hidden synthetic truth. Synthetic data, so treat as a "
                     "plumbing check; the real number comes from validation on EEU's metered units.")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("District map")
        st.map(df, latitude="lat", longitude="lon", color="color", size=90, zoom=11)
        st.caption("Green: OK. Amber: watch. Red: overload risk.")
    with right:
        st.subheader("Peak load by transformer")
        order = df.sort_values("util_pct", ascending=False).tx_id.tolist()
        bars = alt.Chart(df).mark_bar().encode(
            x=alt.X("tx_id:N", sort=order, axis=alt.Axis(labels=False, ticks=False, title="Transformers, highest load first")),
            y=alt.Y("util_pct:Q", title="Peak load, % of capacity"),
            color=alt.Color("status:N", scale=STATUS_SCALE, legend=alt.Legend(title=None, orient="top")),
            tooltip=["tx_id", "feeder", "kva", alt.Tooltip("util_pct:Q", format=".0f"), "source"],
        )
        rules = alt.Chart(pd.DataFrame({"y": [amber, red]})).mark_rule(strokeDash=[4, 3], color="#555").encode(y="y:Q")
        st.altair_chart((bars + rules).properties(height=330), width="stretch")

    st.subheader("All transformers")
    show = df.sort_values("util_pct", ascending=False)[
        ["tx_id", "feeder", "kva", "source", "archetype", "customers", "peak_kw", "util_pct", "hours_over", "status"]]
    st.dataframe(
        show, hide_index=True, width="stretch",
        column_config={
            "tx_id": "Transformer", "feeder": "Feeder", "kva": st.column_config.NumberColumn("kVA"),
            "source": "Load source", "archetype": "Demand profile", "customers": "Customers",
            "peak_kw": st.column_config.NumberColumn("Peak kW", format="%.0f"),
            "util_pct": st.column_config.ProgressColumn("% of capacity", min_value=0, max_value=120, format="%.0f%%"),
            "hours_over": st.column_config.NumberColumn("Hours/day over limit"),
            "status": "Status",
        },
    )

    with st.expander("How accurate is the estimate?"):
        a, b = st.columns(2)
        with a:
            st.markdown("**45 unmetered units vs hidden synthetic truth**")
            st.write(f"Mean absolute error {val.err_pct.abs().mean():.1f}%, 90th percentile {val.err_pct.abs().quantile(.9):.1f}%, "
                     f"bias {val.err_pct.mean():+.1f}%.")
            sc = alt.Chart(val).mark_circle(size=60, opacity=0.7).encode(
                x=alt.X("true_peak_kw:Q", title="True peak kW"), y=alt.Y("peak_kw:Q", title="Estimated peak kW"),
                tooltip=["tx_id", alt.Tooltip("err_pct:Q", format="+.1f")])
            line = alt.Chart(pd.DataFrame({"v": [0, val.true_peak_kw.max()]})).mark_line(color="#777", strokeDash=[4, 3]).encode(x="v:Q", y="v:Q")
            st.altair_chart((sc + line).properties(height=260), width="stretch")
        with b:
            st.markdown("**Leave-one-out on the 5 metered units**")
            st.dataframe(loo.round(1), hide_index=True, width="stretch",
                         column_config={"tx_id": "Held-out unit", "est_peak_kw": "Estimated kW",
                                        "true_peak_kw": "Measured kW", "err_pct": "Error %"})
            st.caption("With only 5 metered units the errors are large and noisy. With EEU's ~1,000 metered units "
                       "this test becomes a meaningful accuracy benchmark.")

# ---------- tab 2 ----------
with tab2:
    st.subheader("Check a new connection request")
    labels = {r.tx_id: f"{r.tx_id}  |  {r.feeder}  |  {r.kva} kVA  |  {r.util_pct:.0f}% loaded" for r in df.itertuples()}
    pick, kind, num = st.columns([2, 1.3, 0.7])
    tx_id = pick.selectbox("Transformer serving the applicant", df.tx_id, format_func=labels.get)
    ctype = kind.selectbox("Connection type", list(CONNECTION_TYPES))
    n_new = num.number_input("Number of connections", 1, 200, 1)

    row = df[df.tx_id == tx_id].iloc[0]
    kw_each, cf = CONNECTION_TYPES[ctype]
    added = n_new * kw_each * cf
    cap = row.cap_kw
    now_pct = row.util_pct
    proj_pct = 100 * (row.peak_kw + added) / cap
    safe_pct = 100 * (row.peak_kw * (1 + margin * (row.source == "Estimated")) + added) / cap

    if proj_pct >= red:
        verdict, level = "Block", "error"
        why = f"Projected peak load is {proj_pct:.0f}% of capacity, above the {red}% limit."
    elif proj_pct >= amber or safe_pct >= red:
        verdict, level = "Hold for engineer review", "warning"
        why = (f"Projected peak load is {proj_pct:.0f}% of capacity"
               + (f", and up to {safe_pct:.0f}% once the estimate's safety margin is included." if safe_pct >= red else "."))
    else:
        verdict, level = "Approve", "success"
        why = f"Projected peak load is {proj_pct:.0f}% of capacity, with room to spare."
    getattr(st, level)(f"**{verdict}.** {why}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Load now", f"{now_pct:.0f}%", help=f"{row.source} peak of {row.peak_kw:.0f} kW")
    m2.metric("Added at peak", f"{added:.1f} kW")
    m3.metric("Load after connection", f"{proj_pct:.0f}%", delta=f"{proj_pct - now_pct:+.1f} pts", delta_color="inverse")
    m4.metric("Headroom left", f"{max(0, red / 100 * cap - row.peak_kw - added):.0f} kW", help=f"Until {red}% of capacity")

    hours = np.arange(24)
    curve_df = pd.concat([
        pd.DataFrame({"hour": hours, "kW": row.curve, "series": "Today"}),
        pd.DataFrame({"hour": hours, "kW": row.curve + added * (row.curve / row.curve.max()) ** 0.5, "series": "With new connection"}),
    ])
    lines = alt.Chart(curve_df).mark_line(strokeWidth=2.5).encode(
        x=alt.X("hour:Q", title="Hour of day", scale=alt.Scale(domain=[0, 23])),
        y=alt.Y("kW:Q", title="Load (kW)", scale=alt.Scale(domain=[0, max(cap * 1.15, curve_df.kW.max() * 1.05)])),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Today", "With new connection"], range=["#2B4C7E", RED]),
                        legend=alt.Legend(title=None, orient="top")))
    thr = pd.DataFrame({"kW": [cap * amber / 100, cap * red / 100, cap], "label": [f"{amber}% watch", f"{red}% limit", "100% rating"]})
    th = alt.Chart(thr).mark_rule(strokeDash=[4, 3], color="#777").encode(y="kW:Q")
    tt = alt.Chart(thr).mark_text(align="left", dx=4, dy=-6, color="#555", fontSize=11).encode(y="kW:Q", text="label:N", x=alt.value(4))
    st.altair_chart((lines + th + tt).properties(height=320), width="stretch")
    st.caption("Design-day (weekday) load. Added load is shaped to follow the unit's own daily profile, so it lands hardest at peak hours.")

    if verdict != "Approve":
        post = df.copy()
        post["after_pct"] = 100 * (post.peak_kw + added) / post.cap_kw
        d_km = np.hypot(post.lat - row.lat, (post.lon - row.lon) * 0.99) * 111
        post["km"] = d_km
        alt_df = post[(post.tx_id != tx_id) & (post.after_pct < amber)].sort_values("km").head(3)
        st.markdown("**Nearby transformers with room for this load**")
        if alt_df.empty:
            st.write("No nearby transformer can take this load. Consider a new or upgraded transformer.")
        else:
            st.dataframe(alt_df[["tx_id", "feeder", "kva", "util_pct", "after_pct", "km"]], hide_index=True, width="stretch",
                         column_config={"tx_id": "Transformer", "feeder": "Feeder", "kva": "kVA",
                                        "util_pct": st.column_config.NumberColumn("Load now %", format="%.0f"),
                                        "after_pct": st.column_config.NumberColumn("Load after %", format="%.0f"),
                                        "km": st.column_config.NumberColumn("Distance km", format="%.1f")})

    if st.button("Record decision in alert log", type="primary"):
        st.session_state.decisions.append(dict(
            time=dt.datetime.now().strftime("%d %b %H:%M"), transformer=tx_id, feeder=row.feeder,
            request=f"{n_new} x {ctype}", load_after_pct=round(proj_pct, 1), decision=verdict))
        st.toast(f"Recorded: {verdict} for {tx_id}")

# ---------- tab 3 ----------
with tab3:
    st.subheader("Pre-burnout alerts")
    al = df[df.status != "OK"].sort_values("util_pct", ascending=False).copy()
    al["severity"] = np.where(al.util_pct >= 100, "Critical", np.where(al.status == "Overload risk", "High", "Watch"))
    al["message"] = al.apply(lambda r: f"{r.tx_id} ({r.feeder}, {r.kva} kVA) peaks at {r.util_pct:.0f}% of capacity"
                             + (f"; over the limit for about {r.hours_over} h/day." if r.hours_over else "."), axis=1)
    if al.empty:
        st.success("No transformers above the watch threshold.")
    else:
        st.dataframe(al[["severity", "tx_id", "feeder", "util_pct", "hours_over", "message"]], hide_index=True,
                     width="stretch",
                     column_config={"severity": "Severity", "tx_id": "Transformer", "feeder": "Feeder",
                                    "util_pct": st.column_config.NumberColumn("% of capacity", format="%.0f"),
                                    "hours_over": "Hours/day over limit", "message": "Message"})
        top = al.iloc[0]
        st.markdown("**Telegram message preview (top alert)**")
        st.code(f"GridPulse ET alert [{top.severity}]\n{top.message}\n"
                f"Suggested action: hold new connections on this transformer and inspect load balance.", language="text")

    st.subheader("Connection decisions")
    if st.session_state.decisions:
        st.dataframe(pd.DataFrame(st.session_state.decisions)[::-1], hide_index=True, width="stretch")
    else:
        st.write("No decisions recorded yet. Check a connection in the gatekeeper tab and record it.")
