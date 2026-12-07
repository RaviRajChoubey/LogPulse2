"""LogPulse dashboard: predictive incident intelligence over structured logs.

Run:  streamlit run app.py
Every number on this page is read from the pipeline outputs (data/processed/<dataset>, reports/<dataset>);
nothing is hard-coded. Run the pipeline from the sidebar or with `python -m logpulse.pipeline`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from logpulse import config, store

st.set_page_config(page_title="LogPulse | Predictive Incident Intelligence", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- look and feel
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEVERITY = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#fbb315"}
STATUS = {"confirmed incident": "#dc3c3d", "detected anomaly": "#f18a59", "insufficient evidence": "#9c9c9c"}
LEVELS = ["DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
BENIGN, SUSPICIOUS = "#9c9c9c", "#257de0"
SECTIONS = ["System Overview", "Log Analytics", "Event Patterns", "Metrics and Trends", "Anomaly Detection",
            "Incident Intelligence", "Evidence Explorer", "Model Performance"]

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1400px;}
  h1, h2, h3 {letter-spacing: -0.01em; color: #1b2430;}
  h1 {font-size: 1.65rem; font-weight: 650;}
  .lp-sub {color: #5b6573; margin-top: -0.6rem; margin-bottom: 1.2rem; font-size: 0.95rem;}
  .lp-kpi {border: 1px solid #e3e7ed; border-radius: 8px; padding: 14px 16px; background: #ffffff; min-height: 118px;}
  .lp-kpi .lab {color: #5b6573; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em;}
  .lp-kpi .val {color: #1b2430; font-size: 1.55rem; font-weight: 650; margin-top: 2px;}
  .lp-kpi .note {color: #7a8491; font-size: 0.78rem; margin-top: 2px;}
  .lp-card {border: 1px solid #e3e7ed; border-left: 4px solid var(--accent); border-radius: 6px;
            padding: 14px 18px; margin-bottom: 12px; background: #fff;}
  .lp-card h4 {margin: 0 0 4px 0; font-size: 1.02rem; color: #1b2430;}
  .lp-meta {color: #5b6573; font-size: 0.82rem; margin-bottom: 8px;}
  .lp-badge {display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 0.74rem; font-weight: 600;
             border: 1px solid var(--accent); color: #1b2430; margin-right: 6px;}
  .lp-badge::before {content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
                     background: var(--accent); margin-right: 5px; vertical-align: middle;}
  .lp-section-note {color: #5b6573; font-size: 0.9rem; margin-bottom: 0.8rem;}
  section[data-testid="stSidebar"] {background: #f6f8fa;}
  div[data-testid="stDataFrame"] {border: 1px solid #e3e7ed; border-radius: 6px;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label: str, value: str, note: str = "", help_text: str | None = None) -> None:
    col.markdown(f"<div class='lp-kpi' title='{help_text or ''}'><div class='lab'>{label}</div>"
                 f"<div class='val'>{value}</div><div class='note'>{note}</div></div>", unsafe_allow_html=True)


def style(fig: go.Figure, h: int = 320, legend: bool = True) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=36, b=8), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color="#1b2430", size=12), showlegend=legend, hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""))
    fig.update_xaxes(showgrid=False, linecolor="#c9d0d8", title_font=dict(color="#5b6573"))
    fig.update_yaxes(gridcolor="#edf0f3", zeroline=False, title_font=dict(color="#5b6573"))
    return fig


def badge(text: str, color: str) -> str:
    return f"<span class='lp-badge' style='--accent:{color}'>{text}</span>"


def section_note(text: str) -> None:
    st.markdown(f"<div class='lp-section-note'>{text}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data access
def _plain(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if str(df[c].dtype).startswith(("string", "str", "large_string")):
            df[c] = df[c].astype(object)
        elif str(df[c].dtype).startswith("bool["):
            df[c] = df[c].astype("boolean")
    return df


def _json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


@st.cache_data(show_spinner=False)
def load(dataset: str, stamp: float) -> dict:
    d, r = config.processed_dir(dataset), config.reports_dir(dataset)
    ev = _plain(store.load(store.EVENTS, d))
    if (d / store.EVENT_SCORES).exists():
        sc = _plain(store.load(store.EVENT_SCORES, d))
        ev = ev.merge(sc[["log_id", "anomaly_score", "predicted_alert", "reasons"]], on="log_id", how="left")
    return {"events": ev, "ts": _plain(store.load(store.TIMESERIES, d)),
            "anomalies": _json(d / "anomalies.json", []), "insights": _json(r / "day1_insights.json", []),
            "findings": _json(r / "findings.json", {}), "patterns": _json(r / "patterns.json", {}),
            "state": _json(r / "run_state.json", {}),
            "malformed": _plain(store.load(store.MALFORMED, d)) if (d / store.MALFORMED).exists() else pd.DataFrame(),
            "slices": _json(config.ROOT / "data" / "slices" / dataset / "slices.json", {})}


def outputs_ready(dataset: str) -> bool:
    d, r = config.processed_dir(dataset), config.reports_dir(dataset)
    return all((d / f).exists() for f in (store.EVENTS, store.TIMESERIES, "anomalies.json")) and \
        (r / "run_state.json").exists()


def run_pipeline(dataset: str, raw_dir: Path) -> None:
    from logpulse.pipeline import run
    if dataset == "synthetic" and not any(raw_dir.glob("*.*")):
        from logpulse.generate import generate
        generate(raw_dir)
    run(dataset, raw_dir)
    st.cache_data.clear()


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### LogPulse")
    st.caption("Predictive incident intelligence")
    raw_root = config.ROOT / "data" / "raw"
    names = ([n for n in config.DATASETS if (raw_root / n).exists()] + sorted(
        p.name for p in raw_root.iterdir() if p.is_dir() and p.name not in config.DATASETS)) if raw_root.exists() \
        else list(config.DATASETS)
    dataset = st.selectbox("Dataset", names, format_func=lambda n: config.DATASETS.get(n, {}).get("title", n),
                           help="Folder under data/raw. Outputs are kept per dataset.")
    config.use(dataset)
    section = st.radio("Section", SECTIONS, label_visibility="collapsed")
    st.divider()
    raw_dir = Path(st.text_input("Raw log folder", str(config.raw_dir(dataset)),
                                 help="Any folder of supported log files can be analysed."))
    if st.button("Run analysis pipeline", type="primary", width="stretch",
                 help="Ingestion, pattern analysis, anomaly detection, incident intelligence and evidence verification."):
        try:
            with st.spinner("Running the five agents ..."):
                run_pipeline(dataset, raw_dir)
            st.success("Pipeline finished.")
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"The pipeline could not run: {exc}")

if not outputs_ready(dataset):
    st.title("LogPulse")
    st.info("This dataset has not been analysed yet. Use **Run analysis pipeline** in the sidebar "
            "(about 20 seconds for the BGL sample), or run `python -m logpulse.pipeline --dataset "
            f"{dataset}` in a terminal.")
    st.stop()

stamp = (config.reports_dir(dataset) / "run_state.json").stat().st_mtime
D = load(dataset, stamp)
events, ts, anomalies, insights = D["events"], D["ts"], D["anomalies"], D["insights"]
state, findings, patterns = D["state"], D["findings"], D["patterns"]
evaluation = findings.get("evaluation")
stats = state.get("ingest_stats", {})
services = sorted(events["service"].dropna().astype(str).unique())
SVC_COLOR = {s: SERIES[i % len(SERIES)] for i, s in enumerate(services)}
an_df = pd.DataFrame(anomalies)
if not an_df.empty:
    an_df["window_start"] = pd.to_datetime(an_df["window_start"], utc=True)
    an_df["window_end"] = pd.to_datetime(an_df["window_end"], utc=True)
    an_df["class"] = an_df["is_benign_noise"].map({True: "Benign noise", False: "Suspicious"})
suspicious = an_df[~an_df["is_benign_noise"]] if not an_df.empty else an_df
span_days = (events["timestamp"].max() - events["timestamp"].min()).days + 1
VOL_FREQ = "15min" if span_days <= 7 else "6h" if span_days <= 60 else "1D"
VOL_LABEL = {"15min": "15 minutes", "6h": "6 hours", "1D": "day"}[VOL_FREQ]

with st.sidebar:
    st.divider()
    llm = state.get("llm", {})
    st.caption(f"Orchestrator: {state.get('orchestrator', 'n/a')}  \nWindow size: {state.get('bucket_minutes')} min  \n"
               f"Explanations: {'Claude ' + str(llm.get('model')) if llm.get('enabled') else 'offline templates'}")

title = config.DATASETS.get(dataset, {}).get("title", dataset)
st.title(section)
tr = stats.get("time_range", ["", ""])
st.markdown(f"<div class='lp-sub'>{title} &middot; {str(tr[0])[:16]} to {str(tr[1])[:16]} UTC</div>", unsafe_allow_html=True)


def volume_figure(df: pd.DataFrame, color_by: str = "service") -> go.Figure:
    v = (df.set_index("timestamp").groupby([pd.Grouper(freq=VOL_FREQ), color_by]).size().unstack(fill_value=0)
         .asfreq(VOL_FREQ, fill_value=0).stack().rename("lines").reset_index())  # zero-fill so idle periods read as zero
    fig = px.line(v, x="timestamp", y="lines", color=color_by, color_discrete_map=SVC_COLOR,
                  labels={"lines": f"lines per {VOL_LABEL}", "timestamp": ""})
    fig.update_traces(line_width=2, hovertemplate="%{x}<br>%{y:,} lines<extra>%{fullData.name}</extra>")
    return fig


def hbar(df: pd.DataFrame, y: str, x: str = "count", h: int = 280) -> go.Figure:
    fig = px.bar(df, y=y, x=x, orientation="h", text=x, color_discrete_sequence=[SERIES[0]])
    fig.update_traces(marker_cornerradius=4, textposition="outside")
    return style(fig, h, False).update_layout(xaxis_title="lines", yaxis_title="", yaxis_autorange="reversed")


# ============================================================================= System Overview
if section == "System Overview":
    section_note("Headline numbers from the latest pipeline run. Hover a tile for its definition.")
    held = None
    if evaluation and evaluation.get("holdout"):
        held = next((m for m in evaluation["holdout"]["methods"] if m["detector"] == "LogPulse event scorer"), None)
    confirmed = sum(1 for i in insights if i.get("status") == "confirmed incident")
    c = st.columns(4)
    kpi(c[0], "Log lines", f"{len(events):,}", f"{len(D['malformed']):,} malformed or duplicate kept aside",
        "Parsed log records after de-duplication.")
    kpi(c[1], "Services", f"{len(services)}", ", ".join(services[:4]) + (" ..." if len(services) > 4 else ""),
        "Distinct service or component names.")
    ga = stats.get("drain_grouping_accuracy")
    kpi(c[2], "Log templates", f"{events['template_id'].nunique():,}",
        f"grouping accuracy {ga:.1%}" if ga else f"engine: {state.get('template_engine', 'n/a')}",
        "Distinct message patterns found by Drain3.")
    kpi(c[3], "Flagged events", f"{int(events['predicted_alert'].fillna(False).sum()):,}" if "predicted_alert" in events else "n/a",
        f"risk score at or above {config.EVENT_ALERT_THRESHOLD}", "Lines the event scorer marks as alerts.")
    c = st.columns(4)
    kpi(c[0], "Anomalous windows", f"{len(suspicious):,}", f"{len(an_df) - len(suspicious):,} more classed as benign noise",
        "Service time windows flagged by the window detectors and not classed as benign.")
    kpi(c[1], "Confirmed incidents", f"{confirmed}", "high severity, corroborated by failure lines",
        "See Incident Intelligence for the rule.")
    kpi(c[2], "Findings verified", f"{state.get('verification', {}).get('passed', 0)} / {len(insights)}",
        "evidence ids and numbers checked", "Findings whose evidence passed every verification rule.")
    if held:
        kpi(c[3], "Held-out F1", f"{held['holdout']['f1']:.2f}",
            f"precision {held['holdout']['precision']:.0%}, recall {held['holdout']['recall']:.0%}",
            "Event scorer on the later half of the data. See Model Performance.")
    else:
        kpi(c[3], "Held-out F1", "n/a", "dataset has no labels", "No F1 is reported without labels.")

    st.subheader("Log volume over time")
    st.plotly_chart(style(volume_figure(events), 330), width="stretch")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Agent pipeline")
        trace = pd.DataFrame([{"Agent": t["agent"], "Responsibility": t["role"], "Seconds": t["seconds"],
                               "Result": " / ".join(t["notes"][:2])} for t in state.get("trace", [])])
        st.dataframe(trace, hide_index=True, width="stretch")
    with right:
        st.subheader("Severity of anomalous windows")
        if suspicious.empty:
            st.info("No suspicious windows in this run.")
        else:
            s = suspicious["severity"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).rename("windows").reset_index()
            fig = px.bar(s, x="severity", y="windows", color="severity", color_discrete_map=SEVERITY, text="windows")
            fig.update_traces(marker_cornerradius=4, textposition="outside")
            st.plotly_chart(style(fig, 280, legend=False).update_layout(xaxis_title=""), width="stretch")

# ============================================================================= Log Analytics
elif section == "Log Analytics":
    section_note("Distribution of the structured logs by level, service and source format, and a searchable log table.")
    c1, c2, c3 = st.columns(3)
    lv = events["level"].value_counts().reindex(LEVELS).dropna().rename("count").reset_index()
    fig = px.bar(lv, x="level", y="count", text="count", color_discrete_sequence=[SERIES[0]])
    fig.update_traces(marker_cornerradius=4, textposition="outside")
    c1.markdown("**Lines by level**")
    c1.plotly_chart(style(fig, 280, False).update_layout(xaxis_title="", yaxis_title="lines"), width="stretch")
    c2.markdown("**Lines by service**")
    c2.plotly_chart(hbar(events["service"].value_counts().reset_index(), "service"), width="stretch")
    c3.markdown("**Lines by source format**")
    c3.plotly_chart(hbar(events["source_format"].value_counts().reset_index(), "source_format"), width="stretch")

    st.subheader("Error and warning lines over time")
    bad = events[events["level"].isin(["WARN", "ERROR", "FATAL"])]
    if bad.empty:
        st.info("No WARN, ERROR or FATAL lines in this dataset.")
    else:
        st.plotly_chart(style(volume_figure(bad), 300), width="stretch")

    st.subheader("Search the logs")
    f1, f2, f3 = st.columns([2, 2, 3])
    pick_svc = f1.multiselect("Service", services)
    pick_lvl = f2.multiselect("Level", [lvl for lvl in LEVELS if lvl in set(events["level"])])
    text = f3.text_input("Message contains", help="Case-insensitive substring match on the message.")
    view = events
    if pick_svc:
        view = view[view["service"].isin(pick_svc)]
    if pick_lvl:
        view = view[view["level"].isin(pick_lvl)]
    if text:
        view = view[view["message"].astype(str).str.contains(text, case=False, regex=False)]
    st.caption(f"{len(view):,} matching lines (first 1,000 shown)")
    st.dataframe(view[["log_id", "timestamp", "service", "host", "level", "template_id", "message"]].head(1000),
                 hide_index=True, width="stretch", height=380)
    with st.expander(f"Malformed or duplicate records kept aside ({len(D['malformed']):,})"):
        if D["malformed"].empty:
            st.write("None. Every line matched a known log layout.")
        else:
            st.dataframe(D["malformed"], hide_index=True, width="stretch")
    if D["slices"]:
        with st.expander("Representative slices of the raw file"):
            st.dataframe(pd.DataFrame(D["slices"]).T.rename_axis("slice").reset_index(), hide_index=True, width="stretch")
            st.caption("Created with slice_loghub.py; each slice can be analysed as its own dataset.")

# ============================================================================= Event Patterns
elif section == "Event Patterns":
    section_note("Templates are the message patterns Drain3 extracts after masking ids, numbers, addresses and paths.")
    c = st.columns(4)
    kpi(c[0], "Templates", f"{patterns.get('n_templates', events['template_id'].nunique()):,}")
    ga = patterns.get("grouping_accuracy")
    kpi(c[1], "Grouping accuracy", f"{ga:.1%}" if ga else "n/a", "against the official template list" if ga else "no reference list")
    kpi(c[2], "Rare templates", f"{len(patterns.get('rare', [])):,}", "seen at most twice (up to 25 listed)")
    kpi(c[3], "Template bursts", f"{len(patterns.get('bursts', [])):,}", "hours at 5x the usual rate or more")
    st.subheader("Most frequent templates")
    top = pd.DataFrame(patterns.get("top", []))
    if top.empty:
        st.info("No template statistics. Run the pipeline again.")
    else:
        fig = px.bar(top.head(12), x="count", y="template_id", orientation="h", text="count",
                     hover_data={"template_str": True}, color_discrete_sequence=[SERIES[0]])
        fig.update_traces(marker_cornerradius=4, textposition="outside")
        st.plotly_chart(style(fig, 380, False).update_layout(yaxis_title="", xaxis_title="lines", yaxis_autorange="reversed"),
                        width="stretch")
        st.dataframe(top.rename(columns={"error_share": "share ERROR or FATAL"}), hide_index=True, width="stretch",
                     column_config={"share ERROR or FATAL": st.column_config.NumberColumn(format="percent")})
    t1, t2 = st.tabs(["Rare and new templates", "Template bursts"])
    with t1:
        st.markdown("**Rare templates**")
        st.dataframe(pd.DataFrame(patterns.get("rare", [])), hide_index=True, width="stretch")
        st.markdown("**Templates first seen late in the period**")
        st.dataframe(pd.DataFrame(patterns.get("new", [])), hide_index=True, width="stretch")
    with t2:
        b = pd.DataFrame(patterns.get("bursts", []))
        if b.empty:
            st.info("No template appeared at five times its usual hourly rate.")
        else:
            st.dataframe(b, hide_index=True, width="stretch")

# ============================================================================= Metrics and Trends
elif section == "Metrics and Trends":
    section_note(f"Per-service metrics in {state.get('bucket_minutes')}-minute windows (metrics_timeseries.parquet). "
                 "Shaded areas are suspicious anomaly windows.")
    c1, c2 = st.columns([1, 2])
    svc = c1.selectbox("Service", services)
    metric = c2.selectbox("Metric", ["log_count", "error_count", "warn_count", "error_rate", "unique_templates",
                                     "new_template_rate"], format_func=lambda m: m.replace("_", " "))
    s = ts[ts["service"] == svc].sort_values("timestamp")
    nonempty = s[s["log_count"] > 0]
    fig = go.Figure(go.Scatter(x=nonempty["timestamp"], y=nonempty[metric],
                               mode="lines+markers" if len(nonempty) < 300 else "lines",
                               line=dict(color=SVC_COLOR.get(svc, SERIES[0]), width=2), marker=dict(size=8), name=svc,
                               hovertemplate="%{x}<br>%{y:,.3g}<extra></extra>"))
    if not suspicious.empty:
        for r in suspicious[suspicious["service"] == svc].itertuples():
            fig.add_vrect(x0=r.window_start, x1=r.window_end, fillcolor="rgba(220,60,61,0.12)", line_width=0, layer="below")
    st.plotly_chart(style(fig, 360, False).update_layout(yaxis_title=metric.replace("_", " ")), width="stretch")
    st.caption("Windows with no log lines are left out of the line so idle periods do not flatten it.")
    st.subheader("Baselines per service")
    base = pd.DataFrame(findings.get("service_baselines", []))
    if not base.empty:
        keep = [c for c in base.columns if c.startswith(("service", "total_", "logs_", "error_rate_"))]
        st.dataframe(base[keep], hide_index=True, width="stretch")
    st.subheader("Window table")
    st.dataframe(nonempty.tail(500), hide_index=True, width="stretch", height=300)

# ============================================================================= Anomaly Detection
elif section == "Anomaly Detection":
    section_note("Windows flagged by the detectors (MAD z-score, thresholds, trends, IsolationForest, new patterns). "
                 "A window with no failure lines and no restart, crash or timeout events is classed as benign noise, "
                 "so a busy period is not automatically an incident.")
    if an_df.empty:
        st.info("No anomaly windows were detected in this run.")
        st.stop()
    c = st.columns(4)
    kpi(c[0], "Windows flagged", f"{len(an_df):,}")
    kpi(c[1], "Suspicious", f"{len(suspicious):,}")
    kpi(c[2], "Benign noise", f"{int(an_df['is_benign_noise'].sum()):,}")
    kpi(c[3], "High severity", f"{int((suspicious['severity'] == 'High').sum()):,}" if not suspicious.empty else "0")
    st.subheader("Anomaly score over time")
    fig = go.Figure()
    for cls, colr in (("Suspicious", SUSPICIOUS), ("Benign noise", BENIGN)):
        d = an_df[an_df["class"] == cls]
        fig.add_trace(go.Scatter(x=d["window_start"], y=d["severity_score"], mode="markers", name=cls,
                                 marker=dict(size=10, color=colr, line=dict(color="white", width=2)),
                                 customdata=d[["anomaly_id", "service", "anomaly_type", "severity"]],
                                 hovertemplate="%{customdata[0]} %{customdata[1]}<br>%{customdata[2]}<br>"
                                               "score %{y:.0f} (%{customdata[3]})<extra></extra>"))
    from logpulse.anomalies import HIGH_FROM, MEDIUM_FROM
    for lvl, y in (("High", HIGH_FROM), ("Medium", MEDIUM_FROM)):
        fig.add_hline(y=y, line=dict(color="#c9d0d8", dash="dot", width=1), annotation_text=f"{lvl} from {y}",
                      annotation_position="top left", annotation_font_color="#5b6573")
    st.plotly_chart(style(fig, 360).update_layout(yaxis_title="severity score (0 to 100)"), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Benign compared with suspicious, by type**")
        g = an_df.groupby(["anomaly_type", "class"]).size().rename("windows").reset_index()
        fig = px.bar(g, y="anomaly_type", x="windows", color="class", orientation="h", barmode="stack",
                     color_discrete_map={"Suspicious": SUSPICIOUS, "Benign noise": BENIGN})
        fig.update_traces(marker_line_color="white", marker_line_width=2)
        st.plotly_chart(style(fig, 300).update_layout(yaxis_title=""), width="stretch")
    with c2:
        st.markdown("**Suspicious windows by service and severity**")
        if not suspicious.empty:
            g = suspicious.groupby(["service", "severity"]).size().rename("windows").reset_index()
            fig = px.bar(g, x="service", y="windows", color="severity", color_discrete_map=SEVERITY,
                         category_orders={"severity": ["High", "Medium", "Low"]})
            fig.update_traces(marker_line_color="white", marker_line_width=2)
            st.plotly_chart(style(fig, 300).update_layout(xaxis_title=""), width="stretch")
    st.subheader("Anomaly windows")
    f1, f2 = st.columns(2)
    cls = f1.multiselect("Class", ["Suspicious", "Benign noise"], default=["Suspicious"])
    sev = f2.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    view = an_df[an_df["class"].isin(cls) & an_df["severity"].isin(sev)]
    st.dataframe(view[["anomaly_id", "service", "window_start", "window_end", "anomaly_type", "severity", "severity_score",
                       "confirmed_alert_lines", "detectors", "summary"]],
                 hide_index=True, width="stretch", height=360,
                 column_config={"severity_score": st.column_config.ProgressColumn("score", min_value=0, max_value=100, format="%.0f"),
                                "confirmed_alert_lines": st.column_config.NumberColumn(
                                    "failure lines", help="Lines in the window the event scorer marks as alerts.")})
    with st.expander("How the severity score is built"):
        st.markdown("Each window's score (capped at 100) adds: 12 per independent detector, 5 per affected metric, "
                    "signal strength, 15 for a hard failure signal (errors, restarts, timeouts), persistence, "
                    "WARN/ERROR volume and a bonus for confirmed failure lines. High from 65, Medium from 40. A window with no "
                    "failure line drops one band and its score is capped inside that band. "
                    "The breakdown of every window is in anomalies.json under score_breakdown.")
        pick = st.selectbox("Show the breakdown for", view["anomaly_id"].tolist()) if not view.empty else None
        if pick:
            st.json(next(a for a in anomalies if a["anomaly_id"] == pick)["score_breakdown"])

# ============================================================================= Incident Intelligence
elif section == "Incident Intelligence":
    vinfo, llm = state.get("verification", {}), state.get("llm", {})
    section_note("Each finding is written from a fact sheet produced by the detectors and checked by the evidence "
                 "verification agent: every log id must exist, every number and timestamp must come from the facts, "
                 "and nothing is called a confirmed incident unless it is high severity, at least two detectors agree "
                 "and failure lines are present.")
    c = st.columns(4)
    kpi(c[0], "Findings", f"{len(insights)}")
    kpi(c[1], "Confirmed incidents", f"{sum(i['status'] == 'confirmed incident' for i in insights)}")
    kpi(c[2], "Passed verification", f"{vinfo.get('passed', 0)} / {vinfo.get('findings', len(insights))}")
    kpi(c[3], "Wording", "Claude" if llm.get("enabled") else "Offline", llm.get("reason") or str(llm.get("model") or ""))
    if not insights:
        st.info("No findings: every flagged window was classed as benign noise, or the pipeline has not produced insights.")
        st.stop()
    f1, f2, f3 = st.columns(3)
    stat = f1.multiselect("Status", list(STATUS), default=["confirmed incident", "detected anomaly"])
    svc = f2.multiselect("Service", sorted({i["service"] for i in insights}))
    limit = f3.number_input("Show at most", min_value=1, max_value=len(insights), value=min(15, len(insights)))
    shown = [i for i in insights if i["status"] in stat and (not svc or i["service"] in svc)][:int(limit)]
    if not shown:
        st.info("No findings match the filters.")
    for i in shown:
        color = STATUS.get(i["status"], "#9c9c9c")
        ok = i["verification"]["passed"]
        st.markdown(
            f"<div class='lp-card' style='--accent:{color}'><h4>{i['finding_id']} &middot; {i['title']}</h4>"
            f"<div class='lp-meta'>{badge(i['status'], color)}"
            f"{badge(i['severity'] + ' severity', SEVERITY.get(i['severity'], '#9c9c9c'))}"
            f"confidence {i['confidence']:.2f} &middot; {i['window_start'][:16].replace('T', ' ')} to "
            f"{i['window_end'][:16].replace('T', ' ')} UTC &middot; evidence {'verified' if ok else 'has issues'} "
            f"&middot; wording: {i['wording_source']}</div>"
            f"<div>{i['explanation']}</div><div style='margin-top:8px'><b>Recommended action.</b> {i['recommended_action']}</div>"
            f"</div>", unsafe_allow_html=True)
        with st.expander(f"Evidence for {i['finding_id']} ({len(i['evidence_log_ids'])} log ids)"):
            st.dataframe(pd.DataFrame(i["verification"]["evidence_lines"]), hide_index=True, width="stretch")
            if i["verification"]["issues"]:
                st.warning("Verification notes: " + "; ".join(i["verification"]["issues"]))
            st.caption("All evidence log ids: " + ", ".join(map(str, i["evidence_log_ids"])))

# ============================================================================= Evidence Explorer
elif section == "Evidence Explorer":
    section_note("Look up exact log lines by id, or open the evidence behind a finding. Lines are fetched from the "
                 "store, so what you see is the raw message as ingested.")
    mode = st.radio("Look up", ["Evidence for a finding", "Log ids"], horizontal=True)
    ids: list[int] = []
    if mode == "Evidence for a finding":
        if not insights:
            st.info("No findings in this run.")
        else:
            titles = {i["finding_id"]: i["title"] for i in insights}
            fid = st.selectbox("Finding", list(titles), format_func=lambda f: f"{f}  {titles[f]}")
            ids = next(i for i in insights if i["finding_id"] == fid)["evidence_log_ids"]
    else:
        raw = st.text_input("Log ids", placeholder="for example 110, 111, 112", help="Comma or space separated integers.")
        try:
            ids = [int(x) for x in raw.replace(",", " ").split()] if raw else []
        except ValueError:
            st.error("Log ids must be whole numbers separated by commas or spaces.")
    if ids:
        found = _plain(store.fetch_by_ids(ids, config.processed_dir(dataset)))
        missing = sorted(set(ids) - set(found["log_id"].astype(int)))
        if missing:
            st.warning(f"{len(missing)} id(s) do not exist in this dataset: {', '.join(map(str, missing[:20]))}")
        if not found.empty:
            if "anomaly_score" in events:
                found = found.join(events.set_index("log_id")[["anomaly_score", "reasons"]], on="log_id")
            cols = [c for c in ["log_id", "timestamp", "service", "host", "level", "template_id", "anomaly_score", "reasons",
                                "raw_message"] if c in found.columns]
            st.caption(f"{len(found)} line(s)")
            st.dataframe(found[cols], hide_index=True, width="stretch", height=420,
                         column_config={"raw_message": st.column_config.TextColumn("raw message", width="large"),
                                        "anomaly_score": st.column_config.NumberColumn("risk score", format="%.2f")})

# ============================================================================= Model Performance
elif section == "Model Performance":
    if not evaluation:
        st.info("This dataset has no label column, so precision, recall and F1 are not reported. "
                "Detection results are still available in Anomaly Detection.")
        val = findings.get("validation")
        if val:
            st.subheader("Check against the injected incidents of the synthetic dataset")
            st.dataframe(pd.DataFrame(val), hide_index=True, width="stretch")
        st.stop()
    h, w = evaluation.get("holdout", {}), evaluation.get("window_methods", {})
    section_note(f"Labels come from the dataset's own label column ({evaluation['n_alerts']} of {evaluation['n_events']:,} "
                 "lines are alerts) and are used for evaluation only. Lines are split by time: models are fitted on the "
                 "earlier half and scored on the later half.")
    st.warning(evaluation.get("caveat", ""))
    if h:
        st.subheader("Event-level detection (each log line)")
        rows = [{"method": m["detector"], "F1 full sample": m["full"]["f1"], "precision (held-out)": m["holdout"]["precision"],
                 "recall (held-out)": m["holdout"]["recall"], "F1 (held-out)": m["holdout"]["f1"],
                 "false-positive rate (held-out)": m["holdout"]["fpr"], "runtime ms": m["runtime_ms"],
                 "incidents detected (held-out)": f"{m['latency_holdout']['detected']}/{m['latency_holdout']['incidents']}",
                 "median latency s": m["latency_holdout"]["median_latency_s"]} for m in h["methods"]]
        tbl = pd.DataFrame(rows)
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                    ["F1 full sample", "precision (held-out)", "recall (held-out)", "F1 (held-out)",
                                     "false-positive rate (held-out)"]})
        st.caption(f"Development half: {h['dev_lines']:,} lines with {h['dev_alerts']} alerts. Held-out half: "
                   f"{h['holdout_lines']:,} lines with {h['holdout_alerts']} alerts, from {h['cutoff'][:16]} UTC.")
        long = tbl.melt(id_vars="method", value_vars=["F1 full sample", "F1 (held-out)"], var_name="split", value_name="F1")
        fig = px.bar(long, y="method", x="F1", color="split", barmode="group", orientation="h",
                     color_discrete_map={"F1 full sample": SERIES[0], "F1 (held-out)": SERIES[1]}, text="F1")
        fig.update_traces(marker_cornerradius=4, texttemplate="%{x:.2f}", textposition="outside")
        st.plotly_chart(style(fig, 360).update_layout(yaxis_title="", xaxis_range=[0, 1.1]), width="stretch")
    if w:
        st.subheader("Window-level detection (service time windows)")
        st.dataframe(pd.DataFrame([{"method": m["detector"], "precision": m["full"]["precision"], "recall": m["full"]["recall"],
                                    "F1": m["full"]["f1"], "false-positive rate": m["full"]["fpr"],
                                    "F1 (held-out)": m["holdout"]["f1"], "runtime ms": m["runtime_ms"]} for m in w["methods"]]),
                     hide_index=True, width="stretch")
        st.caption(f"{w['scored_windows']} non-empty {w['bucket_minutes']}-minute windows, {w['positive_windows']} of them "
                   "contain a labelled alert. Single-metric detectors use error count per window; empty windows are not scored.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Threshold sweep for the event scorer (full sample)**")
        sw = pd.DataFrame(evaluation["threshold_sweep"])
        long = sw.melt(id_vars="threshold", value_vars=["precision", "recall", "f1"], var_name="measure")
        fig = px.line(long, x="threshold", y="value", color="measure", markers=True,
                      color_discrete_map={"precision": SERIES[0], "recall": SERIES[1], "f1": SERIES[2]})
        fig.update_traces(line_width=2, marker_size=8)
        fig.add_vline(x=config.EVENT_ALERT_THRESHOLD, line=dict(color="#c9d0d8", dash="dot"))
        st.plotly_chart(style(fig, 300).update_layout(yaxis_range=[0, 1.05], yaxis_title=""), width="stretch")
    with c2:
        st.markdown("**Recall per alert category (full sample)**")
        st.dataframe(pd.DataFrame(evaluation["per_category"]), hide_index=True, width="stretch", height=300)
    e1, e2 = st.tabs(["False alarms", "Missed alerts"])
    e1.dataframe(pd.DataFrame(evaluation["false_positives"]), hide_index=True, width="stretch")
    e2.dataframe(pd.DataFrame(evaluation["false_negatives"]), hide_index=True, width="stretch")
    with st.expander("Methodology"):
        from logpulse import evaluation as ev_mod
        st.markdown((ev_mod.__doc__ or "").split("(also written into reports/<dataset>/findings.md):")[-1])
