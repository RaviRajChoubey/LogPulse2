"""Turn detector signals into anomaly episodes with evidence (time window, metrics, log snippets)."""
from __future__ import annotations

import pandas as pd

from . import config

KIND_PRIORITY = [
    ("restarts", "Crash / restart"),
    ("timeouts", "Timeout burst"),
    ("error_rate", "Error spike"),
    ("errors", "Error spike"),
    ("sat_both", "Resource saturation (CPU + memory)"),
    ("sat_mem", "Memory saturation"),
    ("sat_cpu", "CPU saturation"),
    ("logs", "Log volume change (possible outage)"),
    ("p95_latency_ms", "Latency increase"),
    ("pressure_events", "Resource pressure warnings"),
    ("slow_requests", "Slow request burst"),
    ("cpu_pct", "CPU increase"),
    ("mem_pct", "Memory increase"),
    ("warns", "Warning surge"),
    ("new_bad_patterns", "New error pattern"),
    ("multivariate", "Unusual behaviour (ML)"),
]

HARD = {"errors", "error_rate", "timeouts", "restarts", "logs"}
LEVEL_RANK = {"FATAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3, "DEBUG": 4}
METRIC_LABEL = {"errors": "errors / bucket", "error_rate": "error rate", "p95_latency_ms": "p95 latency (ms)",
                "timeouts": "timeouts / bucket", "warns": "warnings / bucket", "pressure_events": "resource-pressure logs",
                "slow_requests": "slow requests", "cpu_pct": "CPU %", "mem_pct": "memory %", "logs": "log volume",
                "restarts": "restarts / OOM", "new_bad_patterns": "new WARN/ERROR templates", "multivariate": "IsolationForest score"}


def _fmt(metric: str, v: float) -> str:
    if pd.isna(v):
        return "-"
    if metric == "error_rate":
        return f"{v:.1%}"
    return f"{v:,.0f}" if abs(v) >= 10 else f"{v:.2f}"


def build_episodes(signals: pd.DataFrame, events: pd.DataFrame, bucket_minutes: int | None = None) -> list[dict]:
    bucket_minutes = bucket_minutes or config.BUCKET_MINUTES
    if signals.empty:
        return []
    width = pd.Timedelta(minutes=bucket_minutes)
    episodes = []
    for service, s in signals.sort_values("bucket").groupby("service"):
        buckets = sorted(s["bucket"].unique())
        groups, cur = [], [buckets[0]]
        for b in buckets[1:]:
            if b - cur[-1] <= width * (config.EPISODE_GAP_BUCKETS + 1):
                cur.append(b)
            else:
                groups.append(cur); cur = [b]
        groups.append(cur)
        for g in groups:
            sg = s[s["bucket"].between(g[0], g[-1])]
            dets = set(sg["detector"])
            if dets == {"iforest"} and len(g) < 2:
                continue  # a single ML-only blip is not worth an analyst's time
            episodes.append(_episode(service, sg, g[0], g[-1] + width, events))
    episodes.sort(key=lambda e: -e["score"])
    for i, e in enumerate(episodes, 1):
        e["id"] = f"A-{i:02d}"
    return episodes


def _episode(service: str, sg: pd.DataFrame, start, end, events: pd.DataFrame) -> dict:
    metrics = set(sg["metric"])
    sat = set(sg.loc[sg["detector"] == "threshold", "metric"]) & {"cpu_pct", "mem_pct"}
    keys = metrics | ({"sat_both"} if len(sat) == 2 else {f"sat_{m[:3]}" for m in sat})
    kind = next((label for m, label in KIND_PRIORITY if m in keys), "Anomaly")
    hard = sg[sg["metric"].isin(HARD) | ((sg["detector"] == "threshold") & sg["metric"].isin(["cpu_pct", "mem_pct"]))]
    first_signal = sg["bucket"].min()
    escalated = hard["bucket"].min() if not hard.empty else None
    if hard.empty:
        trend_m = sg.loc[sg["detector"] == "trend", "metric"]
        kind = f"Early warning: {METRIC_LABEL.get(trend_m.iloc[0], trend_m.iloc[0])} creeping up" if not trend_m.empty else kind

    # metric evidence: strongest signal per metric
    ev_rows, metric_delta = [], {}
    for metric, m in sg.groupby("metric"):
        stat = m[m["detector"] != "threshold"]
        top = (stat if not stat.empty else m).sort_values("score").iloc[-1]
        base, obs = top["baseline"], float(m["value"].max())
        metric_delta[metric] = {"baseline": None if pd.isna(base) else round(float(base), 4), "observed": round(obs, 4),
                                "delta": None if pd.isna(base) else round(obs - float(base), 4)}
        ev_rows.append({"metric": METRIC_LABEL.get(metric, metric), "baseline": _fmt(metric, top["baseline"]),
                        "observed": _fmt(metric, m["value"].max()), "detectors": ", ".join(sorted(set(m["detector"]))),
                        "max_score": round(float(m["score"].max()), 1), "note": top["note"]})
    ev_rows.sort(key=lambda r: -r["max_score"])

    # log evidence
    win = events[(events["service"] == service) & (events["timestamp"] >= start) & (events["timestamp"] < end) & (~events["is_noise"])]
    bad = win[(win["level"].isin(["WARN", "ERROR", "FATAL"])) | (win["tags"] != "")]
    bad = bad.assign(rank=bad["level"].map(LEVEL_RANK), code=bad["error_code"].fillna(""),
                     line=bad["timestamp"].dt.strftime("%m-%d %H:%M:%S") + " " + bad["level"] + " " + service + ": "
                     + bad["message"].str.slice(0, 220)
                     + bad["resource"].astype(object).map(lambda r: f"  [{r}]" if isinstance(r, str) and r.startswith("/") else "").astype(str)
                     + bad["status_code"].astype(object).map(lambda c: f" status={int(c)}" if pd.notna(c) else "").astype(str))
    tmpl = (bad.groupby(["template_id", "template_str", "level", "code"])
               .agg(count=("raw_message", "size"), rank=("rank", "min"), sample=("line", "first"), raw=("raw_message", "first"))
               .reset_index().sort_values(["rank", "count"], ascending=[True, False]))
    first_id = bad.groupby(["template_id", "level", "code"])["log_id"].min()
    snippets = [{"level": r["level"], "count": int(r["count"]), "template": r["template_str"], "error_code": r["code"],
                 "sample": r["sample"], "raw": r["raw"][:600],
                 "log_id": int(first_id.get((r["template_id"], r["level"], r["code"]), -1))}
                for _, r in tmpl.head(6).iterrows()]
    codes = bad["error_code"].dropna().value_counts().head(5).to_dict()

    n_det = sg["detector"].nunique()
    n_buckets = sg["bucket"].nunique()
    # Severity score = sum of six named parts (capped at 100) so every score can be explained.
    breakdown = {
        "independent_detectors": 12 * n_det,                       # how many different detectors agree
        "metrics_affected": 5 * len(metrics),                       # how many metrics moved
        "signal_strength": round(min(sg["score"].max(), 20) / 2, 1),  # strongest z-score / signal, capped
        "hard_failure_signal": 15 if escalated is not None and (n_det >= 2 or n_buckets >= 2) else 0,
        "persistence": min(n_buckets, 6) * 2,                       # how many windows in a row
        "warn_error_volume": round(min(len(bad) / 10, 10), 1),      # supporting WARN/ERROR lines
    }
    score = min(100.0, sum(breakdown.values()))
    sev = severity_band(score)
    lead = None
    if escalated is not None and escalated > first_signal:
        lead = int((escalated - first_signal).total_seconds() // 60)
    return {
        "service": service, "kind": kind, "severity": sev, "score": round(score, 1),
        "start": start, "end": end, "duration_min": int((end - start).total_seconds() // 60),
        "first_signal_at": first_signal, "escalated_at": escalated, "early_warning_lead_min": lead,
        "is_early_warning_only": escalated is None,
        "detectors": sorted(set(sg["detector"])), "metrics": sorted(metrics),
        "metric_evidence": ev_rows, "log_evidence": snippets, "error_codes": {str(k): int(v) for k, v in codes.items()},
        "n_warn_error_logs": int(len(bad)),
        "metric_delta": metric_delta, "score_breakdown": breakdown,
        "evidence_log_ids": [int(i) for i in bad.sort_values(["rank", "timestamp"])["log_id"].head(50)],
        "summary": _summary(service, kind, start, end, ev_rows, codes, lead),
    }


def _summary(service, kind, start, end, ev_rows, codes, lead) -> str:
    parts = [f"{kind} on {service} between {start:%b %d %H:%M} and {end:%H:%M} UTC."]
    if ev_rows:
        parts.append("Evidence: " + "; ".join(f"{r['metric']} {r['baseline']} → {r['observed']}" for r in ev_rows[:3]) + ".")
    if codes:
        parts.append("Top error codes: " + ", ".join(f"{k} ×{v}" for k, v in list(codes.items())[:3]) + ".")
    if lead:
        parts.append(f"First warning signal came {lead} min before errors/failures started.")
    return " ".join(parts)


def episodes_frame(episodes: list[dict]) -> pd.DataFrame:
    cols = ["id", "service", "kind", "severity", "score", "start", "end", "duration_min", "first_signal_at", "escalated_at",
            "early_warning_lead_min", "is_early_warning_only", "n_warn_error_logs", "confirmed_alert_lines",
            "is_benign_noise", "summary"]
    df = pd.DataFrame([{c: e.get(c) for c in cols} for e in episodes], columns=cols)
    if not df.empty:
        df["detectors"] = [", ".join(e["detectors"]) for e in episodes]
        df["error_codes"] = [", ".join(f"{k}×{v}" for k, v in e["error_codes"].items()) for e in episodes]
    return df


def score_against_truth(episodes: list[dict], truth: list[dict], slack_min: int = 15) -> pd.DataFrame:
    """Checks each injected incident: was it detected, by which anomaly, and how early."""
    rows = []
    for inc in truth:
        pre, st, en = (pd.Timestamp(inc[k]) for k in ("precursor_start", "start", "end"))
        hits = [e for e in episodes if e["service"] in inc["services"]
                and e["start"] <= en + pd.Timedelta(minutes=slack_min) and e["end"] >= pre]
        first = min((e["first_signal_at"] for e in hits), default=None)
        rows.append({"incident": inc["id"], "title": inc["title"], "services": ", ".join(inc["services"]),
                     "incident_start": st, "detected": bool(hits),
                     "matched_anomalies": ", ".join(sorted({e["id"] for e in hits})),
                     "first_signal_at": first,
                     "lead_time_min": int((st - first).total_seconds() // 60) if first is not None else None})
    return pd.DataFrame(rows)


HIGH_FROM, MEDIUM_FROM = 65, 40   # severity bands on the 0-100 score


def severity_band(score: float) -> str:
    return "High" if score >= HIGH_FROM else "Medium" if score >= MEDIUM_FROM else "Low"


def confirm_with_event_alerts(episodes: list[dict], events: pd.DataFrame, scores: pd.DataFrame) -> list[dict]:
    """Fuse the two views: a window that contains lines the event scorer flags as alerts is boosted; a window with
    none is downgraded one severity level (it is a volume/shape change without a confirmed failure line)."""
    df = events[["log_id", "timestamp", "service", "tags"]].merge(scores[["log_id", "predicted_alert", "anomaly_score"]], on="log_id")
    alerts = df[df["predicted_alert"]]
    down = {"High": "Medium", "Medium": "Low", "Low": "Low"}
    for e in episodes:
        inwin = (df["service"] == e["service"]) & (df["timestamp"] >= e["start"]) & (df["timestamp"] < e["end"])
        hits = alerts[inwin.loc[alerts.index]].sort_values("anomaly_score", ascending=False)
        n = len(hits)
        e["confirmed_alert_lines"] = n
        e["score_breakdown"]["confirmed_alert_lines"] = min(3 * n, 30)
        hard_tags = df.loc[inwin, "tags"].str.contains("restart|oom|crash|timeout", regex=True).any()
        # benign noise: the window looks unusual statistically, but no line in it is a confirmed failure
        e["is_benign_noise"] = bool(n == 0 and not hard_tags)
        if n:
            e["score"] = round(min(100.0, e["score"] + min(3 * n, 30)), 1)
            e["severity"] = severity_band(e["score"])
            e["evidence_log_ids"] = list(dict.fromkeys([int(i) for i in hits["log_id"].head(50)] + e["evidence_log_ids"]))[:50]
        else:
            # no failure line: one band lower, and the score is capped inside that band so score and label agree
            e["severity"] = down[e["severity"]]
            cap = {"Medium": HIGH_FROM - 1, "Low": MEDIUM_FROM - 1}[e["severity"]]
            if e["score"] > cap:
                e["score_breakdown"]["no_failure_line_cap"] = round(cap - e["score"], 1)
                e["score"] = float(cap)
    episodes.sort(key=lambda e: ({"High": 0, "Medium": 1, "Low": 2}[e["severity"]], -e["score"]))
    for i, e in enumerate(episodes, 1):
        e["id"] = f"A-{i:02d}"
        e["summary"] = e["summary"].split(" Confirmed")[0] + (f" Confirmed by {e['confirmed_alert_lines']} alert line(s)." if e["confirmed_alert_lines"] else "")
    return episodes


def to_contract(episodes: list[dict]) -> list[dict]:
    """anomalies.json data contract (shared field names across all modules)."""
    out = []
    for e in episodes:
        out.append({
            "anomaly_id": e["id"], "service": e["service"],
            "window_start": e["start"].isoformat(), "window_end": e["end"].isoformat(),
            "anomaly_type": e["kind"], "is_benign_noise": bool(e.get("is_benign_noise", False)),
            "severity_score": e["score"], "severity": e["severity"], "score_breakdown": e.get("score_breakdown", {}),
            "summary": e["summary"], "evidence_log_ids": e.get("evidence_log_ids", []),
            "metric_delta": e.get("metric_delta", {}), "detectors": e["detectors"],
            "confirmed_alert_lines": e.get("confirmed_alert_lines", 0),
        })
    return out
