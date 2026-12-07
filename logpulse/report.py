"""Findings summary: findings.md for humans, findings.json as the hand-off to the correlation stage."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _co_occurring(episodes: list[dict], slack_min: int = 10) -> list[dict]:
    """Pairs of anomalies on different services that overlap in time - candidates for cross-service correlation."""
    pairs, slack = [], pd.Timedelta(minutes=slack_min)
    for i, a in enumerate(episodes):
        for b in episodes[i + 1:]:
            if a["service"] != b["service"] and a["start"] <= b["end"] + slack and b["start"] <= a["end"] + slack:
                first, second = sorted([a, b], key=lambda e: e["first_signal_at"])
                pairs.append({"first": f"{first['id']} {first['service']}", "then": f"{second['id']} {second['service']}",
                              "gap_min": int((second["first_signal_at"] - first["first_signal_at"]).total_seconds() // 60)})
    return pairs


def _iso(v):
    return v.isoformat() if isinstance(v, pd.Timestamp) else v


def _event_alert_section(events: pd.DataFrame, scores: pd.DataFrame) -> tuple[list[str], dict]:
    df = events.merge(scores[["log_id", "anomaly_score", "predicted_alert", "reasons"]], on="log_id")
    al = df[df["predicted_alert"]]
    md = [f"## 3. Alerts found line-by-line ({len(al):,} of {len(df):,} lines flagged by the event scorer)", ""]
    if al.empty:
        return md + ["- none", ""], {}
    pat = (al.groupby(["service", "template_str"]).agg(lines=("log_id", "size"), nodes=("host", "nunique"),
                                                   first=("timestamp", "min"), last=("timestamp", "max"),
                                                   max_score=("anomaly_score", "max"), why=("reasons", "first"))
           .reset_index().sort_values("lines", ascending=False))
    md += ["| component | alert pattern | lines | nodes | first → last seen | why |", "|---|---|---|---|---|---|"]
    md += [f"| {r.service} | `{str(r.template_str)[:80]}` | {r.lines} | {r.nodes} | {r.first:%Y-%m-%d} → {r.last:%Y-%m-%d} | {r.why} |"
           for r in pat.head(12).itertuples()]
    hot = {}
    if "rack" in al.columns and al["rack"].notna().any():
        hot = {"nodes": al["host"].value_counts().head(8).to_dict(), "racks": al["rack"].value_counts().head(8).to_dict(),
               "midplanes": al["midplane"].value_counts().head(8).to_dict()}
        md += ["", "**Hardware hotspots (alert lines):** racks " + ", ".join(f"{k} ×{v}" for k, v in hot["racks"].items()),
               "", "**Noisiest nodes:** " + ", ".join(f"`{k}` ×{v}" for k, v in list(hot["nodes"].items())[:5])]
    bursts = al.assign(day=al["timestamp"].dt.date).groupby(["day", "host", "template_str"]).size().sort_values(ascending=False).head(5)
    md += ["", "**Biggest alert bursts (same node, same pattern, same day):**"]
    md += [f"- {d} · `{h}` · {str(t)[:70]} – {n} lines" for (d, h, t), n in bursts.items()]
    return md + [""], {"alert_patterns": pat.head(30).astype(str).to_dict("records"), "hotspots": hot}


def _evaluation_section(ev: dict) -> list[str]:
    md = ["## 9. How good is the detection? (compared with the dataset's own alert labels)", "",
          f"{ev['n_alerts']} of {ev['n_events']:,} lines are labelled as alerts ({ev['alert_rate']:.1%}).", "",
          "| detector | precision | recall | F1 | flagged | false alarms | missed |", "|---|---|---|---|---|---|---|"]
    md += [f"| {c['detector']} | {c['precision']:.0%} | {c['recall']:.0%} | {c['f1']:.2f} | {c['flagged']} | {c['fp']} | {c['fn']} |"
           for c in ev["comparison"]]
    md += ["", "**Recall per alert category:** " + ", ".join(f"{c['category']} {c['detected']}/{c['alerts']}" for c in ev["per_category"]),
           "", f"**Window detectors:** {ev['window_level']['windows_containing_an_alert']} of {ev['window_level']['high_medium_windows']} "
           f"high/medium windows contain a labelled alert; they cover {ev['window_level']['alert_line_coverage']:.0%} of alert lines.",
           ""]
    h = ev.get("holdout") or {}
    if h:
        md += ["### Held-out evaluation (chronological split, no shuffling)", "",
               f"Development half: {h['dev_lines']:,} lines ({h['dev_alerts']} alerts) before {h['cutoff'][:16]} UTC. "
               f"Held-out half: {h['holdout_lines']:,} lines ({h['holdout_alerts']} alerts). Learned models are fitted on the "
               "development half only.", "",
               "| method | F1 full sample | precision held-out | recall held-out | F1 held-out | false-positive rate held-out | runtime ms | incidents detected (held-out) |",
               "|---|---|---|---|---|---|---|---|"]
        md += [f"| {m['detector']} | {m['full']['f1']:.2f} | {m['holdout']['precision']:.0%} | {m['holdout']['recall']:.0%} | "
               f"{m['holdout']['f1']:.2f} | {m['holdout']['fpr']:.1%} | {m['runtime_ms']} | "
               f"{m['latency_holdout']['detected']}/{m['latency_holdout']['incidents']} |" for m in h["methods"]]
        md += [""]
    w = ev.get("window_methods") or {}
    if w:
        md += ["### Window detectors compared", "",
               f"{w['scored_windows']} non-empty {w['bucket_minutes']}-min service windows ({w['positive_windows']} contain a labelled alert). "
               "Empty windows are not scored, so the false-positive rate is not inflated by idle hours.", "",
               "| method | precision | recall | F1 | false-positive rate | F1 held-out | runtime ms |", "|---|---|---|---|---|---|---|"]
        md += [f"| {m['detector']} | {m['full']['precision']:.0%} | {m['full']['recall']:.0%} | {m['full']['f1']:.2f} | "
               f"{m['full']['fpr']:.1%} | {m['holdout']['f1']:.2f} | {m['runtime_ms']} |" for m in w["methods"]]
        md += [""]
    md += [f"_Caveat: {ev['caveat']}_", ""]
    return md


def write_findings(stats: dict, baselines: pd.DataFrame, episodes: list[dict], truth: pd.DataFrame | None,
                   events: pd.DataFrame, reports_dir: Path, scores: pd.DataFrame | None = None,
                   evaluation: dict | None = None, bucket_minutes: int = 5) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    real = [e for e in episodes if e["severity"] in ("High", "Medium")]
    svc_rank = (pd.DataFrame([{"service": e["service"], "score": e["score"], "sev": e["severity"]} for e in episodes])
                .groupby("service").agg(anomalies=("score", "size"), high=("sev", lambda s: int((s == "High").sum())),
                                        risk_score=("score", "sum"))
                .sort_values("risk_score", ascending=False).reset_index()) if episodes else pd.DataFrame()
    early = [e for e in episodes if e["early_warning_lead_min"] or e["is_early_warning_only"]]
    co = _co_occurring(real)
    bad = events[events["level"].isin(["ERROR", "FATAL"])]
    top_codes = bad["error_code"].dropna().value_counts().head(10)
    top_tmpl = (events[events["level"].isin(["WARN", "ERROR", "FATAL"])].groupby(["service", "template_str"]).size()
                .sort_values(ascending=False).head(10))
    key_events = events[events["tags"] != ""].assign(tag=lambda d: d["tags"].str.split(",")).explode("tag")
    key_events = key_events.groupby(["tag"]).size().sort_values(ascending=False)

    md = ["# LogPulse – analysis findings", ""]
    md += ["## 1. Dataset explored",
           f"- **{stats.get('events_out', len(events)):,} events** from **{len(stats.get('services', []))} services**, "
           f"{stats.get('time_range', ['?', '?'])[0][:16]} → {stats.get('time_range', ['?', '?'])[1][:16]} UTC",
           f"- Files: " + ", ".join(f"`{f}` ({v.get('records', 0):,}, {'/'.join(v.get('formats', {}).keys()) or v.get('kind')})"
                                     for f, v in stats.get("files", {}).items()),
           f"- Cleaning: {stats.get('duplicates_removed', 0)} duplicates removed, {stats.get('unparsed', 0)} unparseable lines dropped, "
           f"{stats.get('continuation', 0)} stack-trace lines merged; {stats.get('n_templates', '?')} distinct log templates", ""]
    md += ["## 2. Key patterns", "**Most frequent WARN/ERROR templates**", "", "| service | template | count |", "|---|---|---|"]
    md += [f"| {s} | `{t[:90]}` | {n:,} |" for (s, t), n in top_tmpl.items()]
    md += (["", "**Top error codes:** " + ", ".join(f"`{k}` ×{v}" for k, v in top_codes.items())] if len(top_codes) else [])
    md += ["", "**Key events:** " + ", ".join(f"{k} ×{v}" for k, v in key_events.items()), ""]
    alert_md, alert_json = _event_alert_section(events, scores) if scores is not None else ([], {})
    md += alert_md
    md += [f"## 4. Baselines (per {bucket_minutes}-min window, median)", "", "| service | logs | error rate | p95 latency ms | CPU % | mem % |",
           "|---|---|---|---|---|---|"]
    for r in baselines.itertuples():
        f = lambda v, p="{:.0f}": "-" if pd.isna(v) else p.format(v)
        md.append(f"| {r.service} | {f(r.logs_median)} | {f(r.error_rate_median, '{:.2%}')} | {f(r.p95_latency_ms_median)} | "
                  f"{f(r.cpu_pct_median)} | {f(r.mem_pct_median)} |")
    md += ["", f"## 5. Top anomaly windows ({len(real)} high/medium of {len(episodes)} total)", ""]
    for e in real[:10]:
        md += [f"### {e['id']} · {e['severity']} · {e['service']} · {e['kind']}",
               f"**Window:** {e['start']:%Y-%m-%d %H:%M} → {e['end']:%H:%M} UTC ({e['duration_min']} min) · "
               f"**Detectors:** {', '.join(e['detectors'])} · **Score:** {e['score']}", "", e["summary"], ""]
        md += [f"- {r['metric']}: baseline {r['baseline']} → observed {r['observed']} ({r['detectors']})" for r in e["metric_evidence"][:4]]
        if e["log_evidence"]:
            md += ["", "```"] + [f"[{s['level']} ×{s['count']}] {s['sample'].splitlines()[0][:200]}" for s in e["log_evidence"][:3]] + ["```"]
        md.append("")
    if not svc_rank.empty:
        md += ["## 6. Affected services (ranked by total anomaly score)", "", "| service | anomalies | high | risk score |", "|---|---|---|---|"]
        md += [f"| {r.service} | {r.anomalies} | {r.high} | {r.risk_score:.0f} |" for r in svc_rank.itertuples()]
        md.append("")
    md += ["## 7. Early-warning signals (what indicated risk before failure)", ""]
    for e in early[:10]:
        lead = f"{e['early_warning_lead_min']} min before escalation" if e["early_warning_lead_min"] else "no escalation yet (watch)"
        md.append(f"- **{e['id']} {e['service']}** – first signal {e['first_signal_at']:%m-%d %H:%M} UTC, {lead}: {e['kind']}")
    md += ["", "## 8. Cross-service co-occurrence (input for correlation)", ""]
    md += [f"- {p['first']} → {p['then']} ({p['gap_min']:+d} min)" for p in co[:12]] or ["- none"]
    if truth is not None:
        md += ["", "## 9. Validation against injected incidents (synthetic data only)", "",
               "| incident | detected | anomalies | lead time before incident start |", "|---|---|---|---|"]
        md += [f"| {r.incident} {r.title} | {'✅' if r.detected else '❌'} | {r.matched_anomalies} | "
               f"{'' if pd.isna(r.lead_time_min) else str(int(r.lead_time_min)) + ' min'} |" for r in truth.itertuples()]
    if evaluation:
        md += [""] + _evaluation_section(evaluation)
    (reports_dir / "findings.md").write_text("\n".join(md), encoding="utf-8")

    handoff = {
        "dataset": {k: v for k, v in stats.items() if k != "unparsed_samples"},
        "service_baselines": baselines.to_dict("records"),
        "anomalies": [{k: (_iso(v) if not isinstance(v, (list, dict)) else v) for k, v in e.items()} for e in episodes],
        "affected_services": svc_rank.to_dict("records") if not svc_rank.empty else [],
        "co_occurring": co,
        "event_alerts": alert_json,
        "evaluation": evaluation,
        "validation": truth.assign(**{c: truth[c].astype(str) for c in ("incident_start", "first_signal_at")}).to_dict("records")
        if truth is not None else None,
    }
    (reports_dir / "findings.json").write_text(json.dumps(handoff, indent=2, default=str), encoding="utf-8")
    return {"markdown_path": str(reports_dir / "findings.md"), "json_path": str(reports_dir / "findings.json"),
            "n_anomalies": len(episodes), "n_high_medium": len(real),
            "top_services": svc_rank["service"].head(5).tolist() if not svc_rank.empty else []}
