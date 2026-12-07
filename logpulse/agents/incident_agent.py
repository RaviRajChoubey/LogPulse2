"""Anomaly Analysis Agent (Incident Intelligence): turns detected anomalies into evidence-backed findings.

For every anomaly that is not benign noise it builds a *fact sheet* that contains only values produced by the
ML pipeline (metric deltas, detector names, severity score breakdown) and exact log lines fetched by id from the
store. The explanation and recommended action are written deterministically from that sheet; a language model
may then reword them (see llm_client.py), and the EvidenceVerificationAgent decides which wording is kept.

Status vocabulary (never upgraded by the language model):
  confirmed incident     High severity, at least two independent detectors AND at least one line the
                         event scorer marks as a hard failure inside the window
  detected anomaly       statistically unusual, but not enough corroboration to call it an incident
  insufficient evidence  no log lines could be attached to the window
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config, store
from ..llm_client import LLMClient
from .base import BaseAgent, LogPulseState

MAX_EVIDENCE_LINES = 5

ACTIONS = {
    "Crash / restart": "Check the restart reason (exit code, OOM killer, kernel panic) on the affected nodes and whether "
                       "the process recovered; hold deployments to this service until the cause is known.",
    "Timeout burst": "Check the downstream dependency the timeouts point to (connection pool, network path, storage) "
                     "and compare its latency for the same window.",
    "Error spike": "Open the evidence lines, group them by node and error template, and check whether one node or "
                   "rack accounts for most of them before treating it as a service-wide problem.",
    "Log volume change (possible outage)": "Confirm the service is still running and reporting; a drop in logs can "
                                           "mean an outage or a broken log shipper, a jump can mean a retry loop.",
    "New error pattern": "Read the new template and decide whether it is a new failure mode or an expected change "
                         "(for example a new release); add it to the known-pattern list if it is benign.",
    "Latency increase": "Compare the latency with CPU, memory and dependency metrics for the same window.",
    "Resource saturation (CPU + memory)": "Check for runaway processes or leaks and consider scaling out.",
    "Memory saturation": "Check for a memory leak and the time to OOM at the current growth rate.",
    "CPU saturation": "Identify the hottest process and whether load or a code change explains it.",
}
DEFAULT_ACTION = "Review the evidence lines below and the metric change before deciding whether to escalate."


def _fmt_delta(name: str, d: dict) -> str:
    def f(v: float) -> str:
        if name in ("error_rate",):
            return f"{v:.1%}"
        return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:,.0f}"
    return f"{name.replace('_', ' ')} {f(d['baseline'])} → {f(d['observed'])}"


def status_of(anomaly: dict, n_evidence: int) -> str:
    if n_evidence == 0:
        return "insufficient evidence"
    if (anomaly["severity"] == "High" and len(anomaly.get("detectors", [])) >= 2
            and anomaly.get("confirmed_alert_lines", 0) > 0):
        return "confirmed incident"
    return "detected anomaly"


def confidence_of(anomaly: dict, status: str) -> float:
    """Transparent confidence: detectors agreeing, hard-failure lines present, and the severity score."""
    if status == "insufficient evidence":
        return 0.2
    c = 0.3 + 0.1 * min(len(anomaly.get("detectors", [])), 3) + (0.2 if anomaly.get("confirmed_alert_lines", 0) else 0.0)
    c += 0.15 * min(float(anomaly.get("score", 0)), 100) / 100
    return round(min(c, 0.95), 2)


def build_fact_sheet(anomaly: dict, lines: pd.DataFrame) -> dict:
    ids = [int(i) for i in anomaly.get("evidence_log_ids", [])]
    ev = lines.set_index("log_id").reindex(ids[:MAX_EVIDENCE_LINES]).dropna(subset=["message"]).reset_index()
    status = status_of(anomaly, len(ids))
    return {
        "anomaly_id": anomaly["id"], "service": anomaly["service"], "anomaly_type": anomaly["kind"],
        "window_start": anomaly["start"].isoformat(), "window_end": anomaly["end"].isoformat(),
        "severity": anomaly["severity"], "severity_score": anomaly["score"],
        "score_breakdown": anomaly.get("score_breakdown", {}), "detectors": anomaly.get("detectors", []),
        "n_detectors": len(anomaly.get("detectors", [])),
        "metric_delta": anomaly.get("metric_delta", {}), "hard_failure_lines": int(anomaly.get("confirmed_alert_lines", 0)),
        "evidence_log_ids": ids,
        "evidence_lines": [{"log_id": int(r.log_id), "timestamp": str(r.timestamp), "level": r.level, "message": r.message}
                           for r in ev.itertuples()],
        "status": status, "confidence": confidence_of(anomaly, status),
    }


def deterministic_text(f: dict) -> tuple[str, str]:
    deltas = "; ".join(_fmt_delta(k, v) for k, v in f["metric_delta"].items() if k != "multivariate")
    start, end = f["window_start"][:16].replace("T", " "), f["window_end"][:16].replace("T", " ")
    parts = [f"{f['anomaly_type']} on {f['service']} between {start} and {end} UTC."]
    if deltas:
        parts.append(f"Measured change against the service baseline: {deltas}.")
    parts.append(f"Flagged by {len(f['detectors'])} detector(s): {', '.join(f['detectors'])}.")
    if f["hard_failure_lines"]:
        parts.append(f"{f['hard_failure_lines']} line(s) in the window are scored as hard failures by the event scorer.")
    if f["evidence_lines"]:
        e = f["evidence_lines"][0]
        parts.append(f"Example (log {e['log_id']}): \"{e['message'][:140]}\".")
    parts.append({"confirmed incident": "Status: confirmed incident (high severity, several detectors agree and failure lines are present).",
                  "detected anomaly": "Status: detected anomaly, not a confirmed incident; corroborate before escalating.",
                  "insufficient evidence": "Status: insufficient evidence; no log lines could be attached to this window."}[f["status"]])
    return " ".join(parts), ACTIONS.get(f["anomaly_type"], DEFAULT_ACTION)


class AnomalyAnalysisAgent(BaseAgent):
    name = "AnomalyAnalysisAgent"
    role = "Incident intelligence: explain each suspicious anomaly from its facts and recommend an action"

    def run(self, state: LogPulseState) -> dict:
        out_dir = Path(state["out_dir"])
        anomalies = [a for a in state.get("anomalies", []) if not a.get("is_benign_noise")]
        all_ids = sorted({int(i) for a in anomalies for i in a.get("evidence_log_ids", [])[:MAX_EVIDENCE_LINES]})
        lines = store.fetch_by_ids(all_ids, out_dir, columns=["log_id", "timestamp", "level", "message"]) if all_ids else \
            pd.DataFrame(columns=["log_id", "timestamp", "level", "message"])
        llm = LLMClient()
        insights, sheets = [], []
        for n, a in enumerate(anomalies, 1):
            facts = build_fact_sheet(a, lines)
            expl, action = deterministic_text(facts)
            draft = {"finding_id": f"F-{n:02d}", "title": f"{facts['anomaly_type']} on {facts['service']}",
                     "service": facts["service"], "severity": facts["severity"], "explanation": expl,
                     "evidence_log_ids": facts["evidence_log_ids"], "metric_delta": facts["metric_delta"],
                     "recommended_action": action, "confidence": facts["confidence"], "status": facts["status"],
                     "anomaly_id": facts["anomaly_id"], "window_start": facts["window_start"], "window_end": facts["window_end"],
                     "wording_source": "deterministic", "offline_explanation": expl, "offline_action": action}
            if llm.available and n <= config.LLM_MAX_FINDINGS:
                r = llm.reword({k: v for k, v in facts.items() if k != "evidence_log_ids"} | {"evidence_log_ids": facts["evidence_log_ids"][:10]})
                if r:
                    draft.update(explanation=r.explanation, recommended_action=r.recommended_action, wording_source=f"llm:{r.model}")
            insights.append(draft)
            sheets.append(facts)
        llm_info = {"enabled": llm.available, "model": config.LLM_MODEL if llm.available else None, "reason": llm.reason}
        notes = [f"Built fact sheets for {len(sheets)} non-benign anomalies "
                 f"({sum(s['status'] == 'confirmed incident' for s in sheets)} confirmed incidents)",
                 f"Wording: {'Claude ' + config.LLM_MODEL if llm.available else 'deterministic offline templates'}"
                 + (f" ({llm.reason})" if llm.reason else "")]
        return {"fact_sheets": sheets, "insights": insights, "llm": llm_info, "_notes": notes}
