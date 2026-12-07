"""Evidence Verification Agent: nothing reaches the dashboard unless its evidence checks out.

Checks every drafted finding against the store and its fact sheet (rules in logpulse/verification.py), restores
the deterministic wording when generated text breaks a rule, drops log ids that do not exist, and writes the
final findings to reports/<dataset>/day1_insights.json (file name kept for the hand-off contract).
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import store
from ..verification import check_text, missing_ids
from .base import BaseAgent, LogPulseState

CONTRACT = ["finding_id", "title", "service", "severity", "explanation", "evidence_log_ids", "metric_delta",
            "recommended_action", "confidence"]
INSIGHTS_FILE = "day1_insights.json"


class EvidenceVerificationAgent(BaseAgent):
    name = "EvidenceVerificationAgent"
    role = "Verify every finding: log ids exist, numbers and quotes come from the facts, no unsupported claims"

    def run(self, state: LogPulseState) -> dict:
        out_dir, reports_dir = Path(state["out_dir"]), Path(state["reports_dir"])
        insights, sheets = state.get("insights", []), state.get("fact_sheets", [])
        ids = sorted({int(i) for f in insights for i in f["evidence_log_ids"]})
        existing = set(store.fetch_by_ids(ids, out_dir, columns=["log_id"])["log_id"].astype(int)) if ids else set()
        services = set(store.load(store.EVENTS, out_dir)["service"].astype(str).unique())
        final, rejected, dropped_ids = [], 0, 0
        for f, facts in zip(insights, sheets):
            f = dict(f)
            miss = missing_ids(f["evidence_log_ids"], existing)
            if miss:
                dropped_ids += len(miss)
                f["evidence_log_ids"] = [i for i in f["evidence_log_ids"] if int(i) in existing]
            msgs = [e["message"] for e in facts["evidence_lines"]]
            problems = check_text(f["explanation"] + " " + f["recommended_action"], facts, services, msgs)
            if problems and f["wording_source"] != "deterministic":
                rejected += 1
                f.update(explanation=f["offline_explanation"], recommended_action=f["offline_action"],
                         wording_source="deterministic (generated wording rejected)")
                problems = [f"generated wording rejected: {p}" for p in problems] + \
                    check_text(f["explanation"] + " " + f["recommended_action"], facts, services, msgs)
            if not f["evidence_log_ids"]:
                f["status"], f["confidence"] = "insufficient evidence", 0.2
            f["verification"] = {"passed": not any(not p.startswith("generated") for p in problems),
                                 "issues": problems, "missing_log_ids": miss,
                                 "evidence_lines": facts["evidence_lines"]}
            final.append({k: f[k] for k in CONTRACT} | {k: f[k] for k in
                         ("status", "anomaly_id", "window_start", "window_end", "wording_source", "verification")})
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / INSIGHTS_FILE).write_text(json.dumps(final, indent=2, default=str), encoding="utf-8")
        summary = {"findings": len(final), "passed": sum(f["verification"]["passed"] for f in final),
                   "generated_wording_rejected": rejected, "unknown_log_ids_dropped": dropped_ids,
                   "confirmed_incidents": sum(f["status"] == "confirmed incident" for f in final),
                   "path": str(reports_dir / INSIGHTS_FILE)}
        notes = [f"Verified {summary['findings']} findings: {summary['passed']} passed all evidence checks, "
                 f"{rejected} generated texts rejected, {dropped_ids} unknown log ids dropped"]
        return {"insights": final, "verification": summary, "_notes": notes}
