"""Agent contract shared by every LogPulse agent.

Each agent is a callable `state -> partial state update`, which is exactly the node
signature LangGraph expects (StateGraph.add_node(name, agent)). Further agents
(correlation, prediction, advisor) plug into the same graph.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, TypedDict


class LogPulseState(TypedDict, total=False):
    dataset: str
    raw_dir: str
    bucket_minutes: int
    evaluation: dict
    out_dir: str
    reports_dir: str
    ingest_stats: dict
    template_engine: str
    baselines: list
    anomalies: list          # anomaly episodes with evidence (LogAnalysisAgent)
    findings: dict           # summary + hand-off file paths (LogAnalysisAgent)
    patterns: dict           # template statistics (PatternAnalysisAgent)
    fact_sheets: list        # per-anomaly facts that explanations may use (IncidentIntelligenceAgent)
    insights: list           # drafted findings (IncidentIntelligenceAgent), verified by EvidenceVerificationAgent
    verification: dict       # verification summary (EvidenceVerificationAgent)
    llm: dict                # which language model (if any) worded the explanations
    trace: list              # human-readable log of what each agent did (shown in the UI)


class BaseAgent:
    name = "agent"
    role = ""

    def run(self, state: LogPulseState) -> dict[str, Any]:
        raise NotImplementedError

    def __call__(self, state: LogPulseState) -> dict[str, Any]:
        t0 = time.time()
        update = self.run(state)
        notes = update.pop("_notes", [])
        entry = {"agent": self.name, "role": self.role, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "seconds": round(time.time() - t0, 2), "notes": notes}
        update["trace"] = list(state.get("trace", [])) + [entry]
        log = logging.getLogger(f"logpulse.{self.name}")
        for n in notes:
            log.info(n)
        return update
