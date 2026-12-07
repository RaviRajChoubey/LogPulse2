"""Runs the LogPulse agents in order. Uses LangGraph if it is installed, otherwise a plain sequential runner
(same agents, same state), so the demo never depends on an optional package.

    python -m logpulse.pipeline                                  # BGL hackathon dataset (data/raw/bgl)
    python -m logpulse.pipeline --dataset synthetic --generate   # optional synthetic demo
    python -m logpulse.pipeline --dataset mydata --raw /path/to/logs
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from . import config
from .agents.base import LogPulseState
from .agents.ingestion_agent import IngestionAgent
from .agents.incident_agent import AnomalyAnalysisAgent
from .agents.log_analysis_agent import LogAnalysisAgent
from .agents.pattern_agent import PatternAnalysisAgent
from .agents.verification_agent import EvidenceVerificationAgent
from .logging_setup import setup as setup_logging

AGENTS = [IngestionAgent(), PatternAnalysisAgent(), LogAnalysisAgent(), AnomalyAnalysisAgent(), EvidenceVerificationAgent()]
DAY1_AGENTS = AGENTS  # backwards-compatible name; correlation / prediction / advisor agents append here


def build_graph(agents=AGENTS):
    try:
        from langgraph.graph import END, START, StateGraph  # type: ignore
    except ImportError:
        return None
    g = StateGraph(LogPulseState)
    for a in agents:
        g.add_node(a.name, a)
    g.add_edge(START, agents[0].name)
    for a, b in zip(agents, agents[1:]):
        g.add_edge(a.name, b.name)
    g.add_edge(agents[-1].name, END)
    return g.compile()


def run(dataset: str = config.DATASET, raw_dir: Path | None = None) -> dict:
    """Run all agents on data/raw/<dataset> (or on any folder given as raw_dir) and return the final state."""
    setup_logging()
    config.use(dataset, raw=Path(raw_dir) if raw_dir else None)
    out_dir, reports_dir = config.PROCESSED_DIR, config.REPORTS_DIR
    state: dict = {"dataset": dataset, "raw_dir": str(config.RAW_DIR), "out_dir": str(out_dir), "reports_dir": str(reports_dir),
                   "bucket_minutes": config.DATASETS.get(dataset, {}).get("bucket_minutes"), "trace": []}
    graph = build_graph()
    if graph is not None:
        state = graph.invoke(state)
    else:
        for agent in AGENTS:
            state.update(agent(state))
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(reports_dir) / "run_state.json").write_text(json.dumps(
        {"dataset": dataset, "raw_dir": state["raw_dir"], "bucket_minutes": state.get("bucket_minutes"),
         "trace": state.get("trace", []), "ingest_stats": state.get("ingest_stats", {}),
         "template_engine": state.get("template_engine"), "findings": state.get("findings", {}),
         "patterns": state.get("patterns", {}), "verification": state.get("verification", {}), "llm": state.get("llm", {}),
         "orchestrator": "langgraph" if graph is not None else "sequential"}, indent=2, default=str), encoding="utf-8")
    return state


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LogPulse pipeline")
    ap.add_argument("--dataset", default=config.DATASET,
                    help="name of the dataset folder under data/raw (bgl = hackathon data, synthetic = demo). Default: bgl")
    ap.add_argument("--raw", type=Path, default=None, help="analyse any other folder of log files instead")
    ap.add_argument("--generate", action="store_true", help="(re)generate the synthetic demo dataset first")
    a = ap.parse_args()
    if a.generate or (a.dataset == "synthetic" and not any(config.raw_dir("synthetic").glob("*.*"))):
        from .generate import generate
        setup_logging()
        logging.getLogger("logpulse").info("Generating synthetic dataset ...")
        generate(config.raw_dir("synthetic"))
    final = run(a.dataset, a.raw)
    print(f"\nFindings: {final['findings']['markdown_path']}\nInsights: {final['verification']['path']}")
