"""Pattern Analysis Agent: what the log templates say about the system (frequent, rare, new, bursting)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .. import store
from .base import BaseAgent, LogPulseState

RARE_MAX_COUNT = 2          # a template seen at most this often is "rare"
NEW_AFTER_FRACTION = 0.2    # first seen after this share of the time span = "new"
BURST_FACTOR = 5            # hourly count >= 5x the template's median non-empty hour


def template_statistics(events: pd.DataFrame) -> pd.DataFrame:
    """One row per template with volume, spread, severity mix and first/last appearance."""
    bad = events["level"].isin(["ERROR", "FATAL"])
    g = events.assign(_bad=bad).groupby(["template_id", "template_str"], dropna=False)
    stats = g.agg(count=("log_id", "size"), services=("service", lambda s: ", ".join(sorted(s.astype(str).unique()))),
                  error_share=("_bad", "mean"), first_seen=("timestamp", "min"), last_seen=("timestamp", "max"),
                  example_log_id=("log_id", "first")).reset_index()
    stats["share"] = stats["count"] / len(events)
    t0, t1 = events["timestamp"].min(), events["timestamp"].max()
    new_after = t0 + (t1 - t0) * NEW_AFTER_FRACTION
    stats["is_rare"] = stats["count"] <= RARE_MAX_COUNT
    stats["is_new"] = stats["first_seen"] > new_after
    return stats.sort_values("count", ascending=False).reset_index(drop=True)


def template_bursts(events: pd.DataFrame) -> pd.DataFrame:
    """Hours in which a template appeared far more often than it usually does."""
    hourly = (events.assign(hour=events["timestamp"].dt.floor("h")).groupby(["template_id", "hour"]).size()
              .rename("count").reset_index())
    med = hourly.groupby("template_id")["count"].transform("median")
    b = hourly[(hourly["count"] >= BURST_FACTOR * med) & (hourly["count"] >= 10)].copy()
    b["typical_per_hour"] = med[b.index]
    return b.sort_values("count", ascending=False).reset_index(drop=True)


class PatternAnalysisAgent(BaseAgent):
    name = "PatternAnalysisAgent"
    role = "Summarise log templates: most frequent, rare, newly appearing and bursting patterns"

    def run(self, state: LogPulseState) -> dict:
        out_dir, reports_dir = Path(state["out_dir"]), Path(state["reports_dir"])
        events = store.load(store.EVENTS, out_dir)
        stats = template_statistics(events)
        bursts = template_bursts(events)
        store.save(stats, "template_stats.parquet", out_dir)
        ga = state.get("ingest_stats", {}).get("drain_grouping_accuracy")
        cols = ["template_id", "template_str", "count", "services", "error_share", "example_log_id"]
        patterns = {
            "n_templates": int(len(stats)),
            "engine": state.get("template_engine"),
            "grouping_accuracy": ga,
            "top": stats.head(15)[cols].to_dict("records"),
            "rare": stats[stats["is_rare"]].head(25)[cols].to_dict("records"),
            "new": stats[stats["is_new"]].sort_values("first_seen")[cols + ["first_seen"]].head(25).to_dict("records"),
            "bursts": bursts.head(25).to_dict("records"),
        }
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "patterns.json").write_text(json.dumps(patterns, indent=2, default=str), encoding="utf-8")
        notes = [f"{len(stats)} templates: {int(stats['is_rare'].sum())} rare, {int(stats['is_new'].sum())} first seen late in the period, "
                 f"{len(bursts)} template bursts"]
        return {"patterns": {k: v for k, v in patterns.items() if k in ("n_templates", "engine", "grouping_accuracy")}, "_notes": notes}
