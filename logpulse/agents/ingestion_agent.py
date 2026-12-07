"""Ingestion & Template Agent: load raw logs, detect formats, parse, normalize, discover templates, store."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config, store
from ..ingest import ingest
from ..templates import grouping_accuracy, match_vocab, mine_templates
from .base import BaseAgent, LogPulseState

CONTRACT_FIRST = ["log_id", "timestamp", "dataset", "service", "level", "message", "raw_message", "template_id",
                  "template_str", "parameters", "event_id", "is_label_anomaly"]


class IngestionAgent(BaseAgent):
    name = "IngestionAgent"
    role = "Load raw logs, detect each format, parse and normalize them, discover templates with Drain3, store Parquet + DuckDB"

    def run(self, state: LogPulseState) -> dict:
        raw_dir, out_dir = Path(state["raw_dir"]), Path(state["out_dir"])
        events, metrics, stats = ingest(raw_dir)
        malformed = pd.DataFrame(stats.pop("_malformed"), columns=["source_file", "line_no", "raw_message", "reason"])
        vocab = stats.pop("template_vocab", [])

        tr = mine_templates(events["message"].tolist(), config.DRAIN_SIM_TH, config.DRAIN_DEPTH)
        events["template_id"] = tr.template_id
        events["template_str"] = tr.template_str
        events["parameters"] = tr.parameters
        events["dataset"] = state.get("dataset", raw_dir.name)

        # Official template ids (e.g. Loghub EventId) when a template list is supplied -> event_id + parser accuracy
        events["event_id"] = None
        if vocab:
            matched = match_vocab(events["message"].tolist(), vocab)
            events["event_id"] = [m[0] if m else None for m in matched]
            events["event_template"] = [m[1] if m else None for m in matched]
            known = events["event_id"].notna()
            stats["vocab_matched"] = int(known.sum())
            if known.any():
                stats["drain_grouping_accuracy"] = round(grouping_accuracy(events.loc[known, "template_id"],
                                                                           events.loc[known, "event_id"]), 4)
        if "is_label_anomaly" not in events.columns:
            events["is_label_anomaly"] = None
        events = events[CONTRACT_FIRST + [c for c in events.columns if c not in CONTRACT_FIRST]]

        store.save(events, store.EVENTS, out_dir)
        store.save(metrics, store.METRICS, out_dir)
        store.save(malformed.astype({"line_no": "Int64"}), store.MALFORMED, out_dir)
        stats["n_templates"] = int(events["template_id"].nunique())
        stats["time_range"] = [str(events["timestamp"].min()), str(events["timestamp"].max())]
        stats["services"] = sorted(events["service"].dropna().unique().tolist())
        stats["malformed_records"] = len(malformed)
        has_labels = events["is_label_anomaly"].notna().any()
        stats["label_column"] = "first field of each line ('-' = normal, otherwise alert category)" if has_labels else None
        notes = [
            f"Read {len(stats['files'])} files from {raw_dir.name}/",
            f"Parsed {stats['events_out']:,} events from {len(stats['services'])} services "
            f"({stats['time_range'][0][:16]} → {stats['time_range'][1][:16]})",
            f"Kept {len(malformed)} malformed or duplicate records aside for inspection; "
            f"{stats['continuation']} stack-trace lines folded into their parent event",
            f"{tr.engine}: {stats['n_templates']} templates",
        ]
        if "drain_grouping_accuracy" in stats:
            notes.append(f"Template grouping accuracy against the official template list: {stats['drain_grouping_accuracy']:.1%}")
        return {"ingest_stats": stats, "template_engine": tr.engine, "_notes": notes}
