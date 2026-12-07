"""Log Analysis Agent: baselines, window anomalies, event-level alerts, evidence, findings."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .. import config, store
from ..anomalies import build_episodes, confirm_with_event_alerts, episodes_frame, score_against_truth, to_contract
from ..detectors import detect_all
from ..event_scoring import evaluate, score_events
from ..metrics import compute_buckets, service_baselines, to_timeseries
from ..report import write_findings
from .base import BaseAgent, LogPulseState


def _auto_bucket(events: pd.DataFrame) -> int:
    span_h = max((events["timestamp"].max() - events["timestamp"].min()).total_seconds() / 3600, 1)
    return 5 if len(events) / span_h >= 60 else 60


class LogAnalysisAgent(BaseAgent):
    name = "LogAnalysisAgent"
    role = "Compute baselines, detect unusual patterns and early-warning signals, score every line, back each finding with evidence"

    def run(self, state: LogPulseState) -> dict:
        out_dir, raw_dir = Path(state["out_dir"]), Path(state["raw_dir"])
        reports_dir = Path(state["reports_dir"])
        events = store.load(store.EVENTS, out_dir)
        config.BUCKET_MINUTES = state.get("bucket_minutes") or _auto_bucket(events)
        span_h = (events["timestamp"].max() - events["timestamp"].min()).total_seconds() / 3600
        config.WARMUP_HOURS = max(6, int(span_h * 0.1))

        buckets = compute_buckets(out_dir, config.BUCKET_MINUTES)
        store.save(buckets, store.BUCKETS, out_dir)
        store.save(to_timeseries(buckets), store.TIMESERIES, out_dir)
        baselines = service_baselines(buckets)

        signals = detect_all(buckets)
        store.save(signals, "signals.parquet", out_dir)
        episodes = build_episodes(signals, events, config.BUCKET_MINUTES)
        scores = score_events(events)
        store.save(scores, store.EVENT_SCORES, out_dir)
        episodes = confirm_with_event_alerts(episodes, events, scores)
        store.save(episodes_frame(episodes), store.ANOMALIES, out_dir)
        (out_dir / "anomalies.json").write_text(json.dumps(to_contract(episodes), indent=2, default=str))
        evaluation = evaluate(events, scores, episodes, buckets)

        truth_path = raw_dir / "incidents_truth.json"
        truth_df = score_against_truth(episodes, json.loads(truth_path.read_text())) if truth_path.exists() else None
        findings = write_findings(state.get("ingest_stats", {}), baselines, episodes, truth_df, events, reports_dir,
                                  scores=scores, evaluation=evaluation, bucket_minutes=config.BUCKET_MINUTES)

        store.build_database(out_dir)
        hi = [e for e in episodes if e["severity"] == "High"]
        notes = [
            f"Computed {len(buckets):,} service × {config.BUCKET_MINUTES}-min baseline buckets (volume, error rate, latency, CPU, memory)",
            f"Window detectors raised {len(signals):,} signals: " + ", ".join(f"{k}={v}" for k, v in signals['detector'].value_counts().items()),
            f"Merged into {len(episodes)} anomaly windows ({len(hi)} high severity)",
            f"Event scorer flagged {int(scores['predicted_alert'].sum()):,} of {len(scores):,} lines as alerts",
        ]
        if evaluation:
            m = next(c for c in evaluation["comparison"] if c["detector"] == "LogPulse event scorer")
            notes.append(f"Against the dataset's own labels ({evaluation['n_alerts']} alert lines): precision {m['precision']:.0%}, "
                         f"recall {m['recall']:.0%}, F1 {m['f1']:.2f} (full sample)")
            h = next((x for x in evaluation["holdout"]["methods"] if x["detector"] == "LogPulse event scorer"), None)
            if h:
                notes.append(f"Held-out later half: precision {h['holdout']['precision']:.0%}, recall {h['holdout']['recall']:.0%}, "
                             f"F1 {h['holdout']['f1']:.2f}, false-positive rate {h['holdout']['fpr']:.1%}")
        if truth_df is not None:
            notes.append(f"Ground-truth check: {int(truth_df['detected'].sum())}/{len(truth_df)} injected incidents detected")
        return {"baselines": baselines.to_dict("records"), "anomalies": episodes, "findings": findings,
                "evaluation": evaluation, "bucket_minutes": config.BUCKET_MINUTES, "_notes": notes}
