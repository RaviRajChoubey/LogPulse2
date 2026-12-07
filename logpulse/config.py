"""Central settings. Datasets live in data/raw/<name>; outputs go to data/processed/<name> and reports/<name>."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# name -> settings. "bgl" is the hackathon dataset (Loghub BGL); "synthetic" is an optional demo with injected incidents.
DATASETS = {
    "bgl": {"title": "BGL – Blue Gene/L supercomputer (hackathon dataset)", "bucket_minutes": 60,
            "reference": ROOT / "data" / "reference" / "bgl"},
    "synthetic": {"title": "Synthetic e-commerce microservices (optional demo, 5 injected incidents)", "bucket_minutes": 5,
                  "reference": None},
}
DATASET = os.environ.get("LOGPULSE_DATASET", "bgl")


def raw_dir(name: str) -> Path:
    return ROOT / "data" / "raw" / name


def processed_dir(name: str) -> Path:
    return ROOT / "data" / "processed" / name


def reports_dir(name: str) -> Path:
    return ROOT / "reports" / name


RAW_DIR = raw_dir(DATASET)
PROCESSED_DIR = processed_dir(DATASET)
REPORTS_DIR = reports_dir(DATASET)

# Year to assume for timestamps that carry no year (e.g. syslog "Dec 01 10:00:00").
DEFAULT_YEAR = 2026

# Aggregation window (minutes) for metrics and anomaly detection. Set per dataset in DATASETS; unknown
# folders get 5 min for dense logs and 60 min for sparse ones (see pipeline.py).
BUCKET_MINUTES = DATASETS.get(DATASET, {}).get("bucket_minutes", 5)

# Requests slower than this count as "slow" key events.
SLOW_REQUEST_MS = 1000

# Anomaly detection knobs (counted in buckets, so they scale with BUCKET_MINUTES).
ROLLING_BASELINE_BUCKETS = 24      # trailing baseline (24 x 5 min = 2 h; 24 x 60 min = 1 day)
Z_THRESHOLD = 4.0                  # robust z-score threshold
TREND_BUCKETS = 6                  # trend window
WARMUP_HOURS = 6                   # templates first seen after this are "new patterns"
IFOREST_CONTAMINATION = 0.01
EPISODE_GAP_BUCKETS = 2            # merge flagged windows closer than this

# Static thresholds (resource saturation / hard error-rate limits).
CPU_SATURATION_PCT = 90
MEM_SATURATION_PCT = 90
ERROR_RATE_LIMIT = 0.20

# Event-level alert threshold (event_scoring.py)
EVENT_ALERT_THRESHOLD = 0.5

# Template discovery (Drain3)
DRAIN_SIM_TH = 0.5
DRAIN_DEPTH = 4

# Evaluation: chronological hold-out share
HOLDOUT_FRACTION = 0.5

# GenAI explanations (optional)
LLM_MODEL = "claude-opus-5-5"
LLM_MAX_FINDINGS = 8


def _load_toml() -> None:
    """Override the defaults above with logpulse.toml (project root), if present."""
    path = ROOT / "logpulse.toml"
    if not path.exists():
        return
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        return
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    g = globals()
    for name, ds in cfg.get("datasets", {}).items():
        DATASETS.setdefault(name, {"reference": None}).update(ds)
    for section in ("templates", "detection", "evaluation", "llm"):
        for k, v in cfg.get(section, {}).items():
            key = ("LLM_" + k.upper()) if section == "llm" else k.upper()
            if key in g:
                g[key] = v


_load_toml()


def use(name: str, bucket_minutes: int | None = None, raw: Path | None = None) -> None:
    """Switch the active dataset (paths + bucket size) at runtime."""
    global DATASET, RAW_DIR, PROCESSED_DIR, REPORTS_DIR, BUCKET_MINUTES
    DATASET = name
    RAW_DIR, PROCESSED_DIR, REPORTS_DIR = raw or raw_dir(name), processed_dir(name), reports_dir(name)
    BUCKET_MINUTES = bucket_minutes or DATASETS.get(name, {}).get("bucket_minutes", 5)
