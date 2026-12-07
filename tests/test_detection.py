import numpy as np
import pandas as pd

from logpulse import config
from logpulse.anomalies import HIGH_FROM, MEDIUM_FROM, severity_band
from logpulse.detectors import detect_all
from logpulse.evaluation import _cusum, chronological_cutoff, prf
from logpulse.event_scoring import score_events


def _buckets(n=200, spike_at=150):
    t = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(0)
    logs = rng.poisson(100, n)
    errors = rng.poisson(1, n)
    errors[spike_at] = 40
    df = pd.DataFrame({"service": "api", "bucket": t, "logs": logs, "errors": errors, "warns": 0,
                       "p50_latency_ms": np.nan, "p95_latency_ms": np.nan, "timeouts": 0, "restarts": 0,
                       "slow_requests": 0, "pressure_events": 0, "distinct_templates": 5, "new_bad_patterns": 0,
                       "new_templates": 0, "cpu_pct": np.nan, "cpu_max": np.nan, "mem_pct": np.nan, "mem_max": np.nan})
    df["error_rate"] = df["errors"] / df["logs"]
    return df


def test_error_spike_is_detected_at_the_right_bucket():
    config.BUCKET_MINUTES = 5
    b = _buckets()
    sig = detect_all(b)
    z = sig[(sig["detector"] == "zscore") & (sig["metric"] == "errors")]
    assert b["bucket"].iat[150] in set(z["bucket"])
    assert len(z) <= 3                                     # no flood of false alarms on the quiet series


def test_severity_bands_are_consistent():
    assert severity_band(HIGH_FROM) == "High"
    assert severity_band(HIGH_FROM - 1) == "Medium"
    assert severity_band(MEDIUM_FROM - 1) == "Low"


def test_scorer_damps_recovered_and_dump_lines():
    ev = pd.DataFrame({"log_id": [1, 2, 3], "timestamp": pd.date_range("2026-01-01", periods=3, freq="min", tz="UTC"),
                       "service": "KERNEL", "host": "n1", "level": ["FATAL", "FATAL", "INFO"],
                       "level_raw": ["FATAL", "FATAL", "INFO"], "template_id": ["a", "b", "c"],
                       "message": ["data TLB error interrupt", "instruction cache parity error corrected",
                                   "r00=0x00000000 r01=0x1f00ab r02=0x0"]})
    s = score_events(ev).set_index("log_id")
    assert s.loc[1, "predicted_alert"]
    assert not s.loc[2, "predicted_alert"] and s.loc[2, "is_recovered"]
    assert s.loc[3, "anomaly_score"] < config.EVENT_ALERT_THRESHOLD


def test_prf_and_fpr():
    m = prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["precision"], m["recall"], m["fpr"]) == (0.5, 0.5, 0.5)


def test_chronological_cutoff_splits_by_time():
    ts = pd.Series(pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")).sample(frac=1, random_state=0)
    assert chronological_cutoff(ts, 0.3) == pd.Timestamp("2026-01-01 07:00", tz="UTC")


def test_cusum_flags_level_shift_not_noise():
    x = pd.Series([0.0] * 50 + [5.0] * 10)
    alarms = _cusum(x, mu=0.0, sd=1.0)
    assert not alarms[:50].any() and alarms[50:].any()
