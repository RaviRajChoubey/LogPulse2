"""Anomaly detectors over per-service time buckets.

Four complementary detectors, each producing "signals" (service, bucket, metric, value, baseline, score):
  1. zscore    - robust z-score against a trailing rolling baseline (median / MAD)
  2. threshold - hard limits (CPU/memory saturation, error-rate limit, any restart/OOM)
  3. trend     - sustained upward slope over the last 30 min (early warning: latency/memory creep)
  4. iforest   - scikit-learn IsolationForest on the multivariate bucket profile (ML)
plus new_pattern - a WARN/ERROR log template never seen during the warm-up period.
Signals are merged into anomaly episodes in anomalies.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config

# metric -> (direction, floor for the scale, min absolute condition(value, baseline))
ZSCORE_RULES = {
    "errors":          ("up", 1.0,  lambda v, b: v >= 4),
    "error_rate":      ("up", 0.02, lambda v, b: v >= 0.08),
    "p95_latency_ms":  ("up", None, lambda v, b: v >= 2.0 * max(b, 1)),
    "timeouts":        ("up", 1.0,  lambda v, b: v >= 3),
    "warns":           ("up", 1.5,  lambda v, b: v >= 5 and v >= 3 * max(b, 1)),
    "pressure_events": ("up", 1.0,  lambda v, b: v >= 3),
    "slow_requests":   ("up", 1.0,  lambda v, b: v >= 4),
    "cpu_pct":         ("up", 3.0,  lambda v, b: v >= b + 15),
    "mem_pct":         ("up", 3.0,  lambda v, b: v >= b + 15),
    "logs":            ("both", None, lambda v, b: (v <= 0.2 * b and b >= 10) or v >= 3 * max(b, 5)),
}
# noisy metrics must stay abnormal for 2 consecutive buckets before they count
PERSIST = {"p95_latency_ms", "warns", "slow_requests", "cpu_pct"}
TREND_METRICS = {"p95_latency_ms": "rel", "mem_pct": "abs", "cpu_pct": "abs", "warns": "rel"}
HARD_METRICS = {"errors", "error_rate", "timeouts", "restarts", "logs"}


def _sig(service, bucket, detector, metric, value, baseline, score, note=""):
    return dict(service=service, bucket=bucket, detector=detector, metric=metric, value=float(value),
                baseline=float(baseline) if pd.notna(baseline) else np.nan, score=float(score), note=note)


def zscore_signals(df: pd.DataFrame) -> list[dict]:
    out, w = [], config.ROLLING_BASELINE_BUCKETS
    for metric, (direction, floor, cond) in ZSCORE_RULES.items():
        x = df[metric].astype(float)
        hist = x.shift(1).rolling(w, min_periods=w // 2)
        med = hist.median()
        # MAD: median absolute deviation of the trailing window from its median (x1.4826 ~ std for normal data)
        mad = (x.shift(1) - med).abs().rolling(w, min_periods=w // 2).median()
        fl = np.maximum(0.2 * med.abs(), 1.0) if floor is None else floor
        scale = np.maximum(1.4826 * mad, fl)
        z = (x - med) / scale
        hits = np.zeros(len(df), dtype=bool)
        for i in np.where(z.notna())[0]:
            zi, v, b = z.iat[i], x.iat[i], med.iat[i]
            hit = zi >= config.Z_THRESHOLD or (direction == "both" and zi <= -config.Z_THRESHOLD)
            hits[i] = bool(hit and cond(v, b))
        for i in np.where(hits)[0]:
            zi, v, b = z.iat[i], x.iat[i], med.iat[i]
            if metric in PERSIST and not (hits[i - 1] if i > 0 else False) and not (hits[i + 1] if i + 1 < len(hits) else False):
                continue
            out.append(_sig(df["service"].iat[i], df["bucket"].iat[i], "zscore", metric, v, b, abs(zi)))
    return out


def threshold_signals(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.itertuples(index=False):
        if pd.notna(r.cpu_max) and r.cpu_max >= config.CPU_SATURATION_PCT:
            out.append(_sig(r.service, r.bucket, "threshold", "cpu_pct", r.cpu_max, config.CPU_SATURATION_PCT, 5, "CPU saturation"))
        if pd.notna(r.mem_max) and r.mem_max >= config.MEM_SATURATION_PCT:
            out.append(_sig(r.service, r.bucket, "threshold", "mem_pct", r.mem_max, config.MEM_SATURATION_PCT, 5, "memory saturation"))
        if r.errors >= 4 and r.error_rate >= config.ERROR_RATE_LIMIT:
            out.append(_sig(r.service, r.bucket, "threshold", "error_rate", r.error_rate, config.ERROR_RATE_LIMIT, 5, "error rate above limit"))
        if r.restarts >= 1:
            out.append(_sig(r.service, r.bucket, "threshold", "restarts", r.restarts, 0, 5, "restart / OOM / crash"))
        if r.new_bad_patterns >= 1:
            out.append(_sig(r.service, r.bucket, "new_pattern", "new_bad_patterns", r.new_bad_patterns, 0, 3, "new WARN/ERROR log pattern"))
    return out


def trend_signals(df: pd.DataFrame) -> list[dict]:
    out, k, w = [], config.TREND_BUCKETS, config.ROLLING_BASELINE_BUCKETS
    t = np.arange(k, dtype=float)
    for metric, mode in TREND_METRICS.items():
        x = df[metric].astype(float).ffill().rolling(3, min_periods=1).median()  # smooth single-bucket noise
        base = x.shift(k).rolling(w, min_periods=w // 2).median()
        vals = x.to_numpy()
        for i in range(k - 1, len(df)):
            y = vals[i - k + 1:i + 1]
            if np.isnan(y).any() or np.isnan(base.iat[i]):
                continue
            slope, icpt = np.polyfit(t, y, 1)
            fit = slope * t + icpt
            ss_tot = ((y - y.mean()) ** 2).sum()
            r2 = 1 - ((y - fit) ** 2).sum() / ss_tot if ss_tot > 0 else 0
            rise, b, cur = slope * (k - 1), base.iat[i], y[-1]
            ok = (rise >= 0.3 * max(b, 1) and cur >= 1.25 * max(b, 1)) if mode == "rel" else (rise >= 6 and cur >= b + 10)
            if r2 >= 0.7 and ok:
                out.append(_sig(df["service"].iat[i], df["bucket"].iat[i], "trend", metric, cur, b, r2 * 5,
                                f"rising {rise:+.1f} over {k * config.BUCKET_MINUTES} min (R²={r2:.2f})"))
    return out


def iforest_signals(df: pd.DataFrame) -> list[dict]:
    feats = pd.DataFrame({
        "logs": np.log1p(df["logs"]), "error_rate": df["error_rate"], "p95": np.log1p(df["p95_latency_ms"]),
        "warns": np.log1p(df["warns"]), "cpu": df["cpu_pct"], "mem": df["mem_pct"],
        "incidents": np.log1p(df["timeouts"] + df["restarts"] + df["pressure_events"]),
    })
    feats = feats.loc[:, feats.notna().any()]
    feats = feats.fillna(feats.median())
    if len(feats) < 50:
        return []
    model = IsolationForest(n_estimators=200, contamination=config.IFOREST_CONTAMINATION, random_state=0)
    pred = model.fit_predict(feats)
    score = -model.score_samples(feats)
    out = []
    for i in np.where(pred == -1)[0]:
        out.append(_sig(df["service"].iat[i], df["bucket"].iat[i], "iforest", "multivariate", score[i], np.median(score), score[i] * 5,
                        "unusual combination of volume / errors / latency / resources"))
    return out


def detect_all(buckets: pd.DataFrame) -> pd.DataFrame:
    sigs: list[dict] = []
    for _, df in buckets.groupby("service", sort=False):
        df = df.sort_values("bucket").reset_index(drop=True)
        sigs += zscore_signals(df) + threshold_signals(df) + trend_signals(df) + iforest_signals(df)
    return pd.DataFrame(sigs, columns=["service", "bucket", "detector", "metric", "value", "baseline", "score", "note"])
