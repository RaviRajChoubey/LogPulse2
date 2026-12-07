"""Honest evaluation: chronological hold-out, method comparison, false-positive rate, runtime and detection latency.

Methodology (also written into reports/<dataset>/findings.md):

* Ground truth is the dataset's own label column (BGL: first field, "-" = normal, anything else = alert category),
  stored as ``is_label_anomaly``. It is never used as a feature by any detector.
* Lines are sorted by time and split chronologically: the first ``1 - HOLDOUT_FRACTION`` of lines is the
  development half, the rest is the held-out half. Anything that learns from data (IsolationForest, the supervised
  logistic-regression baseline, CUSUM reference level) is fitted on the development half only and scored on the
  held-out half. No shuffling, so the future never leaks into the past.
* The LogPulse event scorer has no trained parameters, but its keyword and damping rules were written by a person
  who had read the whole labelled sample. Its held-out number is therefore still optimistic; this is stated in the
  report rather than hidden.
* Window-level ground truth: a (service, window) is positive when it contains at least one labelled alert line.
  Only windows with at least one log line are scored, because counting thousands of empty hours as true negatives
  would make every false-positive rate look excellent.
* Detection latency: alert lines of the same service less than one hour apart form one incident. Latency is the
  time from the incident's first alert line to the first line (or window end) that the method flags inside it.
* Seasonal baselines (hour-of-day / day-of-week) are not evaluated on BGL_2k: 2,000 lines over seven months leave
  most hours empty, so there is no seasonal profile to learn. The window detectors are built so one can be added.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from . import config

log = logging.getLogger(__name__)

INCIDENT_GAP = pd.Timedelta(hours=1)


# --------------------------------------------------------------------------- metrics
def prf(pred: pd.Series | np.ndarray, truth: pd.Series | np.ndarray) -> dict:
    """Precision, recall, F1, false-positive rate and the confusion counts."""
    pred, truth = np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool)
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "fpr": round(fpr, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "flagged": int(pred.sum())}


def chronological_cutoff(timestamps: pd.Series, holdout_fraction: float | None = None) -> pd.Timestamp:
    """Timestamp that splits the lines into a development part and a held-out (later) part."""
    frac = config.HOLDOUT_FRACTION if holdout_fraction is None else holdout_fraction
    if not 0 < frac < 1:
        raise ValueError(f"holdout_fraction must be in (0, 1), got {frac}")
    ts = timestamps.sort_values().reset_index(drop=True)
    return ts.iloc[int(len(ts) * (1 - frac))]


def incidents(df: pd.DataFrame) -> pd.DataFrame:
    """Group labelled alert lines into incidents: same service, gaps under one hour."""
    a = df[df["is_label_anomaly"].astype(bool)].sort_values(["service", "timestamp"])
    if a.empty:
        return pd.DataFrame(columns=["incident", "service", "start", "end", "lines"])
    new = (a["service"] != a["service"].shift()) | (a["timestamp"].diff() > INCIDENT_GAP)
    a = a.assign(incident=new.fillna(True).astype(bool).to_numpy().cumsum())
    return (a.groupby("incident").agg(service=("service", "first"), start=("timestamp", "min"),
                                      end=("timestamp", "max"), lines=("log_id", "size")).reset_index())


def detection_latency(df: pd.DataFrame, flagged: pd.Series) -> dict:
    """Per-incident time to first flagged line inside the incident (event-level methods)."""
    inc = incidents(df)
    if inc.empty:
        return {"incidents": 0, "detected": 0, "median_latency_s": None, "max_latency_s": None}
    lat = []
    f = df[flagged.to_numpy(dtype=bool)]
    for r in inc.itertuples():
        hit = f[(f["service"] == r.service) & (f["timestamp"] >= r.start) & (f["timestamp"] <= r.end)]
        if len(hit):
            lat.append((hit["timestamp"].min() - r.start).total_seconds())
    return {"incidents": int(len(inc)), "detected": len(lat),
            "median_latency_s": float(np.median(lat)) if lat else None,
            "max_latency_s": float(np.max(lat)) if lat else None}


def _timed(fn: Callable[[], np.ndarray]) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    out = fn()
    return np.asarray(out, dtype=bool), round((time.perf_counter() - t0) * 1000, 1)


# --------------------------------------------------------------------------- event level
def _event_features(scores: pd.DataFrame, services: pd.Series) -> pd.DataFrame:
    return pd.concat([scores[["severity", "burst", "rarity"]].astype(float),
                      scores[["is_dump", "is_recovered", "is_user_error"]].astype(float),
                      (scores["failure_term"] != "").astype(float).rename("failure"),
                      pd.get_dummies(services.astype(str), prefix="svc").astype(float)], axis=1)


def event_level(events: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Compare event-level methods on the full sample and on the chronological held-out half."""
    df = events[["log_id", "timestamp", "service", "level_raw", "message", "template_str", "label",
                 "is_label_anomaly"]].merge(scores, on="log_id").sort_values("timestamp").reset_index(drop=True)
    truth = df["is_label_anomaly"].astype(bool)
    cutoff = chronological_cutoff(df["timestamp"])
    dev, test = df["timestamp"] < cutoff, df["timestamp"] >= cutoff
    feats = _event_features(df, df["service"])

    def iforest_dev() -> np.ndarray:
        iso = IsolationForest(n_estimators=300, contamination="auto", random_state=0).fit(feats[dev])
        return iso.predict(feats) == -1

    def logreg_dev() -> np.ndarray:
        if truth[dev].nunique() < 2:
            return np.zeros(len(df), dtype=bool)
        text = df["template_str"].fillna("") + " LEVEL_" + df["level_raw"].astype(str)
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z_<>*]{2,}", min_df=1).fit(text[dev])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0)
        clf.fit(vec.transform(text[dev]), truth[dev])
        return clf.predict(vec.transform(text)).astype(bool)

    methods: dict[str, Callable[[], np.ndarray]] = {
        "Severity rule (FATAL/SEVERE lines)": lambda: df["level_raw"].isin(["FATAL", "FAILURE", "SEVERE"]).to_numpy(),
        "Keyword grep (error, fail, fatal, exception, interrupt, panic)":
            lambda: df["message"].str.contains(r"error|fail|fatal|exception|interrupt|panic", case=False, regex=True).to_numpy(),
        "IsolationForest (fit on development half)": iforest_dev,
        "Supervised logistic regression (trained on development half labels)": logreg_dev,
        "LogPulse event scorer": lambda: df["predicted_alert"].astype(bool).to_numpy(),
    }
    rows = []
    for name, fn in methods.items():
        pred, ms = _timed(fn)
        rows.append({"detector": name, "runtime_ms": ms,
                     "full": prf(pred, truth), "holdout": prf(pred[test], truth[test]),
                     "latency_holdout": detection_latency(df[test], pd.Series(pred[test]))})
    return {"cutoff": str(cutoff), "dev_lines": int(dev.sum()), "holdout_lines": int(test.sum()),
            "dev_alerts": int(truth[dev].sum()), "holdout_alerts": int(truth[test].sum()), "methods": rows}


# --------------------------------------------------------------------------- window level
def _rolling_z(x: pd.Series, w: int) -> pd.Series:
    h = x.shift(1).rolling(w, min_periods=max(3, w // 4))
    return (x - h.mean()) / h.std().clip(lower=1.0)


def _mad_z(x: pd.Series, w: int) -> pd.Series:
    h = x.shift(1).rolling(w, min_periods=max(3, w // 4))
    med = h.median()
    mad = (x.shift(1) - med).abs().rolling(w, min_periods=max(3, w // 4)).median()
    return (x - med) / (1.4826 * mad).clip(lower=1.0)


def _ewma_z(x: pd.Series, span: int) -> pd.Series:
    mean = x.shift(1).ewm(span=span, min_periods=3).mean()
    std = x.shift(1).ewm(span=span, min_periods=3).std()
    return (x - mean) / std.clip(lower=1.0)


def _cusum(x: pd.Series, mu: float, sd: float, k: float = 0.5, h: float = 4.0) -> np.ndarray:
    """One-sided upper CUSUM change-point detector on standardised values; resets after each alarm."""
    s, out = 0.0, np.zeros(len(x), dtype=bool)
    z = ((x - mu) / max(sd, 1.0)).to_numpy()
    for i, zi in enumerate(z):
        s = max(0.0, s + zi - k)
        if s > h:
            out[i], s = True, 0.0
    return out


def window_level(buckets: pd.DataFrame, events: pd.DataFrame, episodes: list[dict]) -> dict:
    """Window detectors compared on the error_count series per service (plus a multivariate IsolationForest)."""
    if "is_label_anomaly" not in events.columns:
        return {}
    sec = int(config.BUCKET_MINUTES) * 60
    ev = events[["service", "timestamp", "is_label_anomaly"]].copy()
    ev["bucket"] = ev["timestamp"].dt.floor(f"{sec}s")
    pos = ev[ev["is_label_anomaly"].astype(bool)].groupby(["service", "bucket"]).size().rename("alert_lines")
    b = buckets.sort_values(["service", "bucket"]).merge(pos.reset_index(), on=["service", "bucket"], how="left")
    b["truth"] = b["alert_lines"].fillna(0) > 0
    cutoff = chronological_cutoff(events["timestamp"])
    w = config.ROLLING_BASELINE_BUCKETS
    dev_mask = b["bucket"] < cutoff

    preds: dict[str, np.ndarray] = {k: np.zeros(len(b), dtype=bool) for k in
                                    ["Rolling z-score (mean/std)", "Rolling MAD z-score", "EWMA control chart",
                                     "CUSUM change-point", "IsolationForest (fit on development half)", "LogPulse ensemble"]}
    runtime = {k: 0.0 for k in preds}
    for svc, g in b.groupby("service", sort=False):
        idx = g.index.to_numpy()
        x = g["errors"].astype(float)
        for name, fn in [("Rolling z-score (mean/std)", lambda: (_rolling_z(x, w) >= 3).to_numpy()),
                         ("Rolling MAD z-score", lambda: (_mad_z(x, w) >= 3.5).to_numpy()),
                         ("EWMA control chart", lambda: (_ewma_z(x, w) >= 3).to_numpy()),
                         ("CUSUM change-point", lambda: _cusum(x, x[dev_mask[idx].to_numpy()].mean() if dev_mask[idx].any() else x.mean(),
                                                                x[dev_mask[idx].to_numpy()].std() if dev_mask[idx].sum() > 1 else x.std()))]:
            p, ms = _timed(fn)
            preds[name][idx] = p
            runtime[name] += ms

    def iforest() -> np.ndarray:
        f = pd.DataFrame({"logs": np.log1p(b["logs"]), "errors": np.log1p(b["errors"]), "error_rate": b["error_rate"],
                          "templates": b["distinct_templates"], "new": b["new_templates"] if "new_templates" in b else 0})
        nonempty = b["logs"] > 0
        fit_on = f[dev_mask & nonempty]
        if len(fit_on) < 20:
            return np.zeros(len(b), dtype=bool)
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit(fit_on)
        return iso.predict(f) == -1

    preds["IsolationForest (fit on development half)"], runtime["IsolationForest (fit on development half)"] = _timed(iforest)

    def ensemble() -> np.ndarray:
        out = np.zeros(len(b), dtype=bool)
        for e in episodes:
            if e.get("is_benign_noise") or e["severity"] not in ("High", "Medium"):
                continue
            out |= ((b["service"] == e["service"]) & (b["bucket"] >= e["start"]) & (b["bucket"] < e["end"])).to_numpy()
        return out

    preds["LogPulse ensemble"], runtime["LogPulse ensemble"] = _timed(ensemble)

    scored = (b["logs"] > 0).to_numpy()
    test = scored & (b["bucket"] >= cutoff).to_numpy()
    truth = b["truth"].to_numpy()
    rows = [{"detector": k, "runtime_ms": round(runtime[k], 1),
             "full": prf(p[scored], truth[scored]), "holdout": prf(p[test], truth[test])} for k, p in preds.items()]
    return {"metric": "errors per window", "bucket_minutes": int(config.BUCKET_MINUTES),
            "scored_windows": int(scored.sum()), "positive_windows": int(truth[scored].sum()),
            "holdout_windows": int(test.sum()), "holdout_positive_windows": int(truth[test].sum()), "methods": rows}
