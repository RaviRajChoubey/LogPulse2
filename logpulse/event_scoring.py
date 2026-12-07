"""Event-level anomaly scoring (each log line gets a 0-1 risk score with reasons) + evaluation against labels.

The window detectors (detectors.py) find *when and where* behaviour changes. This scorer decides *which lines*
are real alerts, combining four explainable signals:
  severity        FATAL / SEVERE / ERROR level
  failure terms   words that describe a failure (interrupt, failed, severed, terminated, panic, I/O error ...)
  burst           the same pattern repeating on the same node within the last hour
  rarity          how rare the pattern is in the whole dataset
and damping lines that are context rather than incidents: register/diagnostic dumps that follow a crash,
recovered/corrected events, and user job errors (bad program image, missing file, permission denied).
An IsolationForest on the same features is reported alongside as the pure-ML comparison.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config

SEVERITY = {"FATAL": 1.0, "FAILURE": 1.0, "SEVERE": 0.6, "ERROR": 0.5, "WARNING": 0.25, "WARN": 0.25}
FAILURE_RX = re.compile(
    r"tlb error interrupt|data storage interrupt|\bfail(?:ed|ure)?\b|severed|terminated|panic|connection lost|reset by peer|"
    r"timed out|timeout|input/output error|i/o error|no child processes|error receiving|error reading|not fully functional|"
    r"stopping execution|exception(?! syndrome)|out of memory|outofmemory|oomkilled|crashloop|exhausted|deadlock|unreachable|crash", re.I)
DUMP_RX = re.compile(r"\.{4,}|register:|\baddress(?: space)?\b.*:|^\s*\w+=\S+(?:\s+\w+=\S+)+\s*$|^fpr\d+=|^lr:|^iar |^dbcr", re.I)
RECOVERED_RX = re.compile(r"corrected|\bis ok\b|succe(?:ss|eded)|recovered|generating ", re.I)
USER_ERR_RX = re.compile(r"invalid or missing program image|no such file or directory|permission denied|exec format error|"
                         r"program image too big", re.I)

WEIGHTS = {"severity": 0.35, "failure": 0.45, "burst": 0.10, "rarity": 0.10}
DAMPING = 0.3


def _first(rx, text):
    m = rx.search(text)
    return m.group(0) if m else ""


def score_events(events: pd.DataFrame) -> pd.DataFrame:
    ev = events[["log_id", "timestamp", "service", "host", "level", "level_raw", "message", "template_id"]].copy()
    msg = ev["message"].fillna("").astype(str)
    lvl = ev["level_raw"].where(ev["level_raw"].astype(str) != "", ev["level"]).astype(str).str.upper()
    sev = lvl.map(SEVERITY).fillna(0.0)
    fail_kw = msg.map(lambda m: _first(FAILURE_RX, m))
    if "status_code" in events.columns:  # HTTP 5xx responses count as failures too
        http5 = pd.to_numeric(events["status_code"], errors="coerce").ge(500).to_numpy()
        fail_kw = fail_kw.where(~(http5 & (fail_kw == "")), "HTTP 5xx")
    dump = msg.str.contains(DUMP_RX)
    recovered = msg.str.contains(RECOVERED_RX)
    user_err = msg.str.contains(USER_ERR_RX)

    # burst: same template on the same node in the previous 60 minutes (inclusive of this line)
    ev["burst"] = 1
    hour = np.timedelta64(60, "m")
    for _, g in ev.groupby([ev["host"].astype(str), ev["template_id"].astype(str)]):
        if len(g) < 2:
            continue
        g = g.sort_values("timestamp")
        ts = g["timestamp"].to_numpy(dtype="datetime64[ns]")
        ev.loc[g.index, "burst"] = np.arange(len(ts)) - np.searchsorted(ts, ts - hour, side="left") + 1
    freq = ev["template_id"].map(ev["template_id"].value_counts(normalize=True))
    rarity = (-np.log10(freq) / max(-np.log10(1 / len(ev)), 1e-9)).clip(0, 1)

    raw = (WEIGHTS["severity"] * sev + WEIGHTS["failure"] * (fail_kw != "").astype(float)
           + WEIGHTS["burst"] * ((ev["burst"] - 1).clip(lower=0) / 4).clip(upper=1) + WEIGHTS["rarity"] * rarity)
    damp = dump | recovered | user_err
    score = raw.where(~damp, raw * DAMPING)

    reasons = []
    for s, f, b, r, d, rc, u in zip(lvl, fail_kw, ev["burst"], rarity, dump, recovered, user_err):
        why = []
        if s in SEVERITY:
            why.append(f"{s} level")
        if f:
            why.append(f"failure term '{f.lower()}'")
        if b >= 3:
            why.append(f"burst: {int(b)}× same pattern on this node within 1 h")
        if r >= 0.6:
            why.append("rare pattern")
        if d:
            why.append("damped: diagnostic/register dump (context of another event)")
        if rc:
            why.append("damped: recovered / informational")
        if u:
            why.append("damped: user job error (bad image / missing file / permission)")
        reasons.append("; ".join(why))

    out = pd.DataFrame({"log_id": ev["log_id"], "severity": sev, "failure_term": fail_kw, "is_dump": dump,
                        "is_recovered": recovered, "is_user_error": user_err, "burst": ev["burst"], "rarity": rarity.round(3),
                        "anomaly_score": score.round(3), "reasons": reasons})
    out["predicted_alert"] = out["anomaly_score"] >= config.EVENT_ALERT_THRESHOLD

    # pure unsupervised ML comparison on the same features (+ component one-hot)
    feats = pd.concat([out[["severity", "burst", "rarity"]].astype(float),
                       out[["is_dump", "is_recovered", "is_user_error"]].astype(float),
                       (out["failure_term"] != "").astype(float).rename("failure"),
                       pd.get_dummies(ev["service"].astype(str), prefix="svc").astype(float)], axis=1)
    if len(feats) >= 50:
        iso = IsolationForest(n_estimators=300, contamination="auto", random_state=0).fit(feats)
        out["iforest_score"] = (-iso.score_samples(feats)).round(3)
        out["iforest_alert"] = iso.predict(feats) == -1
    else:
        out["iforest_score"], out["iforest_alert"] = np.nan, False
    return out


def _prf(pred: pd.Series, truth: pd.Series) -> dict:
    from .evaluation import prf
    return prf(pred, truth)


def evaluate(events: pd.DataFrame, scores: pd.DataFrame, episodes: list[dict], buckets: pd.DataFrame | None = None) -> dict | None:
    """Compares detectors with the dataset's own alert labels (if it has them)."""
    if "is_label_anomaly" not in events.columns or events["is_label_anomaly"].isna().all():
        return None
    df = events[["log_id", "timestamp", "service", "level_raw", "message", "label", "is_label_anomaly"]].merge(scores, on="log_id")
    truth = df["is_label_anomaly"].astype(bool)
    naive_kw = df["message"].str.contains(r"error|fail|fatal|exception|interrupt|panic", case=False, regex=True)
    sev_rule = df["level_raw"].isin(["FATAL", "FAILURE", "SEVERE"])
    comps = {
        "Severity rule (FATAL/SEVERE lines)": _prf(sev_rule, truth),
        "Keyword grep (error, fail, fatal, exception, interrupt, panic)": _prf(naive_kw, truth),
        "IsolationForest only (unsupervised ML)": _prf(df["iforest_alert"].astype(bool), truth),
        "LogPulse event scorer": _prf(df["predicted_alert"].astype(bool), truth),
    }
    # recall per alert category
    cat = (df[truth].groupby("label").agg(alerts=("log_id", "size"), detected=("predicted_alert", "sum"))
           .assign(recall=lambda d: (d["detected"] / d["alerts"]).round(3)).sort_values("alerts", ascending=False)
           .reset_index().rename(columns={"label": "category"}))
    # threshold sweep for the scorer
    sweep = [{"threshold": t, **_prf(df["anomaly_score"] >= t, truth)} for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    # window level: did the time-window detectors cover the alert lines?
    covered = pd.Series(False, index=df.index)
    real = [e for e in episodes if e["severity"] in ("High", "Medium")]
    for e in real:
        covered |= (df["service"] == e["service"]) & (df["timestamp"] >= e["start"]) & (df["timestamp"] < e["end"])
    ep_with_alert = sum(
        bool(((df["service"] == e["service"]) & (df["timestamp"] >= e["start"]) & (df["timestamp"] < e["end"]) & truth).any())
        for e in real)
    fps = df[df["predicted_alert"] & ~truth][["timestamp", "service", "message", "anomaly_score", "reasons"]].head(20)
    fns = df[~df["predicted_alert"] & truth][["timestamp", "service", "label", "message", "anomaly_score", "reasons"]].head(20)
    from .evaluation import event_level, window_level
    return {
        "label_column": "is_label_anomaly (from the dataset's own label field; used for evaluation only)",
        "holdout": event_level(events, scores),
        "window_methods": window_level(buckets, events, episodes) if buckets is not None else {},
        "n_events": int(len(df)), "n_alerts": int(truth.sum()), "alert_rate": round(float(truth.mean()), 4),
        "comparison": [{"detector": k, **v} for k, v in comps.items()],
        "per_category": cat.to_dict("records"),
        "threshold_sweep": sweep,
        "window_level": {"high_medium_windows": len(real), "windows_containing_an_alert": int(ep_with_alert),
                         "alert_lines_inside_flagged_windows": int((covered & truth).sum()),
                         "alert_line_coverage": round(float((covered & truth).sum() / max(truth.sum(), 1)), 3)},
        "false_positives": fps.astype(str).to_dict("records"),
        "false_negatives": fns.astype(str).to_dict("records"),
        "caveat": "The damping/failure-term rules of the LogPulse scorer were written after reading all 2,000 labelled lines, "
                  "so its numbers (full and held-out) are optimistic. IsolationForest, the window detectors and the logistic "
                  "regression baseline are fitted on the earlier (development) half only.",
    }
