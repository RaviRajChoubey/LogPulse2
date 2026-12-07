"""Ingest + parse: any folder of .log/.txt/.json/.jsonl/.csv files -> one normalized events table.

Format detection is per file (JSON lines, JSON array, CSV, or text). Text lines are
matched against a list of known layouts; lines that do not match any layout but
look like continuation lines (stack traces) are folded into the previous event.
To support a new text layout from the organisers' dataset, add one entry to
TEXT_PARSERS.
"""
from __future__ import annotations

import json
import re
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# ----------------------------------------------------------------------------- text layouts
TEXT_PARSERS = [
    # Loghub BGL: "<label> <epoch> <date> <node> <time> <node> RAS <component> <level> <content>"
    ("bgl", re.compile(
        r"^(?P<label>\S+) (?P<epoch>\d{9,10}) (?P<date>\d{4}\.\d{2}\.\d{2}) (?P<host>\S+) (?P<time>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+) "
        r"(?P<node2>\S+) (?P<type>[A-Z_]+) (?P<service>[A-Z_]+) (?P<level>[A-Z]+)(?: (?P<message>.*))?$")),
    ("python_logging", re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) (?P<level>[A-Z]+) \[(?P<service>[\w.\-]+)\](?: \[pod=(?P<host>[\w\-]+)\])? (?P<message>.*)$")),
    ("spring_boot", re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)\s+(?P<level>[A-Z]+) \d+ --- \[(?P<thread>[^\]]+)\] (?P<logger>[\w.$]+)\s*: (?P<message>.*)$")),
    ("logfmt", re.compile(r"^ts=\S+ .*\blevel=\w+")),
    ("postgres", re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?) (?:UTC )?\[(?P<pid>\d+)\] (?P<level>[A-Z]+):\s+(?P<message>.*)$")),
    ("redis", re.compile(
        r"^\d+:[MSCX] (?P<ts>\d{2} \w{3} \d{4} \d{2}:\d{2}:\d{2}(?:\.\d+)?) (?P<sym>[.\-*#]) (?P<message>.*)$")),
    ("syslog", re.compile(
        r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}:\d{2}) (?P<host>[\w.\-]+) (?P<proc>[\w.\-/]+)(?:\[\d+\])?: (?P<message>.*)$")),
    ("generic", re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+\[?(?P<level>TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|ERR|CRITICAL|FATAL)\]?\s*(?P<message>.*)$", re.I)),
]
LOGFMT_KV = re.compile(r'(\w+)=("(?:[^"\\]|\\.)*"|\S+)')
CONTINUATION = re.compile(r"^(\s+|at |Caused by|\.\.\. \d+ more|[a-z]+(\.[a-z0-9_]+)+\.[A-Z]\w*(Exception|Error))")
REDIS_LEVEL = {".": "DEBUG", "-": "DEBUG", "*": "INFO", "#": "WARN"}
POD_SERVICE = re.compile(r"pod/([a-z][a-z\-]*?)-[0-9a-z]{4}-[0-9a-z]{5}")

# ----------------------------------------------------------------------------- JSON key aliases
ALIASES = {
    "timestamp": ["@timestamp", "timestamp", "Timestamp", "ts", "time", "datetime", "date", "eventTime"],
    "service": ["service", "svc", "app", "application", "service_name", "component", "Component", "kubernetes.container_name"],
    "level": ["level", "Level", "severity", "log_level", "lvl", "loglevel", "levelname"],
    "message": ["message", "msg", "event", "Content", "content", "log", "text"],
    "label": ["Label", "label", "is_anomaly", "anomaly", "alert"],
    "error_code": ["error_code", "err_code", "errorCode", "code"],
    "latency_ms": ["latency_ms", "http.latency_ms", "duration_ms", "response_time_ms", "elapsed_ms", "latency", "duration"],
    "status_code": ["status", "http.status", "status_code", "http.status_code"],
    "host": ["host", "hostname", "pod", "node", "Node", "instance"],
    "resource": ["http.path", "path", "endpoint", "url", "route", "resource"],
    "trace_id": ["trace_id", "traceId", "request_id"],
    "version": ["version", "app_version"],
    "env": ["env", "environment"],
}

LEVEL_MAP = {"TRACE": "DEBUG", "DEBUG": "DEBUG", "INFO": "INFO", "NOTICE": "INFO", "LOG": "INFO", "STATEMENT": "INFO",
             "WARN": "WARN", "WARNING": "WARN", "ERR": "ERROR", "ERROR": "ERROR", "CRITICAL": "FATAL", "SEVERE": "ERROR", "FAILURE": "FATAL",
             "FATAL": "FATAL", "PANIC": "FATAL", "ALERT": "FATAL", "EMERG": "FATAL"}

# ----------------------------------------------------------------------------- key events & error codes
EVENT_RULES = [
    ("oom", re.compile(r"oom|outofmemory|out of memory|heap space", re.I)),
    ("restart", re.compile(r"restart|back-off|crashloop|started container|application started|shutting down|exit code", re.I)),
    ("timeout", re.compile(r"timeout|timed out|deadline exceeded", re.I)),
    ("connection", re.compile(r"pool exhausted|connection (refused|reset)|connection slots|output buffer", re.I)),
    ("resource_pressure", re.compile(r"maxmemory|evict|gc overhead|throttl|memory pressure|waiting for \w+lock|deadlock", re.I)),
    ("auth_failure", re.compile(r"login failed|unauthori[sz]ed|invalid password|signing key", re.I)),
    ("deploy", re.compile(r"rolled out|rolled back|configuration reloaded|deploy #|deployment ", re.I)),
    ("slow", re.compile(r"\bslow\b|slowlog", re.I)),
    ("crash", re.compile(r"kernel terminated|panic|segmentation fault|core dump|killed by signal", re.I)),
    ("hardware_fault", re.compile(r"tlb error|data storage interrupt|machine check|parity error|ddr error|ecc|cache.*error|node card|power", re.I)),
    ("storage", re.compile(r"lustre|mount failed|i/o error|input/output error|file system", re.I)),
    ("network", re.compile(r"link has been severed|connection reset|tree network|torus|ido_pkt_timeout|socket", re.I)),
]
CODE_RX = [
    re.compile(r"\b(?:code|err_code|error_code)=([A-Za-z][A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*|[A-Za-z][A-Za-z0-9_\-]{2,})"),
    re.compile(r"\b(BGLERR_\w+)\b"),
    re.compile(r"\b([A-Z]{2,}(?:-[A-Z]+)*-\d{2,})\b"),
]
EXC_RX = re.compile(r"\b(?:[a-z_][\w]*\.)*([A-Z]\w*(?:Exception|Error))\b")
KEYWORD_CODES = [
    (re.compile(r"OOMKilled", re.I), "K8S-OOMKILLED"),
    (re.compile(r"CrashLoopBackOff", re.I), "K8S-CRASHLOOP"),
    (re.compile(r"deadlock detected", re.I), "PG-DEADLOCK"),
    (re.compile(r"remaining connection slots", re.I), "PG-CONN-LIMIT"),
    (re.compile(r"canceling statement due to \w+ timeout", re.I), "PG-TIMEOUT"),
    (re.compile(r"maxmemory reached", re.I), "REDIS-MAXMEMORY"),
]
NOISE_RX = re.compile(r"/healthz|/health\b|liveness probe succeeded|/metrics\b", re.I)


# ----------------------------------------------------------------------------- readers
def _get(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _from_json(obj: dict, file: Path, raw: str) -> dict:
    rec = {"source_file": file.name, "source_format": "json", "raw": raw}
    for field, keys in ALIASES.items():
        for k in keys:
            v = _get(obj, k)
            if v is not None and v != "":
                rec[field] = v
                break
    return rec


def _read_json_file(path: Path, stats: dict) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    recs = []
    if text.lstrip().startswith("["):
        try:
            return [_from_json(o, path, json.dumps(o)) for o in json.loads(text)]
        except json.JSONDecodeError:
            pass
    for no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            stats["blank"] += 1
            continue
        try:
            recs.append(_from_json(json.loads(line), path, line))
        except json.JSONDecodeError as e:
            _malformed(stats, path, no, line, f"invalid JSON: {e.msg}")
    return recs


def _malformed(stats: dict, path: Path, line_no: int, line: str, reason: str) -> None:
    """Malformed lines are kept (not silently dropped) so they can be inspected in the dashboard."""
    stats["unparsed"] += 1
    if len(stats["unparsed_samples"]) < 10:
        stats["unparsed_samples"].append(f"{path.name}: {line[:120]}")
    stats["_malformed"].append({"source_file": path.name, "line_no": line_no, "raw_message": line, "reason": reason})


def _text_record(name: str, m: re.Match, line: str, path: Path) -> dict:
    rec = {"source_file": path.name, "source_format": name, "raw": line}
    if name == "logfmt":
        kv = {k: v.strip('"') for k, v in LOGFMT_KV.findall(line)}
        rec.update(timestamp=kv.get("ts"), level=kv.get("level"), service=kv.get("service"), host=kv.get("host"),
                   message=kv.get("msg"), error_code=kv.get("code"), latency_ms=kv.get("latency_ms"))
        return rec
    g = m.groupdict()
    rec.update({k: v for k, v in g.items() if k in ("level", "service", "host", "message", "label") and v})
    if name == "bgl":
        rec.update(timestamp=g["epoch"], resource=g["host"], message=g["message"] or "")
        return rec
    ts = g["ts"]
    if name == "python_logging":
        ts = ts.replace(",", ".")
    elif name == "redis":
        ts = datetime.strptime(ts.split(".")[0], "%d %b %Y %H:%M:%S").isoformat() + "." + (ts.split(".")[1] if "." in ts else "0")
        rec["level"] = REDIS_LEVEL.get(g["sym"], "INFO")
    elif name == "syslog":
        ts = datetime.strptime(f"{config.DEFAULT_YEAR} {ts}", "%Y %b %d %H:%M:%S").isoformat()
        pm = POD_SERVICE.search(g["message"])
        rec["service"] = pm.group(1) if pm else "k8s-node"
    rec["timestamp"] = ts
    return rec


def _read_text_file(path: Path, stats: dict) -> list[dict]:
    recs: list[dict] = []
    preferred = None
    for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            stats["blank"] += 1
            continue
        # the layout that matched the previous line is tried first; "generic" is only a last resort
        parsers = ([p for p in TEXT_PARSERS if p[0] == preferred] if preferred else []) + TEXT_PARSERS
        for name, rx in parsers:
            m = rx.match(line)
            if m:
                if name != "generic":
                    preferred = name
                recs.append(_text_record(name, m, line, path) | {"line_no": no})
                break
        else:
            if recs and CONTINUATION.match(line):
                prev = recs[-1]
                prev["stacktrace"] = (prev.get("stacktrace", "") + "\n" + line).strip()
                prev["raw"] += "\n" + line
                stats["continuation"] += 1
            else:
                _malformed(stats, path, no, line, "no known log layout matched")
    return recs


def read_metrics_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    ts_col = next((cols[c] for c in ("timestamp", "time", "ts", "datetime") if c in cols), df.columns[0])
    out = pd.DataFrame({"timestamp": pd.to_datetime(df[ts_col], utc=True, errors="coerce")})
    out["service"] = df[cols["service"]] if "service" in cols else path.stem
    out["host"] = df[cols["host"]] if "host" in cols else None
    for want, opts in {"cpu_pct": ["cpu_pct", "cpu", "cpu_percent", "cpu_usage"],
                       "mem_pct": ["mem_pct", "mem", "memory", "memory_pct", "mem_percent", "memory_usage"]}.items():
        c = next((cols[o] for o in opts if o in cols), None)
        out[want] = pd.to_numeric(df[c], errors="coerce") if c else np.nan
    return out.dropna(subset=["timestamp"])


def _csv_header(path: Path) -> list[str]:
    with open(path, encoding="utf-8", errors="replace") as f:
        return [c.strip().strip('"').lower() for c in f.readline().split(",")]


def _is_metrics_csv(path: Path) -> bool:
    head = _csv_header(path)
    return any("cpu" in c or "mem" in c for c in head) and "content" not in head


def _is_template_vocab(path: Path) -> bool:
    """Loghub-style template list (EventId, EventTemplate[, Occurrences]) - used for template matching, not as logs."""
    head = set(_csv_header(path))
    return "eventtemplate" in head and "content" not in head


# ----------------------------------------------------------------------------- normalize
def _to_utc(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    is_num = num.notna()
    if is_num.any():
        unit = np.where(num[is_num] > 1e11, "ms", "s")
        ms = num[is_num].where(unit == "ms", num[is_num] * 1000)
        out[is_num] = pd.to_datetime(ms.astype("int64"), unit="ms", utc=True)
    rest = ~is_num & series.notna()
    if rest.any():
        out[rest] = pd.to_datetime(series[rest].astype(str), utc=True, errors="coerce", format="mixed")
    return out


def _extract_code(msg: str, stack: str, status) -> str | None:
    text = f"{msg} {stack}"
    for rx in CODE_RX:
        m = rx.search(text)
        if m:
            return m.group(1)
    for rx, code in KEYWORD_CODES:
        if rx.search(text):
            return code
    m = EXC_RX.search(text)
    if m:
        return m.group(1)
    if status is not None and not pd.isna(status) and int(status) >= 500:
        return f"HTTP-{int(status)}"
    return None


def _latency_from_text(msg: str):
    m = re.search(r"(?:latency|duration|took|in)[=:]?\s*([\d.]+)\s*ms", msg or "", re.I)
    return float(m.group(1)) if m else np.nan


def normalize(recs: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(recs)
    for c in ["timestamp", "service", "host", "level", "message", "error_code", "latency_ms", "status_code",
              "resource", "trace_id", "version", "env", "stacktrace", "label"]:
        if c not in df.columns:
            df[c] = None
    df["timestamp"] = _to_utc(df["timestamp"])
    df["service"] = df["service"].fillna(df["source_file"].str.replace(r"\.(log|txt|json|jsonl)$", "", regex=True))
    df["message"] = df["message"].fillna("").astype(str).str.strip()
    df["stacktrace"] = df["stacktrace"].fillna("").astype(str)
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")
    lat = pd.to_numeric(df["latency_ms"], errors="coerce")
    df["latency_ms"] = lat.fillna(df["message"].map(_latency_from_text))

    df["level_raw"] = df["level"].fillna("").astype(str).str.upper().str.strip()
    lvl = df["level_raw"].map(lambda x: LEVEL_MAP.get(x, "INFO"))
    # messages that carry their own level word (e.g. "FATAL Failed to load ...") or HTTP 5xx override INFO
    lvl = lvl.mask(df["status_code"].ge(500) & lvl.isin(["INFO", "DEBUG"]), "ERROR")
    df["level"] = lvl

    df["error_code"] = [c if isinstance(c, str) and c else _extract_code(m, s, st)
                        for c, m, s, st in zip(df["error_code"], df["message"], df["stacktrace"], df["status_code"])]
    text = df["message"] + " " + df["stacktrace"]
    tags = pd.Series([[] for _ in range(len(df))], index=df.index)
    for tag, rx in EVENT_RULES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            hit = text.str.contains(rx)
        tags = tags.where(~hit, tags.map(lambda t, tag=tag: t + [tag]))
    slow = df["latency_ms"] >= config.SLOW_REQUEST_MS
    tags = tags.where(~slow, tags.map(lambda t: t if "slow" in t else t + ["slow"]))
    df["tags"] = tags.map(lambda t: ",".join(t))
    df["event_type"] = [t.split(",")[0] if t else ("error" if l in ("ERROR", "FATAL") else "normal")
                        for t, l in zip(df["tags"], df["level"])]
    df["is_noise"] = df["message"].str.contains(NOISE_RX) | df["resource"].astype(str).str.contains(NOISE_RX) | (df["level"] == "DEBUG")
    df["resource"] = df["resource"].fillna(df["source_file"])
    # ground-truth labels (Loghub style: "-" = normal, anything else = alert category)
    has_label = df["label"].notna().any()
    lab = df["label"].astype(object).where(df["label"].notna(), None)
    df["label"] = lab.map(lambda v: None if v is None else str(v).strip())
    df["is_alert"] = df["label"].map(lambda v: None if v is None else v not in ("-", "", "0", "normal", "False", "false")) if has_label else None
    # hardware location hierarchy for BGL-style node names (R02-M1-N0-C:J12-U11 -> rack R02, midplane R02-M1)
    loc = df["host"].astype(str).str.extract(r"^(R\d{2})-(M\d)")
    df["rack"] = loc[0]
    df["midplane"] = (loc[0] + "-" + loc[1]).where(loc[0].notna())
    for c in ["service", "host", "resource", "trace_id", "version", "env", "error_code", "label", "rack", "midplane"]:
        df[c] = df[c].astype("string")
    return df


def ingest(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (events, resource_metrics, stats)."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw log folder not found: {raw_dir}")
    stats = {"files": {}, "blank": 0, "unparsed": 0, "continuation": 0, "unparsed_samples": [], "_malformed": []}
    recs, metric_frames, vocab = [], [], []
    files = sorted(p for p in Path(raw_dir).rglob("*") if p.is_file() and p.suffix.lower() in (".log", ".txt", ".json", ".jsonl", ".csv"))
    for p in files:
        if p.name == "incidents_truth.json":
            continue
        before = len(recs)
        if p.suffix.lower() == ".csv":
            if _is_template_vocab(p):
                vdf = pd.read_csv(p)
                ids = vdf["EventId"].astype(str) if "EventId" in vdf.columns else pd.Series([f"T{i + 1}" for i in range(len(vdf))])
                vocab += [[i, t] for i, t in zip(ids, vdf["EventTemplate"].astype(str))]
                stats["files"][p.name] = {"kind": "template list (csv)", "records": len(vdf)}
                continue
            if _is_metrics_csv(p):
                mdf = read_metrics_csv(p)
                metric_frames.append(mdf)
                stats["files"][p.name] = {"kind": "metrics (csv)", "records": len(mdf)}
                continue
            cdf = pd.read_csv(p)
            recs += [_from_json(r, p, json.dumps(r, default=str)) | {"source_format": "csv"} for r in cdf.to_dict("records")]
        elif p.suffix.lower() in (".json", ".jsonl"):
            recs += _read_json_file(p, stats)
        else:
            recs += _read_text_file(p, stats)
        fmts = pd.Series([r["source_format"] for r in recs[before:]]).value_counts().to_dict()
        stats["files"][p.name] = {"kind": "logs", "records": len(recs) - before, "formats": fmts}

    if not recs:
        raise ValueError(f"No log records could be parsed from {raw_dir}. Supported: .log/.txt/.json/.jsonl/.csv "
                         f"({stats['unparsed']} unrecognised lines - see the malformed records).")
    events = normalize(recs).rename(columns={"raw": "raw_message", "is_alert": "is_label_anomaly"})
    n0 = len(events)
    bad_ts = events["timestamp"].isna()
    stats["bad_timestamp"] = int(bad_ts.sum())
    for r in events[bad_ts].itertuples():
        stats["_malformed"].append({"source_file": r.source_file, "line_no": None, "raw_message": r.raw_message,
                                    "reason": "timestamp could not be parsed"})
    events = events[~bad_ts]
    dup = events.duplicated(subset=["timestamp", "service", "host", "raw_message"])  # exact repeated lines only
    stats["duplicates_removed"] = int(dup.sum())
    for r in events[dup].itertuples():
        stats["_malformed"].append({"source_file": r.source_file, "line_no": None, "raw_message": r.raw_message,
                                    "reason": "exact duplicate of an earlier line (removed from analysis)"})
    events = events[~dup].sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    events.insert(0, "log_id", range(len(events)))
    stats["records_in"], stats["events_out"] = n0, len(events)
    stats["template_vocab"] = vocab
    metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame(
        columns=["timestamp", "service", "host", "cpu_pct", "mem_pct"])
    return events, metrics, stats
