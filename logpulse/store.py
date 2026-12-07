"""Structured storage: Parquet files per dataset, a persistent DuckDB database, and SQL data-access helpers.

Files in data/processed/<dataset>/:
  structured_logs.parquet      one row per log line (shared data contract, see README)
  metrics_timeseries.parquet   per service x time window metrics (contract)
  anomalies.parquet / reports/<dataset>/anomalies.json
  malformed_records.parquet    lines that could not be parsed, plus removed duplicates
  logpulse.duckdb              the same tables, queryable with SQL
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd

from . import config

log = logging.getLogger(__name__)

EVENTS = "structured_logs.parquet"
METRICS = "resource_metrics.parquet"
BUCKETS = "service_buckets.parquet"
TIMESERIES = "metrics_timeseries.parquet"
ANOMALIES = "anomalies.parquet"
EVENT_SCORES = "event_scores.parquet"
MALFORMED = "malformed_records.parquet"
DB_FILE = "logpulse.duckdb"

# table name in SQL -> parquet file
TABLES = {"structured_logs": EVENTS, "metrics_timeseries": TIMESERIES, "service_buckets": BUCKETS,
          "resource_metrics": METRICS, "anomalies": ANOMALIES, "event_scores": EVENT_SCORES,
          "malformed_records": MALFORMED}


def save(df: pd.DataFrame, name: str, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    df.to_parquet(p, index=False)
    return p


def load(name: str, out_dir: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(Path(out_dir or config.PROCESSED_DIR) / name)


def connect(out_dir: Path | None = None) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with one view per Parquet file (fast, no locking). `events` is an alias of structured_logs."""
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    for table, f in TABLES.items():
        p = out_dir / f
        if p.exists():
            con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{p.as_posix()}')")
    if (out_dir / EVENTS).exists():
        con.execute("CREATE OR REPLACE VIEW events AS SELECT * FROM structured_logs")
    return con


def build_database(out_dir: Path | None = None) -> Path | None:
    """Materialise every Parquet output into data/processed/<dataset>/logpulse.duckdb (a real, portable DB file)."""
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    path = out_dir / DB_FILE
    tmp = Path("/tmp") / f"logpulse_{out_dir.name}.duckdb" if str(out_dir).startswith("/mnt/") else path
    try:
        if tmp.exists():
            tmp.unlink()
        con = duckdb.connect(str(tmp))
        for table, f in TABLES.items():
            p = out_dir / f
            if p.exists():
                con.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet('{p.as_posix()}')")
        con.close()
        if tmp != path:  # network mounts don't support DuckDB's file locking: build locally, then copy
            path.write_bytes(tmp.read_bytes())
            tmp.unlink()
        return path
    except Exception as exc:  # noqa: BLE001 - the Parquet files remain the source of truth
        log.warning("Could not build %s: %s", path, exc)
        return None


# ----------------------------------------------------------------------------- data-access helpers
def fetch_by_ids(log_ids: Iterable[int], out_dir: Path | None = None,
                 columns: tuple[str, ...] = ("log_id", "timestamp", "service", "level", "message", "raw_message",
                                             "template_id")) -> pd.DataFrame:
    """Exact log records for the given log_ids (used to show and verify evidence)."""
    ids = sorted({int(i) for i in log_ids})
    if not ids:
        return pd.DataFrame(columns=list(columns))
    con = connect(out_dir)
    con.register("_ids", pd.DataFrame({"log_id": ids}))
    cols = ", ".join(f"s.{c}" for c in columns)
    return con.execute(f"SELECT {cols} FROM structured_logs s JOIN _ids USING (log_id) ORDER BY s.log_id").df()


def top_templates(n: int = 20, out_dir: Path | None = None, service: str | None = None,
                  min_level: str | None = None) -> pd.DataFrame:
    """Most frequent templates with counts, services, worst level and first/last seen."""
    where = []
    if service:
        where.append("service = $service")
    if min_level:
        levels = {"WARN": "('WARN','ERROR','FATAL')", "ERROR": "('ERROR','FATAL')", "FATAL": "('FATAL')"}[min_level]
        where.append(f"level IN {levels}")
    sql = f"""
        SELECT template_id, any_value(template_str) AS template_str, count(*) AS log_count,
               string_agg(DISTINCT service, ', ') AS services,
               min(timestamp) AS first_seen, max(timestamp) AS last_seen,
               count(*) FILTER (WHERE level IN ('ERROR','FATAL')) AS error_count
        FROM structured_logs {'WHERE ' + ' AND '.join(where) if where else ''}
        GROUP BY template_id ORDER BY log_count DESC LIMIT {int(n)}"""
    params = {"service": service} if service else {}
    return connect(out_dir).execute(sql, params).df()


def window_counts(window_minutes: int = 60, out_dir: Path | None = None, by_service: bool = True) -> pd.DataFrame:
    """Log, error and warning counts per time window (optionally per service)."""
    sec = int(window_minutes) * 60
    grp = "service, " if by_service else ""
    sql = f"""
        SELECT {grp}to_timestamp(floor(epoch(timestamp) / {sec}) * {sec}) AS window_start,
               count(*) AS log_count,
               count(*) FILTER (WHERE level IN ('ERROR','FATAL')) AS error_count,
               count(*) FILTER (WHERE level = 'WARN') AS warn_count
        FROM structured_logs GROUP BY ALL ORDER BY window_start"""
    return connect(out_dir).execute(sql).df()
