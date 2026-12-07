"""Baseline metrics per service per time bucket, computed with DuckDB SQL over the Parquet files."""
from __future__ import annotations

import pandas as pd

from . import config, store

BUCKET_SQL = """
WITH ev AS (
  SELECT *, to_timestamp(floor(epoch(timestamp) / {sec}) * {sec}) AS bucket FROM events WHERE NOT is_noise
), tfirst AS (
  SELECT template_id, min(timestamp) AS first_seen FROM events GROUP BY template_id
)
SELECT ev.service, ev.bucket,
       count(*)                                              AS logs,
       count(*) FILTER (WHERE level IN ('ERROR','FATAL'))     AS errors,
       count(*) FILTER (WHERE level = 'WARN')                AS warns,
       quantile_cont(latency_ms, 0.50)                       AS p50_latency_ms,
       quantile_cont(latency_ms, 0.95)                       AS p95_latency_ms,
       count(*) FILTER (WHERE tags LIKE '%timeout%')          AS timeouts,
       count(*) FILTER (WHERE tags LIKE '%restart%' OR tags LIKE '%oom%') AS restarts,
       count(*) FILTER (WHERE tags LIKE '%slow%')             AS slow_requests,
       count(*) FILTER (WHERE tags LIKE '%resource_pressure%') AS pressure_events,
       count(DISTINCT ev.template_id)                         AS distinct_templates,
       count(DISTINCT ev.template_id) FILTER (WHERE tfirst.first_seen > (SELECT min(timestamp) FROM events) + INTERVAL '{warm} hours'
                                              AND to_timestamp(floor(epoch(tfirst.first_seen) / {sec}) * {sec}) = ev.bucket
                                              AND level IN ('WARN','ERROR','FATAL')) AS new_bad_patterns,
       count(DISTINCT ev.template_id) FILTER (WHERE to_timestamp(floor(epoch(tfirst.first_seen) / {sec}) * {sec}) = ev.bucket) AS new_templates
FROM ev JOIN tfirst USING (template_id)
GROUP BY ALL
"""

RES_SQL = """
SELECT service, to_timestamp(floor(epoch(timestamp) / {sec}) * {sec}) AS bucket,
       avg(cpu_pct) AS cpu_pct, max(cpu_pct) AS cpu_max, avg(mem_pct) AS mem_pct, max(mem_pct) AS mem_max
FROM resource_metrics GROUP BY ALL
"""


def compute_buckets(out_dir=None, bucket_minutes: int | None = None) -> pd.DataFrame:
    bucket_minutes = bucket_minutes or config.BUCKET_MINUTES
    con = store.connect(out_dir or config.PROCESSED_DIR)
    sec = bucket_minutes * 60
    logs = con.execute(BUCKET_SQL.format(sec=sec, warm=config.WARMUP_HOURS)).df()
    try:
        res = con.execute(RES_SQL.format(sec=sec)).df()
    except Exception:
        res = pd.DataFrame(columns=["service", "bucket", "cpu_pct", "cpu_max", "mem_pct", "mem_max"])
    df = logs.merge(res, on=["service", "bucket"], how="outer")
    df["bucket"] = pd.to_datetime(df["bucket"], utc=True)
    for c in ["p50_latency_ms", "p95_latency_ms", "cpu_pct", "cpu_max", "mem_pct", "mem_max"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)  # also covers datasets without CPU/memory metrics

    # complete grid so that silent periods (crashed service = no logs) show up as zero volume
    full = pd.date_range(df["bucket"].min(), df["bucket"].max(), freq=f"{bucket_minutes}min", tz="UTC")
    grid = pd.MultiIndex.from_product([df["service"].dropna().unique(), full], names=["service", "bucket"])
    df = df.set_index(["service", "bucket"]).reindex(grid).reset_index()
    count_cols = ["logs", "errors", "warns", "timeouts", "restarts", "slow_requests", "pressure_events",
                  "distinct_templates", "new_bad_patterns", "new_templates"]
    df[count_cols] = df[count_cols].fillna(0).astype(int)
    df["error_rate"] = (df["errors"] / df["logs"].where(df["logs"] > 0)).fillna(0.0)
    return df.sort_values(["service", "bucket"]).reset_index(drop=True)


def service_baselines(buckets: pd.DataFrame) -> pd.DataFrame:
    """Typical (median) and high (p95) value per service across the whole period."""
    cols = ["logs", "error_rate", "p95_latency_ms", "cpu_pct", "mem_pct"]
    g = buckets.groupby("service")[cols]
    med = g.median().add_suffix("_median")
    hi = g.quantile(0.95).add_suffix("_p95")
    tot = buckets.groupby("service")[["logs", "errors", "warns", "timeouts", "restarts"]].sum().add_prefix("total_")
    return pd.concat([tot, med, hi], axis=1).reset_index()


def to_timeseries(buckets: pd.DataFrame) -> pd.DataFrame:
    """Project the internal bucket table onto the metrics_timeseries data contract.

    new_template_rate = templates first seen in this window / distinct templates in this window
    (0 when the window is empty).
    """
    ts = pd.DataFrame({
        "timestamp": buckets["bucket"],
        "service": buckets["service"],
        "log_count": buckets["logs"].astype(int),
        "error_count": buckets["errors"].astype(int),
        "warn_count": buckets["warns"].astype(int),
        "error_rate": buckets["error_rate"].astype(float).round(4),
        "unique_templates": buckets["distinct_templates"].astype(int),
    })
    denom = buckets["distinct_templates"].where(buckets["distinct_templates"] > 0)
    ts["new_template_rate"] = (buckets["new_templates"] / denom).fillna(0.0).round(4)
    return ts
