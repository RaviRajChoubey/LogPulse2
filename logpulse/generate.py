"""Synthetic dataset generator.

Creates 3 days of application + infrastructure logs for an e-commerce platform in
several real-world formats (nested JSON, structlog JSON with epoch timestamps,
Python logging, Spring Boot with multi-line stack traces, logfmt, PostgreSQL,
Redis, syslog/kubelet and a CSV of CPU/memory metrics), with 5 injected incidents.
The incident ground truth is written to incidents_truth.json so the detector can
be scored. Delete data/raw/* and drop in the organisers' files to use real data.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import config

START = datetime(2026, 12, 1, tzinfo=timezone.utc)
DAYS = 3
T0 = START.timestamp()
T_END = T0 + DAYS * 86400


def T(day: int, hh: int, mm: int = 0) -> float:
    return (START + timedelta(days=day, hours=hh, minutes=mm)).timestamp()


INCIDENTS = [
    dict(id="INC-1", title="Payment provider (bank-api) timeouts", kind="Error spike + latency creep",
         services=["payment-service", "api-gateway"],
         precursor_start=T(0, 13, 20), start=T(0, 14, 0), end=T(0, 14, 35),
         root_cause="Upstream bank-api degraded; payment calls time out after 5 s, gateway returns 504 on /api/pay."),
    dict(id="INC-2", title="order-service memory leak -> OOMKilled", kind="Memory saturation + restart",
         services=["order-service"],
         precursor_start=T(1, 2, 0), start=T(1, 5, 30), end=T(1, 5, 55),
         root_cause="Heap grows steadily for ~3.5 h (GC pressure warnings), JVM hits OutOfMemoryError, pod OOMKilled and restarted."),
    dict(id="INC-3", title="DB lock contention -> connection pool exhaustion", kind="Latency creep + error spike",
         services=["db-primary", "inventory-service"],
         precursor_start=T(1, 18, 30), start=T(1, 19, 0), end=T(1, 19, 30),
         root_cause="Long-running UPDATEs on stock table hold row locks; inventory-service DB pool exhausted, Postgres hits connection limit."),
    dict(id="INC-4", title="Bad auth-service config deploy -> crash loop", kind="Restarts + error spike",
         services=["auth-service", "api-gateway"],
         precursor_start=T(2, 9, 55), start=T(2, 10, 0), end=T(2, 10, 20),
         root_cause="Release 2.4.0 missing JWT_SECRET; container crash-loops until rolled back to 2.3.9."),
    dict(id="INC-5", title="Redis cache CPU saturation & evictions", kind="Resource saturation + latency",
         services=["cache-redis", "api-gateway"],
         precursor_start=T(2, 15, 40), start=T(2, 16, 0), end=T(2, 17, 15),
         root_cause="Expensive KEYS * scans + maxmemory reached; Redis evicts keys, cache misses push gateway latency up."),
]
INC = {i["id"]: i for i in INCIDENTS}

rng = np.random.default_rng(42)


def ramp(inc_id: str, t: float) -> float:
    """0 before precursor, rises 0->1 during precursor window, 1 during the incident, 0 after."""
    i = INC[inc_id]
    if t < i["precursor_start"] or t > i["end"]:
        return 0.0
    if t >= i["start"]:
        return 1.0
    return (t - i["precursor_start"]) / (i["start"] - i["precursor_start"])


def main_on(inc_id: str, t: float) -> bool:
    i = INC[inc_id]
    return i["start"] <= t <= i["end"]


def diurnal(t: np.ndarray) -> np.ndarray:
    hour = ((t - T0) / 3600.0) % 24
    return 0.55 + 0.45 * np.cos(2 * math.pi * (hour - 8) / 24)  # busiest ~08:00 UTC (13:30 IST)


def arrivals(rate_per_min: float, boost=None) -> np.ndarray:
    minutes = np.arange(T0, T_END, 60.0)
    lam = rate_per_min * diurnal(minutes)
    if boost is not None:
        lam = lam * np.array([boost(m) for m in minutes])
    counts = rng.poisson(lam)
    ts = np.repeat(minutes, counts) + rng.uniform(0, 60, counts.sum())
    return np.sort(ts)


def iso_z(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def lat(median_ms: float, sigma: float = 0.35) -> float:
    return float(rng.lognormal(math.log(median_ms), sigma))


def hexid(n: int = 8) -> str:
    return "".join(rng.choice(list("0123456789abcdef"), n))


def pick(p: float) -> bool:
    return rng.random() < p


# --------------------------------------------------------------------------- api-gateway (nested JSON lines)
ROUTES = [("/api/orders", "order-service", 0.28), ("/api/pay", "payment-service", 0.12),
          ("/api/login", "auth-service", 0.15), ("/api/inventory", "inventory-service", 0.18),
          ("/api/products", "cache-redis", 0.17), ("/healthz", "api-gateway", 0.10)]


def gen_gateway() -> list[str]:
    lines = []
    probs = np.array([r[2] for r in ROUTES]); probs /= probs.sum()
    for t in arrivals(16):
        path, upstream, _ = ROUTES[rng.choice(len(ROUTES), p=probs)]
        method = "POST" if path in ("/api/pay", "/api/login") else "GET"
        latency, status = lat(45), 200
        if path == "/healthz":
            latency = lat(2, 0.2)
        if path == "/api/pay":
            latency = lat(220) * (1 + 4 * ramp("INC-1", t))
            if main_on("INC-1", t) and pick(0.55):
                status, latency = 504, 5000 + lat(30)
        if path == "/api/orders":
            r = ramp("INC-2", t)
            latency *= 1 + 1.5 * r
            if T(1, 5, 40) <= t <= T(1, 5, 52) and pick(0.7):
                status = 502
        if path == "/api/inventory":
            latency *= 1 + 8 * ramp("INC-3", t)
            if main_on("INC-3", t) and pick(0.35):
                status = 500
        if path == "/api/login" and main_on("INC-4", t) and pick(0.7):
            status, latency = 503, lat(8)
        if path != "/healthz":
            latency *= 1 + 2.5 * ramp("INC-5", t)
            if path == "/api/products" and main_on("INC-5", t) and pick(0.06):
                status = 503
        if status == 200 and path == "/api/login" and pick(0.03):
            status = 401
        if status == 200 and pick(0.002):
            status = 500  # background noise
        level = "error" if status >= 500 else ("warn" if status >= 400 else "info")
        rec = {"@timestamp": iso_z(t), "service": "api-gateway", "level": level, "host": f"gw-0{rng.integers(1, 3)}",
               "env": "prod", "version": "1.8.2",
               "http": {"method": method, "path": path, "status": int(status), "latency_ms": round(latency, 1)},
               "upstream": upstream, "trace_id": hexid(16),
               "message": f"{method} {path} {status} in {latency:.0f}ms"}
        lines.append(json.dumps(rec))
    return lines


# --------------------------------------------------------------------------- order-service (structlog JSON, epoch ms)
def gen_order() -> list[str]:
    lines = []
    oom_at, restart_at = T(1, 5, 45), T(1, 5, 48)
    for t in arrivals(9):
        if oom_at <= t < restart_at:
            continue  # pod is dead
        r = ramp("INC-2", t)
        rec = {"timestamp": int(t * 1000), "svc": "order-service", "pod": "order-service-7f9c-x2k4p",
               "version": "3.1.0", "severity": "INFO", "duration_ms": round(lat(60) * (1 + 2 * r), 1), "err_code": None}
        if r > 0 and t < oom_at and pick(0.05 + 0.4 * r):
            rec.update(severity="WARNING", event=f"GC overhead high: pause_ms={int(200 + 1800 * r + lat(50))} heap_used_pct={int(55 + 43 * r)}")
        elif T(1, 5, 38) <= t < oom_at and pick(0.5):
            rec.update(severity="ERROR", event="java.lang.OutOfMemoryError: Java heap space", err_code="ORD-500")
        elif pick(0.004):
            rec.update(severity="ERROR", event=f"Failed to publish order event order_id={rng.integers(10**6, 10**7)} to kafka, will retry", err_code="ORD-503")
        elif pick(0.5):
            rec.update(event=f"Order created order_id={rng.integers(10**6, 10**7)} items={rng.integers(1, 6)}")
        else:
            rec.update(event=f"Order fetched order_id={rng.integers(10**6, 10**7)}")
        lines.append(json.dumps(rec))
    lines.append(json.dumps({"timestamp": int(restart_at * 1000 + 3000), "svc": "order-service", "pod": "order-service-7f9c-m8q2z",
                             "version": "3.1.0", "severity": "INFO", "event": "Application started in 11.8 seconds", "duration_ms": None, "err_code": None}))
    lines.sort(key=lambda s: json.loads(s)["timestamp"])
    return lines


# --------------------------------------------------------------------------- payment-service (Spring Boot text + stack traces)
def gen_payment() -> list[str]:
    lines = []
    boost = lambda m: 1.8 if main_on("INC-1", m) else 1.0
    for t in arrivals(6, boost):
        r = ramp("INC-1", t)
        thread = f"http-nio-8080-exec-{rng.integers(1, 20)}"
        pre = f"{iso_z(t)}  {{lvl}} 1 --- [{thread}] "
        if main_on("INC-1", t) and pick(0.5):
            lines.append(pre.format(lvl="ERROR") + f"c.shop.payment.BankClient          : Timeout calling bank-api after 5000ms code=PAY-504 txn={hexid()}")
            if pick(0.4):
                lines += ["java.net.SocketTimeoutException: Read timed out",
                          "\tat java.base/java.net.SocketInputStream.socketRead0(Native Method)",
                          "\tat com.shop.payment.BankClient.authorize(BankClient.java:88)",
                          "\tat com.shop.payment.PaymentService.charge(PaymentService.java:54)"]
        elif main_on("INC-1", t) and pick(0.15):
            lines.append(pre.format(lvl=" WARN") + "c.shop.payment.CircuitBreaker      : Circuit breaker OPEN for bank-api, failing fast")
        elif pick(0.01 + 0.3 * r):
            lines.append(pre.format(lvl=" WARN") + f"c.shop.payment.BankClient          : Slow response from bank-api latency={lat(900) * (1 + 3 * r):.0f}ms, retrying attempt=2")
        elif pick(0.003):
            lines.append(pre.format(lvl="ERROR") + f"c.shop.payment.PaymentController   : Card declined txn={hexid()} code=PAY-402")
        else:
            lines.append(pre.format(lvl=" INFO") + f"c.shop.payment.PaymentController   : Payment authorized txn={hexid()} amount={rng.uniform(100, 9000):.2f} currency=INR latency={lat(180) * (1 + 2 * r):.0f}ms")
    return lines


# --------------------------------------------------------------------------- auth-service (Python logging text)
def gen_auth() -> list[str]:
    lines = []
    for t in arrivals(8, lambda m: 0.25 if main_on("INC-4", m) else 1.0):
        ts = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        pod = "auth-service-6d9f-q7w2e"
        pre = f"{ts} {{lvl}} [auth-service] [pod={pod}] "
        if main_on("INC-4", t):
            msg = rng.choice(["FATAL Failed to load signing key: KeyError 'JWT_SECRET' code=AUTH-500",
                              "ERROR Token validation failed: signing key unavailable code=AUTH-500",
                              "INFO Shutting down worker (exit code 1)"])
            lvl, rest = msg.split(" ", 1)
            lines.append(pre.format(lvl=lvl) + rest)
        elif pick(0.03):
            lines.append(pre.format(lvl="WARNING") + f"Login failed for user={rng.integers(10000, 99999)}: invalid password code=AUTH-401")
        elif pick(0.01):
            lines.append(pre.format(lvl="DEBUG") + f"Cache hit for session {hexid(12)}")
        else:
            lines.append(pre.format(lvl="INFO") + f"Login succeeded for user={rng.integers(10000, 99999)} in {lat(35):.0f}ms")
    for t, m in [(T(2, 9, 55), "INFO Configuration reloaded version=2.4.0 (deploy #482)"),
                 (T(2, 10, 21), "INFO Configuration rolled back version=2.3.9 (deploy #483)")]:
        ts = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        lvl, rest = m.split(" ", 1)
        lines.append(f"{ts} {lvl} [auth-service] [pod=auth-service-6d9f-q7w2e] {rest}")
    lines.sort()
    return lines


# --------------------------------------------------------------------------- inventory-service (logfmt)
def gen_inventory() -> list[str]:
    lines = []
    for t in arrivals(8):
        r = ramp("INC-3", t)
        l = lat(25) * (1 + 10 * r)
        base = f"ts={iso_z(t)} service=inventory-service host=inv-01 "
        if main_on("INC-3", t) and pick(0.45):
            lines.append(base + f'level=error msg="DB connection pool exhausted (active=50/50, waited 3000ms)" code=DB-POOL-01 latency_ms={3000 + l:.0f}')
        elif l > 150 and pick(0.7):
            lines.append(base + f'level=warn msg="Slow DB query on stock table" latency_ms={l:.0f}')
        elif pick(0.003):
            lines.append(base + f'level=error msg="Stock sync failed for sku_{rng.integers(100, 999)}" code=INV-409 latency_ms={l:.0f}')
        else:
            act = rng.choice(["Stock reserved", "Stock checked", "Stock released"])
            lines.append(base + f'level=info msg="{act} for sku_{rng.integers(100, 999)}" latency_ms={l:.0f}')
    return lines


# --------------------------------------------------------------------------- db-primary (PostgreSQL)
def gen_postgres() -> list[str]:
    lines = []
    for t in arrivals(5, lambda m: 3.0 if ramp("INC-3", m) > 0 else 1.0):
        r = ramp("INC-3", t)
        ts = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        pre = f"{ts} UTC [{rng.integers(1000, 9999)}] "
        if main_on("INC-3", t) and pick(0.25):
            lines.append(pre + rng.choice(["FATAL:  remaining connection slots are reserved for non-replication superuser connections",
                                           "ERROR:  canceling statement due to lock timeout",
                                           "ERROR:  deadlock detected"]))
        elif r > 0 and pick(0.3 + 0.5 * r):
            if pick(0.5):
                lines.append(pre + f"LOG:  duration: {lat(400) * (1 + 6 * r):.3f} ms  statement: UPDATE stock SET qty = qty - $1 WHERE sku = $2")
            else:
                lines.append(pre + f"LOG:  process {rng.integers(1000, 9999)} still waiting for ShareLock on transaction {rng.integers(10**5, 10**6)} after {1000 * (1 + r):.3f} ms")
        elif pick(0.02):
            lines.append(pre + f"LOG:  checkpoint complete: wrote {rng.integers(100, 5000)} buffers")
        else:
            lines.append(pre + f"LOG:  duration: {lat(3):.3f} ms  statement: SELECT qty FROM stock WHERE sku = $1")
    return lines


# --------------------------------------------------------------------------- cache-redis
def gen_redis() -> list[str]:
    lines = []
    for t in arrivals(0.6, lambda m: 25.0 if ramp("INC-5", m) > 0 else 1.0):
        d = datetime.fromtimestamp(t, tz=timezone.utc)
        ts = d.strftime("%d %b %Y %H:%M:%S.") + f"{d.microsecond // 1000:03d}"
        r = ramp("INC-5", t)
        if r > 0 and pick(0.4 + 0.4 * r):
            sym, msg = "#", rng.choice([f"WARNING: maxmemory reached, evicting keys (evicted={rng.integers(100, 5000)})",
                                         f"Slowlog: command KEYS * took {lat(800) * (1 + r):.0f} ms",
                                         "Client id=" + str(rng.integers(100, 999)) + " closed for overcoming of output buffer limits"])
        else:
            sym, msg = "*", rng.choice(["100 changes in 300 seconds. Saving...", "Background saving started by pid " + str(rng.integers(100, 999)),
                                         "DB saved on disk", "Background saving terminated with success"])
        lines.append(f"1:M {ts} {sym} {msg}")
    return lines


# --------------------------------------------------------------------------- kubernetes / syslog
def gen_k8s() -> list[str]:
    ev = []

    def add(t, host, proc, msg):
        d = datetime.fromtimestamp(t, tz=timezone.utc)
        ev.append((t, f"{d.strftime('%b %d %H:%M:%S')} {host} {proc}: {msg}"))

    for t in np.arange(T0, T_END, 1800):  # periodic benign noise
        add(t + rng.uniform(0, 600), f"node-{rng.integers(1, 4)}", "kubelet[1123]", "Liveness probe succeeded for pod/api-gateway-5d8c-h2k9q")
        if pick(0.2):
            add(t + rng.uniform(0, 600), f"node-{rng.integers(1, 4)}", "kubelet[1123]", "Successfully pulled image registry.local/shop/catalog:1.4.2")
    add(T(1, 5, 45), "node-2", "kubelet[1123]", "Container order-service in pod/order-service-7f9c-x2k4p was OOMKilled (exit code 137)")
    add(T(1, 5, 46), "node-2", "kubelet[1123]", "Back-off restarting failed container in pod/order-service-7f9c-x2k4p")
    add(T(1, 5, 48), "node-2", "kubelet[1123]", "Started container order-service in pod/order-service-7f9c-m8q2z")
    add(T(2, 9, 55), "node-1", "kube-controller[880]", "Deployment auth-service rolled out version 2.4.0 pod/auth-service-6d9f-q7w2e")
    for k in range(10):
        add(T(2, 10, 0) + k * 120, "node-1", "kubelet[1123]", "Back-off restarting failed container auth-service in pod/auth-service-6d9f-q7w2e (CrashLoopBackOff)")
        add(T(2, 10, 0) + k * 120 + 30, "node-1", "kubelet[1123]", "Readiness probe failed for pod/auth-service-6d9f-q7w2e: HTTP 503")
    add(T(2, 10, 21), "node-1", "kube-controller[880]", "Deployment auth-service rolled back to version 2.3.9 pod/auth-service-6d9f-q7w2e")
    for k in range(6):
        add(T(2, 16, 5) + k * 600, "node-3", "kernel", "CPU throttling detected for pod/cache-redis-0a1b-r3d1s (cfs_throttled_periods=4123)")
    ev.sort()
    return [e[1] for e in ev]


# --------------------------------------------------------------------------- resource metrics (CSV)
METRIC_HOSTS = {"api-gateway": "gw-01", "auth-service": "auth-service-6d9f-q7w2e", "order-service": "order-service-7f9c-x2k4p",
                "payment-service": "pay-01", "inventory-service": "inv-01", "db-primary": "pg-01", "cache-redis": "redis-01"}


def gen_metrics() -> list[str]:
    rows = ["timestamp,host,service,cpu_pct,mem_pct"]
    base = {"api-gateway": (35, 42), "auth-service": (20, 38), "order-service": (30, 48), "payment-service": (25, 45),
            "inventory-service": (22, 40), "db-primary": (40, 62), "cache-redis": (18, 55)}
    for m in np.arange(T0, T_END, 60.0):
        d = float(diurnal(np.array([m]))[0])
        for svc, (cpu0, mem0) in base.items():
            cpu = cpu0 * (0.6 + 0.6 * d) + rng.normal(0, 3)
            mem = mem0 + rng.normal(0, 1.5)
            if svc == "payment-service":
                cpu += 15 * ramp("INC-1", m)
            if svc == "order-service":
                if INC["INC-2"]["precursor_start"] <= m < T(1, 5, 45):
                    mem = 48 + 50 * (m - INC["INC-2"]["precursor_start"]) / (T(1, 5, 45) - INC["INC-2"]["precursor_start"]) + rng.normal(0, 1)
                    cpu += 25 * ramp("INC-2", m)
                elif T(1, 5, 45) <= m < T(1, 5, 48):
                    continue  # no scrape while dead
            if svc == "db-primary":
                cpu += 45 * ramp("INC-3", m)
            if svc == "inventory-service":
                cpu += 15 * ramp("INC-3", m)
            if svc == "auth-service" and main_on("INC-4", m):
                cpu, mem = rng.uniform(0, 80), rng.uniform(5, 30)
            if svc == "cache-redis":
                cpu += 75 * ramp("INC-5", m)
                mem += 40 * ramp("INC-5", m)
            if svc == "api-gateway":
                cpu += 20 * ramp("INC-5", m)
            ts = datetime.fromtimestamp(m, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            rows.append(f"{ts},{METRIC_HOSTS[svc]},{svc},{min(max(cpu, 0), 100):.1f},{min(max(mem, 0), 100):.1f}")
    return rows


def add_noise(lines: list[str]) -> list[str]:
    """A few duplicates, blank lines and truncated garbage, like real log shipping."""
    out = []
    for ln in lines:
        out.append(ln)
        if pick(0.001):
            out.append(ln)  # duplicate
        if pick(0.0005):
            out.append("")
        if pick(0.0003):
            out.append(ln[: len(ln) // 3])  # truncated write
    return out


def generate(out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or config.raw_dir("synthetic"))
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "api-gateway.jsonl": gen_gateway(),
        "order-service.json": gen_order(),
        "payment-service.log": gen_payment(),
        "auth-service.log": gen_auth(),
        "inventory-service.log": gen_inventory(),
        "db-primary.log": gen_postgres(),
        "cache-redis.log": gen_redis(),
        "k8s-node-syslog.log": gen_k8s(),
    }
    counts = {}
    for name, lines in files.items():
        lines = add_noise(lines) if not name.startswith("k8s") else lines
        (out_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[name] = len(lines)
    metrics = gen_metrics()
    (out_dir / "node-metrics.csv").write_text("\n".join(metrics) + "\n", encoding="utf-8")
    counts["node-metrics.csv"] = len(metrics) - 1
    truth = [{**i, **{k: datetime.fromtimestamp(i[k], tz=timezone.utc).isoformat() for k in ("precursor_start", "start", "end")}}
             for i in INCIDENTS]
    (out_dir / "incidents_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate the synthetic LogPulse dataset")
    ap.add_argument("--out", type=Path, default=config.raw_dir("synthetic"))
    a = ap.parse_args()
    for f, n in generate(a.out).items():
        print(f"{f:28s} {n:>8,d} lines")
