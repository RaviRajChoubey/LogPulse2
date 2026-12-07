# LogPulse – Predictive Incident Intelligence

LogPulse turns raw logs into structured data, per-service metrics, evidence-backed anomaly windows and verified
findings. Machine learning and statistics do the detecting. A language model, when one is configured, only rewords
findings, and a verification step rejects any wording that adds facts the detectors did not produce.

## Run it

Python 3.11 is required (Drain3 does not build on 3.13).

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m logpulse.pipeline                      # BGL dataset in data/raw/bgl (about 15 s)
python -m logpulse.pipeline --dataset synthetic  # optional synthetic demo with 5 injected incidents
streamlit run app.py                             # dashboard at http://localhost:8501
python -m pytest                                 # 23 tests (about 25 s)
```

Optional Claude wording for the findings: `ant auth login` and set `LOGPULSE_LLM=on`, or set `ANTHROPIC_API_KEY`.
Without either, the offline templates are used and everything else works the same. `LOGPULSE_LLM=off` forces offline.

Other entry points:

```bash
python -m logpulse.pipeline --dataset mydata --raw /path/to/logs     # any folder of supported log files
python slice_loghub.py data/raw/bgl/BGL_2k.log --out data/slices/bgl --lines 300   # normal / error-heavy / high-volume slices
```

## Architecture and data flow

```
data/raw/<dataset>/*                    raw logs (+ optional template list, metrics CSV)
   │
   ▼  IngestionAgent ─────── format-specific parsers, masking, Drain3 templates, duplicates and malformed lines kept aside
data/processed/<dataset>/structured_logs.parquet, malformed_records.parquet
   │
   ▼  PatternAnalysisAgent ── frequent, rare, new and bursting templates           → reports/<dataset>/patterns.json
   ▼  LogAnalysisAgent ───── window metrics, detectors, event scorer, evaluation    → metrics_timeseries.parquet,
   │                                                                                  anomalies.json, logpulse.duckdb,
   │                                                                                  reports/<dataset>/findings.{md,json}
   ▼  AnomalyAnalysisAgent ── fact sheet per suspicious window, explanation and action (offline or Claude)
   ▼  EvidenceVerificationAgent ── ids exist, numbers/timestamps/quotes come from facts → reports/<dataset>/day1_insights.json
   │
   ▼  app.py (Streamlit) reads only these files
```

The five agents share one `LogPulseState` and run as a LangGraph `StateGraph` (a sequential runner is used if
LangGraph is not installed). Each agent is a `state -> partial update` callable in `logpulse/agents/`. Correlation,
prediction and advisor agents append to `AGENTS` in `logpulse/pipeline.py`.

## Data contracts

`structured_logs.parquet`: `log_id, timestamp, dataset, service, level, message, raw_message, template_id,
template_str, parameters, event_id, is_label_anomaly` followed by extra fields (`host, rack, midplane, label,
level_raw, source_file, source_format, line_no, tags, ...`). Missing fields stay null and `raw_message` is the line
exactly as read.

`metrics_timeseries.parquet`: `timestamp, service, log_count, error_count, warn_count, error_rate, unique_templates,
new_template_rate` per service and window (60 min for BGL, 5 min for the synthetic data, configurable).
`new_template_rate` = templates first seen in the window / distinct templates in the window.

`anomalies.json`: `anomaly_id, service, window_start, window_end, anomaly_type, is_benign_noise, severity_score,
summary, evidence_log_ids, metric_delta` plus `severity, score_breakdown, detectors, confirmed_alert_lines`.

`day1_insights.json`: `finding_id, title, service, severity, explanation, evidence_log_ids, metric_delta,
recommended_action, confidence` plus `status, anomaly_id, window_start, window_end, wording_source, verification`.

Query helpers in `logpulse/store.py`: `fetch_by_ids()`, `top_templates()`, `window_counts()`, `connect()` (DuckDB views
over the Parquet files) and `build_database()` (writes `logpulse.duckdb`).

## Algorithms and why

| Stage | Method | Why |
|---|---|---|
| Parsing | One regex per known layout (BGL, Python logging, Spring Boot, logfmt, PostgreSQL, Redis, syslog, JSON, CSV) | Exact fields per format; unknown lines go to `malformed_records.parquet` instead of being dropped |
| Templates | Regex masking (timestamps, IPs, BGL node ids, paths, hex, ids, numbers), then Drain3 (`sim_th` 0.5, depth 4) | Grouping accuracy 97.8% against the official BGL template list; settings chosen by a sweep over `sim_th` 0.3–0.7 and depth 3–5 |
| Window metrics | DuckDB SQL over Parquet | Fast, and the same SQL runs on the full 4.7M-line BGL |
| Window detectors | Rolling MAD z-score per metric, hard thresholds, trend (slope with R² ≥ 0.7), IsolationForest on the window profile, new WARN/ERROR template | MAD is robust to the spikes it is looking for; IsolationForest catches unusual combinations; trends give early warning |
| Benign-noise filter | A window with no line the event scorer flags and no restart, crash, OOM or timeout event drops one severity band and is marked `is_benign_noise` | A busy window is not an incident by itself |
| Severity | 0–100 score: 12 per detector, 5 per metric, signal strength, 15 for a hard failure, persistence, WARN/ERROR volume, failure lines; High ≥ 65, Medium ≥ 40 | Every point is listed in `score_breakdown`, so the label can be explained |
| Event scorer | Weighted severity (0.35), failure terms (0.45), burst on the same node (0.10), rarity (0.10); damped ×0.3 for register dumps, recovered events and user job errors | Explains each line ("FATAL level; failure term 'interrupt'") and beat every other method on held-out data |
| Compared, not used for decisions | Rolling mean/std z, EWMA control chart, CUSUM change point, supervised logistic regression | Reported in Model Performance. On sparse BGL windows the single-metric methods score F1 ≤ 0.25 |
| Seasonal baseline | Not used | 2,000 lines over seven months leave most hours empty, so there is no daily profile to learn |

## Evaluation (BGL_2k, 143 labelled alert lines out of 2,000)

Labels come from the first BGL field (`-` = normal) and are used only for scoring. Lines are split by time: the first
1,000 lines (96 alerts) are the development half and the last 1,000 lines (47 alerts) are held out. IsolationForest,
the logistic regression and the CUSUM reference are fitted on the development half only.

Event level (each line):

| Method | F1 full | Precision held-out | Recall held-out | F1 held-out | FPR held-out | Incidents caught held-out |
|---|---|---|---|---|---|---|
| Severity rule (FATAL/SEVERE) | 0.58 | 35% | 100% | 0.52 | 9.2% | 33/33 |
| Keyword grep | 0.33 | 10% | 85% | 0.17 | 39.7% | 30/33 |
| IsolationForest (dev-fitted) | 0.25 | 6% | 100% | 0.12 | 72.8% | 33/33 |
| Logistic regression (trained on dev labels) | 0.90 | 100% | 49% | 0.66 | 0.0% | 17/33 |
| **LogPulse event scorer** | **0.92** | **66%** | **100%** | **0.80** | **2.5%** | **33/33** |

Window level (463 non-empty 60-minute service windows, 49 contain an alert):

| Method | Precision | Recall | F1 | FPR | F1 held-out |
|---|---|---|---|---|---|
| Rolling z-score (mean/std) | 47% | 14% | 0.22 | 1.9% | 0.05 |
| Rolling MAD z-score | 53% | 16% | 0.25 | 1.7% | 0.00 |
| EWMA control chart | 50% | 12% | 0.20 | 1.5% | 0.00 |
| CUSUM change point | 54% | 14% | 0.23 | 1.5% | 0.00 |
| IsolationForest (dev-fitted) | 31% | 100% | 0.48 | 26.1% | 0.46 |
| **LogPulse ensemble** | **63%** | **63%** | **0.63** | **4.4%** | **0.55** |

Detection latency: alert lines of one service less than an hour apart form one incident. The scorer flags the first
line of all 33 held-out incidents, so its median latency is 0 seconds.

**Caveat.** The scorer's failure-term and damping rules were written after reading all 2,000 labelled lines, so both
its full and held-out numbers are optimistic. Expect lower scores on unseen BGL data. The full methodology is in the
docstring of `logpulse/evaluation.py` and in the Model Performance section of the dashboard. When a dataset has no
label column, no precision, recall or F1 is reported.

## Dataset notes

BGL mapping: Component (KERNEL, APP, MMCS, DISCOVERY, HARDWARE) → `service`; node `R02-M1-N0-C:J12-U11` → `host`,
`rack`, `midplane`; FATAL/SEVERE/ERROR/WARNING/INFO → `level` (original kept in `level_raw`); first field → `label`,
`is_label_anomaly`. `BGL_templates.csv` supplies the official `event_id`; the pre-parsed Loghub CSVs are kept in
`data/reference/bgl/`.

Adding HDFS, OpenStack or another format: put the files in `data/raw/<name>/`, add one regex to `TEXT_PARSERS` in
`logpulse/ingest.py` (named groups `ts`, `level`, `service`, `host`, `message`, optional `label`), map its label field
in `normalize()` if it has one, and add an entry to `DATASETS` in `logpulse/config.py` or `logpulse.toml`. No HDFS or
OpenStack data is included, so those loaders are not written yet. HDFS labels are per block, not per line, so its
evaluation would need a block-level variant of `evaluation.py`.

## Configuration

`logpulse.toml` overrides the defaults in `logpulse/config.py`: datasets and window sizes, Drain3 settings, detector
thresholds, hold-out fraction and the Claude model (`claude-opus-5-5`) and number of findings to reword.
`LOGPULSE_DATASET`, `LOGPULSE_LLM` and `LOGPULSE_LOG_LEVEL` are read from the environment.

## Project layout

```
app.py                       Streamlit dashboard (8 sections)
slice_loghub.py              normal / error-heavy / high-volume slices of a Loghub file
logpulse.toml                configuration overrides
logpulse/
  config.py                  settings and dataset paths
  ingest.py                  format-specific parsers, normalisation, duplicates, malformed records
  templates.py               masking, Drain3 (built-in fallback), grouping accuracy
  store.py                   Parquet + DuckDB, fetch_by_ids / top_templates / window_counts
  metrics.py                 window metrics (SQL) and the metrics_timeseries contract
  detectors.py               MAD z-score, thresholds, trend, IsolationForest
  anomalies.py               windows → anomaly episodes, severity, benign-noise filter, anomalies.json
  event_scoring.py           per-line risk score and label comparison
  evaluation.py              hold-out split, method comparison, FPR, latency
  verification.py            evidence rules used by the verification agent
  llm_client.py              optional Claude wording, offline when unavailable
  pipeline.py                LangGraph wiring and CLI
  agents/                    ingestion, pattern, log analysis, anomaly analysis, evidence verification
tests/                       pytest suite
data/raw, data/reference     input data;  data/processed, reports: outputs (re-created by the pipeline)
```

## Known limitations

- The Claude path is implemented but was not called during testing because no API key was available. Its rejection
  logic was tested with a fake model that invents numbers and claims confirmation. Gemini is not wired in.
- The event scorer's rules were tuned on the same 2,000 lines they are evaluated on (see the caveat above).
- Single-metric window detectors find almost nothing on BGL_2k because most hourly windows hold zero to three lines.
  They are kept because they matter on dense logs such as the synthetic data.
- Only BGL and the synthetic formats have loaders. HDFS and OpenStack need one parser each (see above).
- `logpulse.duckdb` is built in a temporary folder and copied, because network drives do not support DuckDB's file
  locking.
