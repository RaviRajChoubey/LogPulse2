# LogPulse – analysis findings

## 1. Dataset explored
- **2,000 events** from **5 services**, 2005-06-03 22:42 → 2006-01-03 15:13 UTC
- Files: `BGL_2k.log` (2,000, bgl), `BGL_templates.csv` (377, template list (csv))
- Cleaning: 0 duplicates removed, 0 unparseable lines dropped, 0 stack-trace lines merged; 105 distinct log templates

## 2. Key patterns
**Most frequent WARN/ERROR templates**

| service | template | count |
|---|---|---|
| KERNEL | `data TLB error interrupt` | 60 |
| MMCS | `idoproxydb hit ASSERT condition: ASSERT expression=<NUM> Source file=idotransportmgr.cpp S` | 35 |
| KERNEL | `data storage interrupt` | 30 |
| APP | `ciod: Error loading <*> invalid or missing program image, No such file or directory` | 21 |
| KERNEL | `instruction address: <HEX>` | 20 |
| APP | `ciod: Error loading <PATH>: invalid or missing program image, Permission denied` | 19 |
| APP | `ciod: LOGIN <*> failed: No such file or directory` | 18 |
| APP | `ciod: Error loading <PATH>: invalid or missing program image, Exec format error` | 17 |
| KERNEL | `program interrupt: <*> <*>` | 13 |
| APP | `ciod: Error reading message prefix on CioStream socket to <IP>, <*> <*> <*> <*>` | 12 |

**Key events:** hardware_fault ×222, network ×48, storage ×14, timeout ×9, crash ×9, connection ×4, restart ×2

## 3. Alerts found line-by-line (169 of 2,000 lines flagged by the event scorer)

| component | alert pattern | lines | nodes | first → last seen | why |
|---|---|---|---|---|---|
| KERNEL | `data TLB error interrupt` | 60 | 1 | 2005-06-12 → 2005-06-12 | FATAL level; failure term 'tlb error interrupt' |
| KERNEL | `data storage interrupt` | 30 | 30 | 2005-06-14 → 2005-06-14 | FATAL level; failure term 'data storage interrupt' |
| APP | `ciod: Error reading message prefix on CioStream socket to <IP>, <*> <*> <*> <*>` | 12 | 12 | 2005-11-21 → 2005-12-15 | FATAL level; failure term 'error reading'; rare pattern |
| APP | `ciod: Error reading message prefix after LOAD_MESSAGE on CioStream socket to <IP` | 9 | 9 | 2005-08-15 → 2005-10-16 | FATAL level; failure term 'error reading'; rare pattern |
| KERNEL | `Lustre mount FAILED : <*> : point <PATH>` | 9 | 9 | 2005-09-01 → 2005-09-13 | FATAL level; failure term 'failed'; rare pattern |
| KERNEL | `Kernel detected <NUM> integer alignment exceptions (<NUM>) iar <HEX>, dear <HEX>` | 9 | 9 | 2005-12-03 → 2005-12-07 | failure term 'exception'; rare pattern |
| KERNEL | `MACHINE CHECK DCR read timeout (mc=e08x iar <HEX> lr <HEX>)` | 7 | 1 | 2005-11-21 → 2005-11-21 | failure term 'timeout'; rare pattern |
| KERNEL | `rts: kernel terminated for reason <NUM>` | 6 | 6 | 2005-08-16 → 2005-11-16 | FATAL level; failure term 'terminated'; rare pattern |
| DISCOVERY | `Node card is not fully functional` | 6 | 6 | 2005-06-28 → 2005-12-06 | WARNING level; failure term 'not fully functional'; rare pattern |
| KERNEL | `Error receiving packet on tree network, expecting type <NUM> instead of type <NU` | 5 | 5 | 2005-10-28 → 2005-11-16 | FATAL level; failure term 'error receiving'; rare pattern |
| APP | `ciod: failed to read message prefix on control stream (CioStream socket to <IP>` | 3 | 3 | 2005-06-04 → 2005-06-16 | FATAL level; failure term 'failed'; rare pattern |
| APP | `ciod: Error reading message prefix on CioStream socket to <IP>, Connection timed` | 2 | 2 | 2005-11-21 → 2005-11-21 | FATAL level; failure term 'error reading'; rare pattern |

**Hardware hotspots (alert lines):** racks R30 ×61, R26 ×8, R04 ×5, R01 ×5, R05 ×5, R63 ×5, R27 ×4, R12 ×4

**Noisiest nodes:** `R30-M0-N9-C:J16-U01` ×60, `R26-M0-N0-I:J18-U11` ×7, `R04-M1-N4-I:J18-U11` ×1, `R27-M1-N4-I:J18-U01` ×1, `R10-M1-N5-C:J15-U11` ×1

**Biggest alert bursts (same node, same pattern, same day):**
- 2005-06-12 · `R30-M0-N9-C:J16-U01` · data TLB error interrupt – 60 lines
- 2005-11-21 · `R26-M0-N0-I:J18-U11` · MACHINE CHECK DCR read timeout (mc=e08x iar <HEX> lr <HEX>) – 7 lines
- 2005-06-04 · `R27-M1-N4-I:J18-U01` · ciod: failed to read message prefix on control stream (CioStream socke – 1 lines
- 2005-06-04 · `R04-M1-N4-I:J18-U11` · ciod: failed to read message prefix on control stream (CioStream socke – 1 lines
- 2005-06-14 · `R01-M1-NA-C:J09-U01` · data storage interrupt – 1 lines

## 4. Baselines (per 60-min window, median)

| service | logs | error rate | p95 latency ms | CPU % | mem % |
|---|---|---|---|---|---|
| APP | 0 | 0.00% | - | - | - |
| DISCOVERY | 0 | 0.00% | - | - | - |
| HARDWARE | 0 | 0.00% | - | - | - |
| KERNEL | 0 | 0.00% | - | - | - |
| MMCS | 0 | 0.00% | - | - | - |

## 5. Top anomaly windows (37 high/medium of 114 total)

### A-01 · High · KERNEL · Error spike
**Window:** 2005-06-12 00:00 → 07:00 UTC (420 min) · **Detectors:** iforest, threshold, zscore · **Score:** 100.0

Error spike on KERNEL between Jun 12 00:00 and 07:00 UTC. Evidence: error rate 0.0% → 100.0%; errors / bucket 0.00 → 15; log volume 0.00 → 15. Confirmed by 60 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (threshold, zscore)
- errors / bucket: baseline 0.00 → observed 15 (zscore)
- log volume: baseline 0.00 → observed 15 (zscore)
- IsolationForest score: baseline 0.41 → observed 0.84 (iforest)

```
[FATAL ×60] 06-12 00:32:07 FATAL KERNEL: data TLB error interrupt
```

### A-02 · High · KERNEL · Error spike
**Window:** 2005-06-14 16:00 → 19:00 UTC (180 min) · **Detectors:** iforest, threshold, zscore · **Score:** 100.0

Error spike on KERNEL between Jun 14 16:00 and 19:00 UTC. Evidence: errors / bucket 0.00 → 57; log volume 0.00 → 57; error rate 0.0% → 100.0%. Confirmed by 22 alert line(s).

- errors / bucket: baseline 0.00 → observed 57 (zscore)
- log volume: baseline 0.00 → observed 57 (zscore)
- error rate: baseline 0.0% → observed 100.0% (threshold, zscore)
- IsolationForest score: baseline 0.41 → observed 0.86 (iforest)

```
[FATAL ×22] 06-14 16:06:45 FATAL KERNEL: data storage interrupt
[FATAL ×13] 06-14 16:14:36 FATAL KERNEL: instruction address: 0x00004ed8
[FATAL ×12] 06-14 16:43:01 FATAL KERNEL: program interrupt: illegal instruction......0
```

### A-03 · High · KERNEL · Error spike
**Window:** 2005-06-14 00:00 → 01:00 UTC (60 min) · **Detectors:** iforest, threshold, zscore · **Score:** 100.0

Error spike on KERNEL between Jun 14 00:00 and 01:00 UTC. Evidence: error rate 0.0% → 100.0%; errors / bucket 0.00 → 15; log volume 0.00 → 15. Confirmed by 8 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (threshold, zscore)
- errors / bucket: baseline 0.00 → observed 15 (zscore)
- log volume: baseline 0.00 → observed 15 (zscore)
- IsolationForest score: baseline 0.41 → observed 0.84 (iforest)

```
[FATAL ×8] 06-14 00:36:43 FATAL KERNEL: data storage interrupt
[FATAL ×7] 06-14 00:45:55 FATAL KERNEL: instruction address: 0x00004ed8
```

### A-04 · High · APP · Error spike
**Window:** 2005-11-21 19:00 → 23:00 UTC (240 min) · **Detectors:** iforest, new_pattern, zscore · **Score:** 100.0

Error spike on APP between Nov 21 19:00 and 23:00 UTC. Evidence: error rate 0.0% → 100.0%; IsolationForest score 0.46 → 0.84; new WARN/ERROR templates 0.00 → 1.00. Confirmed by 6 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (zscore)
- IsolationForest score: baseline 0.46 → observed 0.84 (iforest)
- new WARN/ERROR templates: baseline 0.00 → observed 1.00 (new_pattern)

```
[FATAL ×4] 11-21 21:40:58 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:52839, Connection reset by peer
[FATAL ×2] 11-21 19:08:04 FATAL APP: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41554, Connection timed out
```

### A-05 · High · DISCOVERY · Error spike
**Window:** 2005-08-04 17:00 → 23:00 UTC (360 min) · **Detectors:** iforest, new_pattern, zscore · **Score:** 85.4

Error spike on DISCOVERY between Aug 04 17:00 and 23:00 UTC. Evidence: error rate 0.0% → 100.0%; IsolationForest score 0.47 → 0.72; new WARN/ERROR templates 0.00 → 1.00. Confirmed by 1 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (zscore)
- IsolationForest score: baseline 0.47 → observed 0.72 (iforest)
- new WARN/ERROR templates: baseline 0.00 → observed 1.00 (new_pattern)

```
[ERROR ×2] 08-04 17:27:46 ERROR DISCOVERY: Node card status: no ALERTs are active. Clock Mode is Low. Clock Select is Midplane. Phy JTAG Reset is asserted. ASIC JTAG Reset is asserted. Temperature Mask is not ac
[WARN ×1] 08-04 17:58:22 WARN DISCOVERY: Node card is not fully functional
[INFO ×1] 08-04 17:33:53 INFO DISCOVERY: Node card VPD check: U01 node in processor card slot J14 do not match. VPD ecid 074C04C10F7BFFFF08051AE08ED2, found 04C180A5D12FFFFF05081BD088E2
```

### A-06 · High · KERNEL · Error spike
**Window:** 2005-07-11 21:00 → 22:00 UTC (60 min) · **Detectors:** iforest, new_pattern, zscore · **Score:** 84.2

Error spike on KERNEL between Jul 11 21:00 and 22:00 UTC. Evidence: error rate 0.0% → 100.0%; IsolationForest score 0.41 → 0.81; new WARN/ERROR templates 0.00 → 1.00. Confirmed by 2 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (zscore)
- IsolationForest score: baseline 0.41 → observed 0.81 (iforest)
- new WARN/ERROR templates: baseline 0.00 → observed 1.00 (new_pattern)

```
[FATAL ×2] 07-11 21:03:37 FATAL KERNEL: rts panic! - stopping execution
```

### A-07 · High · KERNEL · Error spike
**Window:** 2005-08-16 04:00 → 05:00 UTC (60 min) · **Detectors:** iforest, new_pattern, zscore · **Score:** 84.2

Error spike on KERNEL between Aug 16 04:00 and 05:00 UTC. Evidence: error rate 0.0% → 100.0%; IsolationForest score 0.41 → 0.81; new WARN/ERROR templates 0.00 → 1.00. Confirmed by 2 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (zscore)
- IsolationForest score: baseline 0.41 → observed 0.81 (iforest)
- new WARN/ERROR templates: baseline 0.00 → observed 1.00 (new_pattern)

```
[FATAL ×2] 08-16 04:45:19 FATAL KERNEL: rts: kernel terminated for reason 1003
```

### A-08 · High · KERNEL · Error spike
**Window:** 2005-09-01 05:00 → 06:00 UTC (60 min) · **Detectors:** iforest, new_pattern, zscore · **Score:** 84.2

Error spike on KERNEL between Sep 01 05:00 and 06:00 UTC. Evidence: error rate 0.0% → 100.0%; IsolationForest score 0.41 → 0.81; new WARN/ERROR templates 0.00 → 1.00. Confirmed by 2 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (zscore)
- IsolationForest score: baseline 0.41 → observed 0.81 (iforest)
- new WARN/ERROR templates: baseline 0.00 → observed 1.00 (new_pattern)

```
[FATAL ×2] 09-01 05:29:53 FATAL KERNEL: Lustre mount FAILED : bglio559 : point /p/gb1
```

### A-09 · High · KERNEL · Timeout burst
**Window:** 2005-11-21 12:00 → 15:00 UTC (180 min) · **Detectors:** new_pattern, zscore · **Score:** 83.5

Timeout burst on KERNEL between Nov 21 12:00 and 15:00 UTC. Evidence: error rate 0.0% → 100.0%; timeouts / bucket 0.00 → 4.00; new WARN/ERROR templates 0.00 → 1.00. Confirmed by 5 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (zscore)
- timeouts / bucket: baseline 0.00 → observed 4.00 (zscore)
- new WARN/ERROR templates: baseline 0.00 → observed 1.00 (new_pattern)

```
[FATAL ×1] 11-21 12:23:18 FATAL KERNEL: Lustre mount FAILED : bglio78 : block_id : location
[INFO ×4] 11-21 14:41:29 INFO KERNEL: MACHINE CHECK DCR read timeout (mc=e08x iar 0x00000000 lr 0xc00045a4)
```

### A-10 · High · HARDWARE · Error spike
**Window:** 2005-08-02 23:00 → 00:00 UTC (60 min) · **Detectors:** iforest, new_pattern, zscore · **Score:** 81.1

Error spike on HARDWARE between Aug 02 23:00 and 00:00 UTC. Evidence: error rate 0.0% → 100.0%; new WARN/ERROR templates 0.00 → 1.00; IsolationForest score 0.50 → 0.52. Confirmed by 1 alert line(s).

- error rate: baseline 0.0% → observed 100.0% (zscore)
- new WARN/ERROR templates: baseline 0.00 → observed 1.00 (new_pattern)
- IsolationForest score: baseline 0.50 → observed 0.52 (iforest)

```
[ERROR ×1] 08-02 23:39:14 ERROR HARDWARE: NodeCard is not fully functional
```

## 6. Affected services (ranked by total anomaly score)

| service | anomalies | high | risk score |
|---|---|---|---|
| KERNEL | 48 | 14 | 2380 |
| APP | 51 | 4 | 2016 |
| DISCOVERY | 10 | 2 | 503 |
| HARDWARE | 3 | 1 | 209 |
| MMCS | 2 | 0 | 128 |

## 7. Early-warning signals (what indicated risk before failure)

- **A-28 DISCOVERY** – first signal 08-02 22:00 UTC, 120 min before escalation: Error spike
- **A-30 DISCOVERY** – first signal 07-01 15:00 UTC, 180 min before escalation: Error spike
- **A-37 DISCOVERY** – first signal 06-28 16:00 UTC, no escalation yet (watch): New error pattern
- **A-40 DISCOVERY** – first signal 09-17 14:00 UTC, 180 min before escalation: Error spike
- **A-113 DISCOVERY** – first signal 09-20 18:00 UTC, no escalation yet (watch): Unusual behaviour (ML)

## 8. Cross-service co-occurrence (input for correlation)

- A-28 DISCOVERY → A-10 HARDWARE (+60 min)
- A-13 DISCOVERY → A-24 KERNEL (+120 min)

## 9. How good is the detection? (compared with the dataset's own alert labels)

143 of 2,000 lines are labelled as alerts (7.1%).

| detector | precision | recall | F1 | flagged | false alarms | missed |
|---|---|---|---|---|---|---|
| Severity rule (FATAL/SEVERE lines) | 40% | 100% | 0.57 | 354 | 211 | 0 |
| Keyword grep (error, fail, fatal, exception, interrupt, panic) | 20% | 95% | 0.33 | 689 | 553 | 7 |
| IsolationForest only (unsupervised ML) | 24% | 79% | 0.37 | 474 | 361 | 30 |
| LogPulse event scorer | 85% | 100% | 0.92 | 169 | 26 | 0 |

**Recall per alert category:** KERNDTLB 60/60, KERNSTOR 30/30, APPSEV 17/17, KERNMNTF 11/11, KERNTERM 7/7, KERNREC 5/5, APPRES 4/4, APPREAD 3/3, APPTO 2/2, KERNRTSP 2/2, APPCHILD 1/1, APPOUT 1/1

**Window detectors:** 20 of 37 high/medium windows contain a labelled alert; they cover 87% of alert lines.

### Held-out evaluation (chronological split, no shuffling)

Development half: 1,000 lines (96 alerts) before 2005-07-17 11:06 UTC. Held-out half: 1,000 lines (47 alerts). Learned models are fitted on the development half only.

| method | F1 full sample | precision held-out | recall held-out | F1 held-out | false-positive rate held-out | runtime ms | incidents detected (held-out) |
|---|---|---|---|---|---|---|---|
| Severity rule (FATAL/SEVERE lines) | 0.57 | 35% | 100% | 0.52 | 9.2% | 0.8 | 33/33 |
| Keyword grep (error, fail, fatal, exception, interrupt, panic) | 0.33 | 10% | 85% | 0.17 | 39.7% | 1.6 | 30/33 |
| IsolationForest (fit on development half) | 0.25 | 6% | 100% | 0.12 | 72.8% | 983.9 | 33/33 |
| Supervised logistic regression (trained on development half labels) | 0.90 | 100% | 49% | 0.66 | 0.0% | 110.3 | 17/33 |
| LogPulse event scorer | 0.92 | 66% | 100% | 0.80 | 2.5% | 0.5 | 33/33 |

### Window detectors compared

463 non-empty 60-min service windows (49 contain a labelled alert). Empty windows are not scored, so the false-positive rate is not inflated by idle hours.

| method | precision | recall | F1 | false-positive rate | F1 held-out | runtime ms |
|---|---|---|---|---|---|---|
| Rolling z-score (mean/std) | 47% | 14% | 0.22 | 1.9% | 0.04 | 21.5 |
| Rolling MAD z-score | 53% | 16% | 0.25 | 1.7% | 0.00 | 38.7 |
| EWMA control chart | 50% | 12% | 0.20 | 1.5% | 0.00 | 16.1 |
| CUSUM change-point | 54% | 14% | 0.23 | 1.5% | 0.00 | 39.1 |
| IsolationForest (fit on development half) | 31% | 100% | 0.48 | 26.1% | 0.46 | 992.0 |
| LogPulse ensemble | 63% | 63% | 0.63 | 4.3% | 0.55 | 122.4 |

_Caveat: The damping/failure-term rules of the LogPulse scorer were written after reading all 2,000 labelled lines, so its numbers (full and held-out) are optimistic. IsolationForest, the window detectors and the logistic regression baseline are fitted on the earlier (development) half only._
