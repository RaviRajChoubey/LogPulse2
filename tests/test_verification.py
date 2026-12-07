from logpulse.agents.incident_agent import build_fact_sheet, deterministic_text, status_of
from logpulse.verification import check_text, missing_ids

import pandas as pd

FACTS = {"service": "KERNEL", "status": "detected anomaly", "window_start": "2005-06-12T00:00:00+00:00",
         "window_end": "2005-06-12T07:00:00+00:00", "metric_delta": {"errors": {"baseline": 0.0, "observed": 15.0, "delta": 15.0},
         "error_rate": {"baseline": 0.0, "observed": 0.2258, "delta": 0.2258}}, "evidence_log_ids": [110, 111],
         "n_detectors": 2, "hard_failure_lines": 0}
MSGS = ["data TLB error interrupt"]
SERVICES = {"KERNEL", "APP"}


def test_faithful_text_passes():
    txt = 'Errors on KERNEL rose from 0 to 15 (error rate 22.6%) between 2005-06-12 00:00 and 07:00; log 110 reads "data TLB error interrupt".'
    assert check_text(txt, FACTS, SERVICES, MSGS) == []


def test_fabricated_number_is_rejected():
    assert any("numbers" in p for p in check_text("Errors rose to 4,200 per hour on KERNEL.", FACTS, SERVICES, MSGS))


def test_other_service_and_unconfirmed_claim_rejected():
    probs = check_text("This is a confirmed incident that also hit APP.", FACTS, SERVICES, MSGS)
    assert any("other services" in p for p in probs) and any("confirmed incident" in p for p in probs)
    assert check_text("This is not a confirmed incident yet.", FACTS, SERVICES, MSGS) == []


def test_invented_quote_and_timestamp_rejected():
    assert any("quotes" in p for p in check_text('KERNEL logged "disk controller on fire now".', FACTS, SERVICES, MSGS))
    assert any("timestamps" in p for p in check_text("It began at 2005-06-13 09:00 on KERNEL.", FACTS, SERVICES, MSGS))


def test_missing_ids():
    assert missing_ids([1, 2, 3], {1, 3}) == [2]


def test_deterministic_text_always_passes_its_own_checks():
    a = {"id": "A-01", "service": "KERNEL", "kind": "Error spike", "start": pd.Timestamp("2005-06-12", tz="UTC"),
         "end": pd.Timestamp("2005-06-12 07:00", tz="UTC"), "severity": "High", "score": 100.0, "detectors": ["zscore", "iforest"],
         "metric_delta": FACTS["metric_delta"], "confirmed_alert_lines": 3, "evidence_log_ids": [110]}
    lines = pd.DataFrame({"log_id": [110], "timestamp": ["2005-06-12 00:10"], "level": ["FATAL"], "message": MSGS})
    facts = build_fact_sheet(a, lines)
    assert facts["status"] == "confirmed incident"
    expl, action = deterministic_text(facts)
    assert check_text(expl + " " + action, facts, SERVICES, MSGS) == []
    assert status_of(a | {"confirmed_alert_lines": 0}, 1) == "detected anomaly"
    assert status_of(a, 0) == "insufficient evidence"
