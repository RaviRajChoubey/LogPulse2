import json
import shutil

import pytest

from logpulse import config, store

ROOT = config.ROOT


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "processed_dir", lambda n: tmp_path / "processed" / n)
    monkeypatch.setattr(config, "reports_dir", lambda n: tmp_path / "reports" / n)
    monkeypatch.setenv("LOGPULSE_LLM", "off")
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(ROOT / "data" / "raw" / "bgl" / "BGL_2k.log", raw / "BGL_2k.log")
    return tmp_path, raw


def test_pipeline_end_to_end_on_bgl(isolated):
    from logpulse.pipeline import run
    tmp, raw = isolated
    state = run("bgl", raw)
    out, rep = tmp / "processed" / "bgl", tmp / "reports" / "bgl"
    for f in [store.EVENTS, store.TIMESERIES, "anomalies.json", store.DB_FILE]:
        assert (out / f).exists(), f
    anomalies = json.loads((out / "anomalies.json").read_text())
    keys = {"anomaly_id", "service", "window_start", "window_end", "anomaly_type", "is_benign_noise", "severity_score",
            "summary", "evidence_log_ids", "metric_delta"}
    assert anomalies and keys <= set(anomalies[0])
    insights = json.loads((rep / "day1_insights.json").read_text())
    ikeys = {"finding_id", "title", "service", "severity", "explanation", "evidence_log_ids", "metric_delta",
             "recommended_action", "confidence"}
    assert insights and ikeys <= set(insights[0])
    assert all(i["verification"]["passed"] for i in insights)
    assert [t["agent"] for t in state["trace"]] == ["IngestionAgent", "PatternAnalysisAgent", "LogAnalysisAgent",
                                                    "AnomalyAnalysisAgent", "EvidenceVerificationAgent"]
    # every evidence id exists in the store
    ids = sorted({i for f in insights for i in f["evidence_log_ids"]})
    assert len(store.fetch_by_ids(ids, out)) == len(ids)
    # store helpers
    assert len(store.top_templates(5, out)) == 5
    wc = store.window_counts(1440, out)
    assert wc["log_count"].sum() == 2000
    ev = json.loads((rep / "findings.json").read_text())["evaluation"]
    assert ev["holdout"]["holdout_lines"] == 1000


def test_no_labels_means_no_f1(tmp_path):
    import pandas as pd
    from logpulse.event_scoring import evaluate
    ev = pd.DataFrame({"log_id": [1], "is_label_anomaly": [None]})
    assert evaluate(ev, pd.DataFrame({"log_id": [1]}), []) is None


def test_fabricated_llm_wording_is_replaced(isolated, monkeypatch):
    """A model that invents numbers and claims confirmation must never reach the insights file."""
    from logpulse.agents import incident_agent
    from logpulse.llm_client import LLMResult
    from logpulse.pipeline import run

    class FakeLLM:
        available, reason = True, ""

        def reword(self, facts):
            return LLMResult("Confirmed incident: 9,999 errors hit every service at 03:33.", "Restart everything.", "fake-model")

    monkeypatch.setattr(incident_agent, "LLMClient", FakeLLM)
    tmp, raw = isolated
    state = run("bgl", raw)
    insights = json.loads((tmp / "reports" / "bgl" / "day1_insights.json").read_text())
    worded = [i for i in insights if i["wording_source"].startswith("deterministic (generated")]
    assert worded, "the fabricated texts should have been rejected"
    assert not any("9,999" in i["explanation"] for i in insights)
    assert state["verification"]["generated_wording_rejected"] == len(worded)
