import pandas as pd
import pytest

from logpulse.ingest import ingest


def test_bgl_parsed_with_labels_and_contract_columns(bgl_dir):
    events, _metrics, stats = ingest(bgl_dir)
    for col in ["log_id", "timestamp", "service", "level", "message", "raw_message", "is_label_anomaly"]:
        assert col in events.columns
    assert set(events["service"]) == {"KERNEL", "APP"}
    assert int(events["is_label_anomaly"].sum()) == 1          # only the KERNDTLB line is labelled
    assert events["log_id"].is_unique
    assert events["timestamp"].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(events["timestamp"])


def test_malformed_and_duplicate_lines_are_kept_aside(bgl_dir):
    events, _metrics, stats = ingest(bgl_dir)
    reasons = [m["reason"] for m in stats["_malformed"]]
    assert any("no known log layout" in r for r in reasons)
    assert any("duplicate" in r for r in reasons)
    assert len(events) == 4                                      # 6 lines - 1 malformed - 1 duplicate


def test_fatal_level_mapped_and_raw_kept(bgl_dir):
    events, _m, _s = ingest(bgl_dir)
    fatal = events[events["level"] == "FATAL"]
    assert len(fatal) == 2
    assert fatal["raw_message"].str.contains("RAS").all()


def test_missing_folder_raises(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        ingest(tmp_path / "nope")
