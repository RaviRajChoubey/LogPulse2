import pandas as pd

from logpulse.templates import grouping_accuracy, mask, mask_with_values, mine_templates


def test_mask_replaces_variables():
    m = mask("ciod: connection to 172.16.96.116:33569 failed after 25 retries on R02-M1-N0-C:J12-U11")
    assert "172.16" not in m and "33569" not in m and "R02-M1" not in m
    assert "ciod: connection to" in m


def test_mask_with_values_returns_parameters():
    masked, params = mask_with_values("generating core.2275 at 0x1f00ab")
    assert "2275" in "".join(params) and any("0x1f00ab" in p for p in params)
    assert "0x1f00ab" not in masked


def test_mine_templates_groups_variants():
    msgs = [f"instruction cache parity error corrected {i}" for i in range(5)] + \
           [f"data TLB error interrupt at 0x{i:04x}" for i in range(5)]
    res = mine_templates(msgs)
    assert len(set(res.template_id)) == 2
    assert len(res.parameters) == len(msgs)


def test_grouping_accuracy():
    truth = pd.Series(["E1", "E1", "E2", "E2"])
    assert grouping_accuracy(pd.Series(["a", "a", "b", "b"]), truth) == 1.0
    assert grouping_accuracy(pd.Series(["a", "a", "a", "a"]), truth) == 0.0
