from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BGL_LINES = [
    "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
    "- 1117838573 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.53.276129 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
    "KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt",
    "- 1118536400 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.33.20.000000 R30-M0-N9-C:J16-U01 RAS APP FATAL ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:33569",
]


@pytest.fixture
def bgl_dir(tmp_path: Path) -> Path:
    d = tmp_path / "raw"
    d.mkdir()
    (d / "sample.log").write_text("\n".join(BGL_LINES + ["this line matches no layout at all !!", BGL_LINES[0]]) + "\n")
    return d
