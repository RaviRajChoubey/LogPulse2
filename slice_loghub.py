"""Cut representative slices out of a Loghub-style log file for demos and tests.

Slices (contiguous line ranges, so time order and bursts are preserved):
  normal       the window with the fewest ERROR/FATAL lines and no labelled alerts
  error_heavy  the window with the most ERROR/FATAL (or labelled alert) lines
  high_volume  the window with the most lines per hour (densest stretch of time)

    python slice_loghub.py data/raw/bgl/BGL_2k.log --out data/slices/bgl --lines 300

Each slice is written as <name>.log in the original format, so it can be analysed with
    python -m logpulse.pipeline --dataset <name> --raw data/slices/bgl/<name>
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from logpulse.ingest import _read_text_file, normalize
from logpulse.logging_setup import setup

log = logging.getLogger("logpulse.slice")


def _windows(flags: np.ndarray, n: int) -> np.ndarray:
    """Sum of flags in every contiguous window of n lines (index = window start)."""
    c = np.concatenate([[0], np.cumsum(flags)])
    return c[n:] - c[:-n]


def choose_slices(df: pd.DataFrame, n: int) -> dict[str, tuple[int, int]]:
    """Return {slice_name: (first_line, last_line_exclusive)} on the parsed frame (file order)."""
    if len(df) <= n:
        raise ValueError(f"file has {len(df)} lines; ask for a slice smaller than that")
    bad = df["level"].isin(["ERROR", "FATAL"]).to_numpy(dtype=float)
    if "is_alert" in df:
        bad = np.maximum(bad, df["is_alert"].fillna(False).to_numpy(dtype=float))
    err = _windows(bad, n)
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    secs = (ts.iloc[n - 1:].to_numpy() - ts.iloc[: len(ts) - n + 1].to_numpy()) / np.timedelta64(1, "s")
    span = np.where(np.isnan(secs.astype(float)) | (secs <= 0), np.inf, secs.astype(float))
    starts = {"normal": int(np.argmin(err)), "error_heavy": int(np.argmax(err)), "high_volume": int(np.argmin(span))}
    return {k: (s, s + n) for k, s in starts.items()}


def slice_file(path: Path, out_dir: Path, n_lines: int = 300) -> dict:
    """Parse a log file, pick the slices and write them (raw lines, unchanged) plus a manifest."""
    path, out_dir = Path(path), Path(out_dir)
    if not path.exists():
        raise FileNotFoundError(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    stats = {"blank": 0, "continuation": 0, "unparsed": 0, "unparsed_samples": [], "_malformed": []}
    recs = _read_text_file(path, stats)
    df = normalize(recs) if recs else pd.DataFrame()
    if df.empty:
        raise ValueError(f"no records could be parsed from {path}")
    df = df[df["line_no"].notna()].reset_index(drop=True) if "line_no" in df else df
    manifest = {}
    for name, (a, b) in choose_slices(df, n_lines).items():
        first, last = (int(df["line_no"].iat[a]), int(df["line_no"].iat[b - 1])) if "line_no" in df else (a + 1, b)
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.log").write_text("\n".join(lines[first - 1:last]) + "\n", encoding="utf-8")
        sub = df.iloc[a:b]
        manifest[name] = {"lines": f"{first}-{last}", "records": int(len(sub)),
                          "errors": int(sub["level"].isin(["ERROR", "FATAL"]).sum()),
                          "labelled_alerts": int(sub["is_alert"].fillna(False).sum()) if "is_alert" in sub else None,
                          "start": str(sub["timestamp"].min()), "end": str(sub["timestamp"].max())}
        log.info("%s: lines %s, %d errors", name, manifest[name]["lines"], manifest[name]["errors"])
    (out_dir / "slices.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    setup()
    ap = argparse.ArgumentParser(description="Cut normal / error-heavy / high-volume slices from a Loghub log file")
    ap.add_argument("log_file", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/slices"))
    ap.add_argument("--lines", type=int, default=300)
    a = ap.parse_args()
    print(json.dumps(slice_file(a.log_file, a.out, a.lines), indent=2))
