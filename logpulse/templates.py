"""Log template discovery.

Pipeline per message:
  1. one-pass regex masking (timestamps, IPs, paths, hex, BGL node ids, numbers ...), which also records the
     masked values as *parameters*;
  2. Drain3 clustering of the masked text (the `drain3` package; a built-in Drain implementation is used only
     if drain3 is not installed - it fails to build on Python 3.13, which is why the project targets 3.11);
  3. optional mapping to an official template list (e.g. Loghub BGL_templates.csv) to get the dataset's own
     EventId, which also lets us *measure* Drain3's grouping accuracy instead of assuming it.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import pandas as pd

log = logging.getLogger(__name__)

# Order matters: the first alternative that matches wins.
MASK_PATTERNS: list[tuple[str, str]] = [
    ("TS", r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}[:.]\d{2}[:.]\d{2}(?:[.,]\d+)?Z?\b"),
    ("IP", r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"),
    ("NODE", r"\bR\d{2}-M\d(?:-[A-Z0-9]{1,2})?(?:-[A-Z]:J\d{2}-U\d{2})?\b"),   # BGL / Blue Gene location ids
    ("PATH", r"(?<![\w.])(?:/[\w.\-]+){2,}/?"),
    ("HEX", r"\b0x[0-9a-fA-F]+\b|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{6,}\b"),
    ("ID", r"\b(?:blk_-?\d+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|sku_\d+)\b"),
    ("NUM", r"(?<![A-Za-z0-9_\-])[-+]?\d+(?:\.\d+)*"),
]
_MASK_RX = re.compile("|".join(f"(?P<{n}>{p})" for n, p in MASK_PATTERNS))
WILDCARD = "<*>"


def mask(msg: str) -> str:
    """Replace variable parts with <NAME> tokens."""
    return _MASK_RX.sub(lambda m: f"<{m.lastgroup}>", msg or "")


def mask_with_values(msg: str) -> tuple[str, list[str]]:
    values: list[str] = []

    def _rep(m: re.Match) -> str:
        values.append(m.group(0))
        return f"<{m.lastgroup}>"

    return _MASK_RX.sub(_rep, msg or ""), values


class DrainLite:
    """Minimal Drain (fallback only): group by (token count, first token), merge by token similarity."""

    def __init__(self, sim_threshold: float = 0.5):
        self.sim_threshold = sim_threshold
        self.groups: dict[tuple, list[list]] = {}
        self.clusters: dict[int, list[str]] = {}

    def add(self, masked: str) -> int:
        toks = masked.split()
        first = toks[0] if toks and not any(c.isdigit() for c in toks[0]) else WILDCARD
        key = (len(toks), first)
        best, best_sim = None, -1.0
        for cid, ctoks in self.groups.get(key, []):
            same = sum(a == b for a, b in zip(ctoks, toks) if a != WILDCARD)
            sim = same / max(len(toks), 1)
            if sim > best_sim:
                best, best_sim = (cid, ctoks), sim
        if best is not None and best_sim >= self.sim_threshold:
            cid, ctoks = best
            ctoks[:] = [a if a == b else WILDCARD for a, b in zip(ctoks, toks)]
            return cid
        cid = len(self.clusters) + 1
        self.clusters[cid] = list(toks)
        self.groups.setdefault(key, []).append([cid, self.clusters[cid]])
        return cid

    def template(self, cid: int) -> str:
        return " ".join(self.clusters[cid])


@dataclass
class TemplateResult:
    template_id: list[str]
    template_str: list[str]
    parameters: list[list[str]]
    engine: str


def drain3_available() -> bool:
    try:
        import drain3  # noqa: F401
        return True
    except ImportError:
        return False


def mine_templates(messages: list[str], sim_th: float = 0.5, depth: int = 4) -> TemplateResult:
    """Cluster messages into templates. Returns ids like 'D12', the template text and per-line parameters."""
    masked_vals = [mask_with_values(m) for m in messages]
    masked = [mv[0] for mv in masked_vals]
    if drain3_available():
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig

        cfg = TemplateMinerConfig()
        cfg.drain_sim_th = sim_th
        cfg.drain_depth = depth
        cfg.masking_instructions = []          # already masked above (one pass, keeps parameter values)
        cfg.parametrize_numeric_tokens = True
        cfg.profiling_enabled = False
        miner = TemplateMiner(config=cfg)
        ids = [miner.add_log_message(m)["cluster_id"] for m in masked]
        tmpl = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
        engine = f"Drain3 (sim_th={sim_th}, depth={depth})"
    else:
        miner = DrainLite(sim_th)
        ids = [miner.add(m) for m in masked]
        tmpl = {cid: miner.template(cid) for cid in miner.clusters}
        engine = f"built-in Drain (drain3 not installed; sim_th={sim_th})"
    params: list[list[str]] = []
    for (msk, vals), cid in zip(masked_vals, ids):
        t_toks, m_toks = tmpl[cid].split(), msk.split()
        extra = [mt for tt, mt in zip(t_toks, m_toks) if tt == WILDCARD and not re.fullmatch(r"<[A-Z]+>", mt)] \
            if len(t_toks) == len(m_toks) else []
        params.append(vals + extra)
    return TemplateResult([f"D{i}" for i in ids], [tmpl[i] for i in ids], params, engine)


def match_vocab(messages: list[str], vocab: list) -> list:
    """Match messages against a known template list (EventId, EventTemplate). Returns (id, template) or None.
    More specific templates (more literal characters) are tried first."""
    compiled = []
    for tid, t in vocab:
        literal = len(str(t).replace("<*>", ""))
        rx = "^" + re.escape(" ".join(str(t).split())).replace(re.escape("<*>"), "(.*?)") + "$"
        try:
            compiled.append((literal, str(tid), str(t), re.compile(rx, re.S)))
        except re.error:
            continue
    compiled.sort(key=lambda x: -x[0])
    out, cache = [], {}
    for m in messages:
        key = " ".join(str(m).split())
        if key not in cache:
            cache[key] = next(((tid, tt) for _, tid, tt, rx in compiled if rx.match(key)), None)
        out.append(cache[key])
    return out


def grouping_accuracy(predicted: pd.Series, truth: pd.Series) -> float:
    """Loghub 'grouping accuracy': share of lines whose predicted group contains exactly the same lines as their
    true group (Zhu et al., ICSE-SEIP 2019)."""
    df = pd.DataFrame({"p": predicted.astype(str).values, "t": truth.astype(str).values})
    ok = 0
    for _, g in df.groupby("p"):
        truths = g["t"].unique()
        if len(truths) == 1 and (df["t"] == truths[0]).sum() == len(g):
            ok += len(g)
    return ok / max(len(df), 1)
