"""One place to configure logging for the pipeline, the CLI tools and the dashboard."""
from __future__ import annotations

import logging
import os


def setup(level: str | None = None) -> None:
    """Configure the root logger once. LOGPULSE_LOG_LEVEL overrides the default INFO."""
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=(level or os.getenv("LOGPULSE_LOG_LEVEL", "INFO")).upper(),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
