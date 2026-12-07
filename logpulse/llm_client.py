"""Optional language-model wording for findings, with a deterministic offline fallback.

The model only rewrites text. It receives a fact sheet (numbers, log ids, services, timestamps that the ML
pipeline produced) and must return JSON with an explanation and a recommended action. The verification agent
then rejects any output that mentions a number, log id or service that is not in the fact sheet, and the
deterministic text is used instead. Detection never depends on the model.

Enable: set ANTHROPIC_API_KEY (or run ``ant auth login`` and set LOGPULSE_LLM=on). Disable: LOGPULSE_LLM=off.
Gemini is not wired in; the interface (``LLMClient.reword``) is the place to add another provider.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

from . import config

log = logging.getLogger(__name__)

SYSTEM = (
    "You are an SRE assistant that rewrites machine-generated anomaly facts into a short, clear explanation for an "
    "on-call engineer. Rules: use ONLY the facts given. Do not add numbers, timestamps, services, log ids or log "
    "messages that are not in the facts. If status is 'detected anomaly' do not call it a confirmed incident. If the "
    "evidence is insufficient, say so plainly. Two to four sentences for the explanation; one or two for the action."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "recommended_action": {"type": "string"},
    },
    "required": ["explanation", "recommended_action"],
    "additionalProperties": False,
}


@dataclass
class LLMResult:
    explanation: str
    recommended_action: str
    model: str


class LLMClient:
    """Thin wrapper around the Anthropic SDK. ``available`` is False when no credentials or package exist."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or config.LLM_MODEL
        self.reason = ""
        self._client = None
        mode = os.getenv("LOGPULSE_LLM", "auto").lower()
        if mode == "off":
            self.reason = "disabled with LOGPULSE_LLM=off"
            return
        if mode != "on" and not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            self.reason = "no ANTHROPIC_API_KEY set (offline wording used)"
            return
        try:
            import anthropic  # noqa: F401
            self._client = anthropic.Anthropic()
        except Exception as exc:  # package missing or client could not be built
            self.reason = f"anthropic client unavailable: {exc}"

    @property
    def available(self) -> bool:
        return self._client is not None

    def reword(self, facts: dict) -> LLMResult | None:
        """Return model wording for one fact sheet, or None on any failure (caller keeps the offline text)."""
        if not self.available:
            return None
        import anthropic
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM,
                messages=[{"role": "user", "content": "Facts (JSON):\n" + json.dumps(facts, default=str)}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            )
        except anthropic.AuthenticationError:
            self.reason, self._client = "authentication failed; switched to offline wording", None
            log.warning(self.reason)
            return None
        except anthropic.RateLimitError:
            log.warning("rate limited by the API; offline wording kept for this finding")
            return None
        except anthropic.APIStatusError as exc:
            log.warning("API error %s; offline wording kept", exc.status_code)
            return None
        except anthropic.APIConnectionError:
            self.reason, self._client = "API unreachable; switched to offline wording", None
            log.warning(self.reason)
            return None
        if resp.stop_reason == "refusal":
            log.warning("model declined; offline wording kept")
            return None
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        return LLMResult(str(data.get("explanation", "")), str(data.get("recommended_action", "")), resp.model)
