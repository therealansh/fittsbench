"""Provider adapters.

This is the only module that talks to a model provider. `analysis.py` must
never import it, which is what keeps `make all` runnable with no API key. The
architecture test enforces that.

A note on sampling, because it changes how this benchmark must be read.
Anthropic's current frontier models removed the sampling parameters: sending
`temperature` to Claude Opus 5, Sonnet 5 or Fable 5 returns HTTP 400. There is
therefore no "temperature 0" determinism to lean on, and this module sends no
sampling parameter at all. Repeated calls to the same prompt can differ, which
is exactly why the protocol makes three independent calls per configuration and
reports the spread across them rather than a single number. Whatever was
actually sent is recorded verbatim in every run record.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Protocol, Sequence

from fittsbench._types import Usage

DEFAULT_MAX_TOKENS = 4096


class Provider(Protocol):
    name: str
    model_id: str

    def complete(
        self, prompt: str, max_tokens: int, image_paths: Sequence[str] = ()
    ) -> tuple[str, Usage, dict]:
        """Return (text, usage, params_actually_sent)."""
        ...


class FakeProvider:
    """Replays a queued list of responses. Used by every offline test.

    A queued entry that is an exception is raised instead of returned, which is
    how the retry and error paths in bench.py are exercised without a network.
    """

    name = "fake"

    def __init__(self, responses: Sequence[object], model_id: str = "fake-0"):
        self._queue = list(responses)
        self.model_id = model_id
        self.calls: list[str] = []

    def complete(
        self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS,
        image_paths: Sequence[str] = (),
    ):
        self.calls.append(prompt)
        if not self._queue:
            raise RuntimeError("FakeProvider exhausted: no queued responses left")
        item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        text = str(item)
        usage = Usage(
            prompt_tokens=len(prompt) // 4,
            completion_tokens=len(text) // 4,
            latency_ms=0.0,
        )
        return text, usage, {"max_tokens": max_tokens}


class AnthropicProvider:
    """Anthropic Messages API, one non-streaming call per prediction."""

    name = "anthropic"

    def __init__(self, model_id: str):
        self.model_id = model_id

    def complete(
        self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS,
        image_paths: Sequence[str] = (),
    ):
        import anthropic

        client = anthropic.Anthropic()
        params: dict = {"model": self.model_id, "max_tokens": max_tokens}
        start = time.perf_counter()
        content: object = prompt
        if image_paths:
            content = [{"type": "text", "text": prompt}]
            for path in image_paths:
                mime, data = _image(path)
                content.append(
                    {"type": "image", "source": {"type": "base64", "media_type": mime,
                                                   "data": data}}
                )
        msg = client.messages.create(messages=[{"role": "user", "content": content}], **params)
        elapsed = (time.perf_counter() - start) * 1000.0

        text = "".join(b.text for b in msg.content if b.type == "text")
        usage = Usage(
            prompt_tokens=msg.usage.input_tokens,
            completion_tokens=msg.usage.output_tokens,
            latency_ms=elapsed,
        )
        # `msg.model` is the model that actually served the request, which is
        # what the protocol requires to be recorded, not the string requested.
        return text, usage, {**params, "served_model": msg.model, "stop_reason": msg.stop_reason}


class OpenAIProvider:
    name = "openai"

    def __init__(self, model_id: str):
        self.model_id = model_id

    def complete(
        self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS,
        image_paths: Sequence[str] = (),
    ):
        import openai

        client = openai.OpenAI()
        params: dict = {"model": self.model_id, "max_completion_tokens": max_tokens}
        start = time.perf_counter()
        resp = client.chat.completions.create(
            messages=[{"role": "user", "content": _openai_content(prompt, image_paths)}],
            **params,
        )
        elapsed = (time.perf_counter() - start) * 1000.0
        usage = Usage(
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            latency_ms=elapsed,
        )
        return resp.choices[0].message.content or "", usage, {**params, "served_model": resp.model}


class OpenRouterProvider:
    """OpenRouter, reached through the OpenAI SDK with a base-URL override.

    OpenRouter speaks the OpenAI chat-completions protocol, so no additional
    dependency is needed. Model slugs are namespaced, e.g.
    "anthropic/claude-sonnet-4.5" or "google/gemini-2.5-pro".

    Two things matter for a benchmark and are handled here rather than left to
    chance.

    The served model. OpenRouter's response reports the model that actually
    answered, which need not be the slug requested. That value is recorded, so
    a silent substitution is visible afterwards instead of being merged into a
    result under the requested name.

    The upstream provider. One slug can be served by several providers with
    different hardware and quantisations. Left unpinned, the spread across
    repeated calls would mix model stochasticity with routing differences, and
    the repeat SD the protocol reports would not mean what it says. The whole
    response envelope is therefore captured, and `pin` sends OpenRouter's
    provider-routing object so a run can be constrained to one upstream.
    """

    name = "openrouter"
    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, model_id: str, pin: dict | None = None, max_retries: int = 5):
        self.model_id = model_id
        self.pin = pin
        self.max_retries = max_retries

    def complete(
        self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS,
        image_paths: Sequence[str] = (),
    ):
        import openai

        client = openai.OpenAI(
            base_url=self.BASE_URL,
            api_key=os.environ["OPENROUTER_API_KEY"],
            # The SDK already backs off on 429 and 5xx. Raising the count is
            # cheaper than hand-rolling a retry loop around a rate limit.
            max_retries=self.max_retries,
        )
        params: dict = {"model": self.model_id, "max_completion_tokens": max_tokens}
        reasoning = _reasoning_config(self.model_id)
        extra = {}
        if self.pin:
            extra["provider"] = self.pin
        if reasoning:
            extra["reasoning"] = reasoning

        start = time.perf_counter()
        resp = client.chat.completions.create(
            messages=[{"role": "user", "content": _openai_content(prompt, image_paths)}],
            extra_body=extra or None, **params,
        )
        elapsed = (time.perf_counter() - start) * 1000.0

        text = resp.choices[0].message.content or ""
        usage = Usage(
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            latency_ms=elapsed,
        )
        return text, usage, {
            **params, "pin": self.pin, "reasoning": reasoning, **response_envelope(resp)
        }


def _reasoning_config(model_id: str) -> dict | None:
    """Leave room for the required JSON in every OpenRouter completion."""
    if "/" in model_id:
        return {"effort": "low", "exclude": True}
    return None


def _image(path: str) -> tuple[str, str]:
    """Return (media type, base64 data) for one local image."""
    image = Path(path)
    if not image.is_absolute():
        image = Path(__file__).resolve().parents[1] / image
    mime = mimetypes.guess_type(image.name)[0] or "image/png"
    return mime, base64.b64encode(image.read_bytes()).decode("ascii")


def _openai_content(prompt: str, image_paths: Sequence[str]):
    if not image_paths:
        return prompt
    content = [{"type": "text", "text": prompt}]
    for path in image_paths:
        mime, data = _image(path)
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
        )
    return content


def response_envelope(resp) -> dict:
    """Everything the API returned except the generated text.

    Captured wholesale rather than field by field. The protocol requires the
    served model and any cost metadata to be recorded, and a router's envelope
    is not a stable contract, so guessing field names would quietly drop
    whatever gets added or renamed.
    """
    try:
        payload = resp.model_dump(exclude_none=True)
    except AttributeError:  # a stub or a plain object in tests
        return {}
    payload.pop("choices", None)
    # Name the served model explicitly. The envelope's own "model" key would
    # otherwise overwrite the requested slug when this dict is merged with the
    # request parameters, silently losing the distinction between what was
    # asked for and what answered.
    payload["served_model"] = str(payload.pop("model", "") or "")
    payload["served_provider"] = extract_provider(payload)
    return payload


def extract_provider(payload: dict) -> str:
    """Best-effort name of the upstream that served the request.

    OpenRouter does not document a stable top-level field for this, so this
    looks in the places it currently appears and returns "" when it finds
    nothing. The full envelope is stored alongside, so a later change of shape
    costs a parser update and not a lost record.
    """
    direct = payload.get("provider")
    if isinstance(direct, str) and direct:
        return direct
    meta = payload.get("openrouter_metadata") or {}
    if isinstance(meta, dict):
        for key in ("provider", "provider_name"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value
        endpoints = (meta.get("endpoints") or {}).get("available") or []
        if isinstance(endpoints, list) and len(endpoints) == 1:
            one = endpoints[0]
            if isinstance(one, dict) and isinstance(one.get("provider"), str):
                return one["provider"]
    return ""


def get_provider(model: str, pin: dict | None = None) -> Provider:
    """Route a model string to its adapter.

    A slug containing "/" is an OpenRouter model, because OpenRouter namespaces
    every model that way and neither first-party API does. "claude*" goes to
    Anthropic and anything else to OpenAI. The requested string is recorded
    verbatim in every run record, and the model that actually served the
    request is recorded alongside it.
    """
    if not model:
        raise ValueError("model must be a non-empty string")
    if "/" in model:
        return OpenRouterProvider(model, pin=pin)
    if pin is not None:
        raise ValueError(
            f"provider pinning is an OpenRouter feature; {model!r} is not an "
            "OpenRouter slug (those contain a '/')"
        )
    if model.startswith("claude"):
        return AnthropicProvider(model)
    return OpenAIProvider(model)


def credential_var(model: str) -> str:
    """The environment variable a model needs."""
    if "/" in model:
        return "OPENROUTER_API_KEY"
    return "ANTHROPIC_API_KEY" if model.startswith("claude") else "OPENAI_API_KEY"


def missing_credentials(model: str) -> str | None:
    """Which environment variable a model needs but does not have.

    Checked before spending anything, so a long matrix fails on the first
    configuration rather than halfway through.
    """
    var = credential_var(model)
    return None if os.environ.get(var) else var
