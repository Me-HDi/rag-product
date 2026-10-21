"""Chat LLM adapter: OpenAI-compatible chat completions, entirely config-driven.

Answer generation posts `POST {base_url}/chat/completions` with
`{"model": ..., "messages": [{"role": "user", "content": prompt}], "temperature": ...}`
and returns `choices[0].message.content` — the chat shape every OpenAI-compatible
host serves (OpenRouter, NVIDIA free endpoints, Ollama, vLLM; per ADR-0001 the
active endpoint comes entirely from config, so a provider swap is an edit, never a
refactor). provider/base_url/model/key live only in the `serving.llm` config block
(`eval.judge_llm` names its own identical-shaped block for the ragas judge) — no
provider name appears in pipeline code.

Temperature is PINNED to 0 (spec Implementation Decisions: free-tier rate limits
change run-times, not results). Free-tier hosting fails transiently: burst-429
rate limits AND upstream 5xx flicker (408/425/500/502/503/504; observed live:
OpenRouter→NVIDIA "Failed to generate completions" 502s) retry with exponential
backoff (2s, 4s, 8s..., one shared config-declared `retries` budget — ADR-0002).
A 429 that announces a DAILY quota (its detail carries `per-day`) can only
succeed after a reset, so it is raised immediately instead of burned against
the day's request budget; client errors (4xx besides those) are never retried.

The transport is the only networked spot (one function, shared with the
embeddings adapter); tests hand a fake, production builds the urllib one with
the configured key baked into its headers. Usage fields are summed into
`total_prompt_tokens`/`total_completion_tokens` for cost accounting.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from typing import Any

from rag_core.embeddings import Transport, TransportError, should_retry, urllib_transport

# 429 rate-limit retry attempts (free-tier hosting rate-limits)
DEFAULT_RETRIES = 3
DEFAULT_TIMEOUT = 60.0  # seconds per chat request


class EndpointLLM:
    """One OpenAI-compatible `{base_url}/chat/completions` route, prompt in / answer out.

    Satisfies the `LLM` protocol (`complete`). `base_url` is the OpenAI-style
    `/v1` API root (`https://openrouter.ai/api/v1`, or a bare address which gets
    `/v1` appended) — the same convention the embeddings endpoint follows.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        transport: Transport | None = None,
        temperature: float = 0.0,
        retries: int = DEFAULT_RETRIES,
        timeout: float = DEFAULT_TIMEOUT,
        api_key: str | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        base_url = base_url.rstrip("/")
        self.base_url = base_url if base_url.endswith("/v1") else f"{base_url}/v1"
        self.model = model
        self.temperature = float(temperature)
        self.retries = max(0, int(retries))
        self.timeout = float(timeout)
        self.transport = (
            transport
            if transport is not None
            else urllib_transport(api_key, timeout=self.timeout)
        )
        self.sleeper = sleeper
        self.total_prompt_tokens = 0  # summed response usage, for cost accounting
        self.total_completion_tokens = 0

    @property
    def route(self) -> str:
        """The OpenAI-compatible chat route this adapter posts to."""
        return f"{self.base_url}/chat/completions"

    def request_payload(self, prompt: str) -> dict:
        """One request body: the whole prompt in a single user message.

        Temperature is SENT as configured — the config loader pins it to 0 at
        build time (`_llm_from_block`), so a rogue overlay cannot unpin what a
        set overlay never changes (spec: free-tier limits change run-times, not
        results).
        """
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,  # PINNED (spec)
        }

    def complete(self, prompt: str) -> str:
        """Send the prompt through the chat route; return the answer text.

        A body WITHOUT `choices` — the upstream pool failing behind an HTTP 200
        (observed live during the first hybrid eval run, 21 Oct 2026) — counts
        as a transient upstream failure (ADR-0002: a fresh identical request
        can plausibly survive) and is re-raised as a 502-class TransportError,
        so the shared classifier retries it with backoff instead of leaking a
        KeyError into the caller.
        """
        payload = self.request_payload(prompt)
        for attempt in range(self.retries + 1):
            try:
                response = self._validated_transport(payload)
                break
            except TransportError as error:
                if not should_retry(error, attempt, self.retries):
                    raise
                self.sleeper(min(30.0, 2.0 ** (attempt + 1)))
        else:  # pragma: no cover — the loop decides inside
            raise TransportError(0, "unreachable: retry loop exhausted")
        if isinstance(response, Mapping):
            usage = response.get("usage") or {}
        else:
            usage = getattr(response, "usage", None) or {}
        if usage.get("prompt_tokens"):
            self.total_prompt_tokens += int(usage["prompt_tokens"])
        if usage.get("completion_tokens"):
            self.total_completion_tokens += int(usage["completion_tokens"])
        message = response["choices"][0]["message"]["content"]
        return message if message is not None else ""

    def _validated_transport(self, payload: dict) -> Any:
        """One transport call, then the body usability check that keeps the
        no-choices shape inside the retry class (never a raw KeyError)."""
        response = self.transport(self.route, payload)
        choices = (
            response.get("choices") if isinstance(response, Mapping)
            else getattr(response, "choices", None)
        )
        if not choices:
            body = (
                json.dumps(response)[:300]
                if isinstance(response, Mapping)
                else str(response)[:300]
            )
            raise TransportError(502, f"chat body unusable (no choices): {body}")
        return response


def _llm_from_block(
    block: Mapping[str, Any],
    *,
    transport: Transport | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> EndpointLLM:
    """The `EndpointLLM` one config block describes (serving.llm / eval.judge_llm shape).

    Provider details live only here (ADR-0001): base_url, model, temperature
    (PINNED to 0 regardless of the block), rate-limit retries, the per-request
    timeout, and the API key resolved through the block (literal `api_key` wins,
    else the `api_key_env` indirection — callers never print or store the key).
    Building touches nothing networked; the transport only fires on `complete`.
    """
    from rag_core.config import resolve_api_key

    return EndpointLLM(
        str(block["base_url"]),
        str(block["model"]),
        transport=transport,
        temperature=0.0,  # PINNED (spec) — whatever the block says
        retries=int(block.get("retries") or DEFAULT_RETRIES),
        timeout=float(block.get("timeout") or DEFAULT_TIMEOUT),
        api_key=resolve_api_key(block),
        sleeper=sleeper,
    )


def serving_llm_from_config(
    config: Mapping[str, Any],
    *,
    transport: Transport | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> EndpointLLM:
    """The answering LLM from the config's `serving.llm` block."""
    return _llm_from_block(config["serving"]["llm"], transport=transport, sleeper=sleeper)


def judge_llm_from_config(
    config: Mapping[str, Any],
    *,
    transport: Transport | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> EndpointLLM:
    """The ragas judge LLM from the config's `eval.judge_llm` block (its OWN endpoint)."""
    return _llm_from_block(config["eval"]["judge_llm"], transport=transport, sleeper=sleeper)
