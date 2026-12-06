"""Chat LLM adapter over a fake transport seam: URL, body, answer extraction, 429 backoff.

No network: like the embeddings suite, the adapter is observed through a fake
transport (the URL it posts to and the body shape it sends), plus the config
builders (temperature PINNED, key resolution). A scripted answer comes back.
"""

import pytest

from rag_core import llm
from rag_core.config import load_config
from rag_core.interfaces import LLM


class FakeTransport:
    """The transport seam: records (url, payload); answers a canned chat shape."""

    def __init__(self, content: str = "The quick ratio is 0.69 [1].") -> None:
        self.calls: list[tuple[str, dict]] = []
        self.content = content

    def __call__(self, url: str, payload: dict) -> dict:
        self.calls.append((url, payload))
        return {
            "choices": [{"message": {"role": "assistant", "content": self.content}}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 5, "total_tokens": 22},
        }


class TestChatEndpoint:
    def test_posts_to_the_openai_compatible_chat_route_with_model_and_prompt(self):
        transport = FakeTransport()
        adapter = llm.EndpointLLM(
            "https://openrouter.ai/api/v1", "nvidia/nemotron-3.5-super-vl:free", transport=transport
        )

        answer = adapter.complete("Answer from the sources:\n[1] ...")

        url, payload = transport.calls[0]
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert payload["model"] == "nvidia/nemotron-3.5-super-vl:free"
        assert payload["messages"] == [
            {"role": "user", "content": "Answer from the sources:\n[1] ..."}
        ]
        assert payload["temperature"] == 0  # PINNED: sampling never varies runs
        assert answer == "The quick ratio is 0.69 [1]."

    def test_bare_host_urls_get_the_v1_route_appended(self):
        transport = FakeTransport()
        adapter = llm.EndpointLLM("http://localhost:8081", "some/model", transport=transport)

        adapter.complete("q")

        assert transport.calls[0][0] == "http://localhost:8081/v1/chat/completions"

    def test_is_an_llm_behind_the_protocol(self):
        assert isinstance(
            llm.EndpointLLM("https://host.example/api/v1", "m", transport=FakeTransport()), LLM
        )

    def test_usage_is_recorded_for_cost_accounting(self):
        transport = FakeTransport()

        adapter = llm.EndpointLLM("https://host.example/api/v1", "m", transport=transport)
        adapter.complete("one")
        adapter.complete("two")

        assert adapter.total_prompt_tokens == 17 * 2
        assert adapter.total_completion_tokens == 5 * 2

    def test_none_content_comes_back_as_an_empty_string(self):
        class NullTransport:
            def __call__(self, url: str, payload: dict) -> dict:
                return {"choices": [{"message": {"role": "assistant", "content": None}}]}

        adapter = llm.EndpointLLM("https://host.example/api/v1", "m", transport=NullTransport())

        assert adapter.complete("q") == ""


class TestRateLimitBackoff:
    def test_429_retries_with_backoff_then_succeeds(self):
        class RateLimitedTransport:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, url: str, payload: dict) -> dict:
                self.calls += 1
                if self.calls == 1:
                    raise llm.TransportError(429, '{"error": "rate limited, burst"}')
                return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

        sleeps: list[float] = []
        adapter = llm.EndpointLLM(
            "https://host.example/api/v1",
            "m",
            transport=RateLimitedTransport(),
            sleeper=sleeps.append,
        )

        assert adapter.complete("q") == "ok"
        assert sleeps == [2.0]  # exponential backoff starts at 2s

    def test_429_gives_up_after_the_configured_retries(self):
        sleeps: list[float] = []

        def always_limited(url: str, payload: dict) -> dict:
            raise llm.TransportError(429, "rate limited")

        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=always_limited, retries=2,
            sleeper=sleeps.append,
        )

        with pytest.raises(llm.TransportError):
            adapter.complete("q")

        assert sleeps == [2.0, 4.0]  # attempts stop; the budget is left alone from here

    def test_transient_upstream_5xx_retries_with_backoff_then_succeeds(self):
        """ADR-0002: upstream 5xx flicker retries (the observed live OpenRouter→NVIDIA 502s)."""

        class FlakeyUpstreamTransport:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, url: str, payload: dict) -> dict:
                self.calls += 1
                if self.calls == 1:
                    raise llm.TransportError(502, '{"error": "Failed to generate completions"}')
                return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

        sleeps: list[float] = []
        transport = FlakeyUpstreamTransport()
        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=transport, sleeper=sleeps.append
        )

        assert adapter.complete("q") == "ok"
        assert transport.calls == 2  # the 502 was retried exactly once
        assert sleeps == [2.0]  # exponential backoff starts at 2s

    def test_transient_5xx_gives_up_after_the_configured_retries(self):
        """5xx retries share the same configured budget — eval rows burn at most `retries`."""
        sleeps: list[float] = []

        def always_down(url: str, payload: dict) -> dict:
            raise llm.TransportError(503, "upstream unavailable")

        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=always_down, retries=2,
            sleeper=sleeps.append,
        )

        with pytest.raises(llm.TransportError) as box:
            adapter.complete("q")

        assert box.value.status == 503
        assert sleeps == [2.0, 4.0]  # one sleep per retry, then exhausted

    def test_client_errors_are_never_retried(self):
        sleeps: list[float] = []

        def broken_schema(url: str, payload: dict) -> dict:
            raise llm.TransportError(400, "bad request")

        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=broken_schema, sleeper=sleeps.append
        )

        with pytest.raises(llm.TransportError) as box:
            adapter.complete("q")

        assert box.value.status == 400
        assert sleeps == []  # no retry: a client error is a dead end, not a flake

    def test_http_200_without_choices_is_a_transient_failure_retried(self):
        """The live failure class (eval hybrid run, 21 Oct 2026): the pool fails behind
        an HTTP 200 with no `choices` — classified transient (ADR-0002), retried."""
        sleeps: list[float] = []
        calls = {"n": 0}

        def unusable_then_good(url: str, payload: dict) -> dict:
            calls["n"] += 1
            if calls["n"] == 1:
                return {"error": {"message": "Failed to generate completions", "code": 502}}
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=unusable_then_good,
            sleeper=sleeps.append,
        )

        assert adapter.complete("q") == "ok"
        assert sleeps == [2.0]  # the unusable body cost one backoff, not a crash

    def test_http_200_without_choices_exhausted_raises_transport_error(self):
        sleeps: list[float] = []

        def always_unusable(url: str, payload: dict) -> dict:
            return {"error": {"message": "pool down"}}

        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=always_unusable, retries=2,
            sleeper=sleeps.append,
        )

        with pytest.raises(llm.TransportError) as box:
            adapter.complete("q")

        assert box.value.status == 502  # 502-CLASS: routed through the shared classifier
        assert "no choices" in box.value.detail
        assert sleeps == [2.0, 4.0]

    def test_daily_quota_429s_are_not_retried(self):
        """A per-day 429 has no future within seconds — never burn request budget on sleep."""
        sleeps: list[float] = []

        def daily_limited(url: str, payload: dict) -> dict:
            raise llm.TransportError(
                429, '{"error": {"limit_source": "openrouter_free_tier_daily"}} hits per-day limit'
            )

        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=daily_limited, retries=5,
            sleeper=sleeps.append,
        )

        with pytest.raises(llm.TransportError) as box:
            adapter.complete("q")

        assert box.value.status == 429
        assert sleeps == []

    def test_payload_carries_exactly_the_pinned_temperature_regardless_of_init(self):
        """A non-zero constructed temperature never leaks into the pinned request."""
        transport = FakeTransport()
        adapter = llm.EndpointLLM(
            "https://host.example/api/v1", "m", transport=transport, temperature=0.7
        )

        adapter.complete("q")

        assert llm.EndpointLLM.request_payload(adapter, "x")["temperature"] == 0
        assert transport.calls[0][1]["temperature"] == 0


class TestConfigBuilders:
    """The config-driven wiring: every provider detail comes from the block (ADR-0001)."""

    def test_serving_llm_builds_from_the_config_block(self):
        config = {
            "serving": {
                "llm": {
                    "base_url": "https://openrouter.ai/api/v1",
                    "model": "nvidia/nemotron-3.5-super-vl:free",
                    "temperature": 0.5,  # a rogue overlay value must not unpin the adapter
                    "retries": 3,
                    "timeout": 30,
                }
            }
        }

        adapter = llm.serving_llm_from_config(config)

        assert adapter.model == "nvidia/nemotron-3.5-super-vl:free"
        assert adapter.base_url == "https://openrouter.ai/api/v1"
        assert adapter.route == "https://openrouter.ai/api/v1/chat/completions"
        assert adapter.temperature == 0.0  # PINNED
        assert adapter.retries == 3
        assert adapter.timeout == 30.0
        assert isinstance(adapter, LLM)

    def test_judge_llm_builds_from_its_own_block(self):
        config = {
            "eval": {
                "judge_llm": {
                    "base_url": "https://openrouter.ai/api/v1",
                    "model": "minimax/minimax-m3.1-flash:free",
                    "retries": 3,
                    "timeout": 60,
                }
            }
        }

        adapter = llm.judge_llm_from_config(config)

        assert adapter.model == "minimax/minimax-m3.1-flash:free"
        assert adapter.temperature == 0.0  # the judge pins 0 too

    def test_api_key_is_taken_from_the_block_never_printed(self):
        config = {"serving": {"llm": {"base_url": "https://h/api/v1", "model": "m",
                                       "api_key": "sk-local-secret"}}}

        adapter = llm.serving_llm_from_config(config)

        # the key lives ONLY inside the production transport closure — no attribute exposes it
        assert not any("sk-local-secret" in str(vars(adapter)) for _ in [0])

    def test_active_config_builds_both_adapters_from_their_own_blocks(self):
        """The ACTIVE config wires serving and judge adapters, each from its own block
        (values are compared to config, not restated: model swaps must not break this)."""
        config = load_config("default")

        serving = llm.serving_llm_from_config(config)
        judge = llm.judge_llm_from_config(config)

        assert serving.model == config["serving"]["llm"]["model"]
        assert serving.base_url == config["serving"]["llm"]["base_url"]
        assert judge.model == config["eval"]["judge_llm"]["model"]


class TestRetriedTransportStaysOffTheNetworkUntilAsked:
    def test_production_transport_is_built_only_into_the_closure(self):
        """Without an injected fake, building an adapter must not touch the network."""
        adapter = llm.EndpointLLM("https://host.example/api/v1", "m")

        assert callable(adapter.transport)  # rest, until complete() fires it
