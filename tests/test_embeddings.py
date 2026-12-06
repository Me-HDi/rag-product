"""Embeddings adapters over seams: fake HTTP transport (dense), request-shape seam (sparse).

No network, no docker: the dense adapter is observed through a fake transport
(the URL it posts to and the batched body shape); the sparse client is observed
through the model seam it is handed instead of instantiating FastEmbed itself.
"""

from types import SimpleNamespace
from unittest import mock

import numpy
import pytest

from rag_core import embeddings
from rag_core.config import load_config
from rag_core.interfaces import Embeddings


class FakeTransport:
    """The transport seam: records (url, payload); answers a canned embeddings shape."""

    def __init__(self, dim: int = 4) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.dim = dim
        self.batch_size_answers: int | None = None  # echoes len(input) in vector count

    def __call__(self, url: str, payload: dict) -> dict:
        self.calls.append((url, payload))
        count = self.batch_size_answers or len(payload.get("input", []))
        return {
            "data": [
                {"index": i, "embedding": [0.1 * (i + j) for j in range(self.dim)]}
                for i in range(count)
            ]
        }


GOOD_BODY = {"data": [{"index": 0, "embedding": [1.0]}]}


class ScriptedTransport:
    """A transport that raises or returns each scripted outcome in turn (last repeats)."""

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, url: str, payload: dict) -> dict:
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def retrying_adapter(transport, **kwargs):
    """An adapter whose backoffs are recorded instead of slept: (adapter, sleeps)."""
    sleeps: list[float] = []
    adapter = embeddings.EndpointEmbeddings(
        "https://host.example/api/v1", "some/model", transport=transport,
        sleeper=sleeps.append, **kwargs,
    )
    return adapter, sleeps


class TestDenseEndpointEmbeddings:
    def test_posts_to_the_openai_compatible_route_with_model_and_input(self):
        transport = FakeTransport(dim=1536)
        adapter = embeddings.EndpointEmbeddings(
            "https://openrouter.ai/api/v1", "openai/text-embedding-3-small", transport=transport
        )

        vectors = adapter.embed(["hello world"])

        url, payload = transport.calls[0]
        assert url == "https://openrouter.ai/api/v1/embeddings"  # hosted /v1-style base
        assert payload == {
            "model": "openai/text-embedding-3-small",
            "input": ["hello world"],
        }
        assert len(vectors[0]) == 1536

    def test_local_tei_route_follows_the_same_convention(self):
        transport = FakeTransport(dim=1024)
        adapter = embeddings.EndpointEmbeddings(
            "http://localhost:8081/v1", "BAAI/bge-m3", transport=transport
        )

        adapter.embed(["hello"])

        url, _ = transport.calls[0]
        assert url == "http://localhost:8081/v1/embeddings"  # the TEI OpenAI-compatible route

    def test_bare_host_urls_get_the_v1_route_appended(self):
        transport = FakeTransport()
        adapter = embeddings.EndpointEmbeddings(
            "http://localhost:8081/", "BAAI/bge-m3", transport=transport
        )

        adapter.embed(["x"])

        assert transport.calls[0][0] == "http://localhost:8081/v1/embeddings"

    def test_version_carrying_bases_are_never_double_versioned(self):
        """Google's compat root carries `v1beta` mid-path — `/v1` must NOT go on.

        The observed corruption: `.../v1beta/openai` + adapter append = the
        nonexistent route `.../openai/v1/chat/completions`.
        """
        assert embeddings.openai_route_base(
            "https://generativelanguage.googleapis.com/v1beta/openai/"
        ) == "https://generativelanguage.googleapis.com/v1beta/openai"
        assert embeddings.openai_route_base("https://openrouter.ai/api/v1") == (
            "https://openrouter.ai/api/v1"
        )
        assert embeddings.openai_route_base("http://localhost:8081") == (
            "http://localhost:8081/v1"
        )

    def test_transport_classifies_a_stalled_read_as_the_no_response_class(self):
        """A read stall raises bare TimeoutError — it must arrive as TransportError(0).

        urllib only raises HTTPError for real HTTP responses; the stall used to
        escape unclassified, bypassing the ADR-0002 retry policy entirely
        (observed live: Google's compat edge hung past the socket budget).
        """
        transport = embeddings.urllib_transport(api_key="test-key", timeout=60)
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with pytest.raises(embeddings.TransportError) as box:
                transport("https://host.example/v1/chat/completions", {"model": "m"})

        assert box.value.status == 0

    def test_no_response_errors_retry_per_adr_0002(self):
        """Status 0 (stall / no HTTP response) is the 408-class: retry within budget."""
        error = embeddings.TransportError(0, "TimeoutError: the read operation timed out")
        assert embeddings.should_retry(error, attempt=0, retries=3)
        assert embeddings.should_retry(error, attempt=2, retries=3)
        assert not embeddings.should_retry(error, attempt=3, retries=3)

    def test_embed_splits_inputs_into_batches_under_the_batch_size(self):
        transport = FakeTransport()
        adapter = embeddings.EndpointEmbeddings(
            "https://openrouter.ai/api/v1",
            "openai/text-embedding-3-small",
            transport=transport,
            batch_size=64,
        )

        vectors = adapter.embed([f"t{i}" for i in range(130)])

        assert [len(call[1]["input"]) for call in transport.calls] == [64, 64, 2]
        assert len(vectors) == 130  # batches are flattened back into one vector list
        order = [payload["input"][0] for _, payload in transport.calls]
        assert order == ["t0", "t64", "t128"]

    def test_empty_input_makes_no_call(self):
        transport = FakeTransport()
        adapter = embeddings.EndpointEmbeddings(
            "https://openrouter.ai/api/v1", "openai/text-embedding-3-small", transport=transport
        )

        assert adapter.embed([]) == []
        assert transport.calls == []

    def test_dimensions_parameter_is_not_sent_by_default(self):
        """Native-dims serving: no `dimensions` in the body unless config asks for it."""
        transport = FakeTransport()
        adapter = embeddings.EndpointEmbeddings(
            "https://openrouter.ai/api/v1",
            "nvidia/nemotron-3-embed-1b:free",
            transport=transport,
            dimensions=2048,
        )

        adapter.embed(["x"])

        assert transport.calls[0][1] == {"model": "nvidia/nemotron-3-embed-1b:free", "input": ["x"]}
        assert "dimensions" not in transport.calls[0][1]

    def test_dimensions_parameter_goes_out_when_config_asked_for_it(self):
        transport = FakeTransport(dim=12)
        adapter = embeddings.EndpointEmbeddings(
            "https://host.example/api/v1",
            "some/model",
            transport=transport,
            dimensions=12,
            send_dimensions=True,
        )

        adapter.embed(["x"])

        assert transport.calls[0][1] == {
            "model": "some/model",
            "input": ["x"],
            "dimensions": 12,
        }

    def test_usage_is_recorded_for_cost_accounting(self):
        class UsageTransport:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, url: str, payload: dict) -> dict:
                self.calls += 1
                return {
                    "data": [
                        {"index": i, "embedding": [0.0]} for i in range(len(payload["input"]))
                    ],
                    "usage": {"prompt_tokens": 100, "total_tokens": 100},
                }

        transport = UsageTransport()
        adapter = embeddings.EndpointEmbeddings(
            "https://openrouter.ai/api/v1", "openai/text-embedding-3-small", transport=transport
        )

        adapter.embed(["a", "b", "c"])

        assert adapter.total_prompt_tokens == 100 * transport.calls

    @pytest.mark.parametrize(
        "first_failure",
        [
            pytest.param(
                embeddings.TransportError(429, '{"error": "rate limited"}'), id="burst-429"
            ),
            # ADR-0002: transient upstream 5xx retries — query-embed calls must survive eval
            pytest.param(embeddings.TransportError(500, "server flickered"), id="upstream-5xx"),
            # an upstream failure behind HTTP 200 (its chat twin cost a hybrid eval run)
            pytest.param(
                {"error": {"message": "Failed to embed", "code": 502}}, id="200-without-data"
            ),
        ],
    )
    def test_transient_failure_retries_once_with_backoff_then_succeeds(self, first_failure):
        transport = ScriptedTransport(first_failure, GOOD_BODY)
        adapter, sleeps = retrying_adapter(transport)

        vectors = adapter.embed(["x"])

        assert vectors == [[1.0]]
        assert transport.calls == 2  # retried exactly once
        assert sleeps == [2.0]  # exponential backoff starts at 2s

    @pytest.mark.parametrize(
        ("failure", "retries", "status", "backoffs"),
        [
            pytest.param(
                embeddings.TransportError(429, "rate limited"), 3, 429, [2.0, 4.0, 8.0],
                id="429-exhausts-the-configured-retries",
            ),
            pytest.param(
                {"error": {"message": "pool down"}}, 2, 502, [2.0, 4.0],
                id="200-without-data-exhausted-is-502-class",
            ),
            pytest.param(
                embeddings.TransportError(402, "payment required"), 3, 402, [],
                id="non-rate-limit-error-never-retried",
            ),
            # a per-day quota 429 can only succeed after a reset: raise now, never sleep
            pytest.param(
                embeddings.TransportError(
                    429, '{"error": {"limit_source": "openrouter_free_tier_daily"}} 50 per-day'
                ),
                5, 429, [],
                id="daily-quota-429-never-retried",
            ),
        ],
    )
    def test_failure_raises_per_the_retry_taxonomy(self, failure, retries, status, backoffs):
        adapter, sleeps = retrying_adapter(ScriptedTransport(failure), retries=retries)

        with pytest.raises(embeddings.TransportError) as box:
            adapter.embed(["x"])

        assert box.value.status == status
        assert sleeps == backoffs

    def test_200_without_data_names_the_missing_payload(self):
        adapter, _ = retrying_adapter(ScriptedTransport({"error": {}}), retries=0)

        with pytest.raises(embeddings.TransportError) as box:
            adapter.embed(["x"])

        assert "no data" in box.value.detail


class TestEndpointProbe:
    def test_probe_reports_dims_usage_and_latency_for_a_correct_contract(self):
        transport = FakeTransport(dim=2048)
        embedder = embeddings.EmbeddingClient(
            dense=embeddings.EndpointEmbeddings(
                "https://host.example/api/v1",
                "nvidia/nemotron-3-embed-1b:free",
                transport=transport,
            ),
            sparse=embeddings.Bm25SparseClient(model=object()),
        )

        info = embeddings.probe_endpoint(embedder, expected_dimensions=2048)

        assert info["dense_dims"] == 2048
        assert info["texts"] == 2
        assert info["model"] == "nvidia/nemotron-3-embed-1b:free"
        assert info["latency_ms"] >= 0

    def test_probe_refuses_the_bootstrap_when_served_dims_disagree(self):
        transport = FakeTransport(dim=2047)
        embedder = embeddings.EndpointEmbeddings(
            "https://host.example/api/v1", "nvidia/nemotron-3-embed-1b:free", transport=transport
        )

        with pytest.raises(ValueError) as box:
            embeddings.probe_endpoint(embedder, expected_dimensions=2048)

        assert "2047" in str(box.value) and "2048" in str(box.value)
        assert "refusing to bootstrap" in str(box.value)


class TestSparseBm25Client:
    def test_sparse_client_shape_comes_from_its_model_seam(self):
        class FakeSparseModel:
            def embed(self, texts):
                # fastembed's SparseEmbedding carries array-backed .indices/.values

                return [SimpleNamespace(indices=[1, 2], values=[0.5, 0.25]) for _ in texts]

        client = embeddings.Bm25SparseClient(model=FakeSparseModel())

        assert client.embed_sparse(["a", "b"]) == [([1, 2], [0.5, 0.25])] * 2

    def test_bm25_client_never_returns_numpy_not_plain_lists(self):
        class FakeSparseModel:
            def embed(self, texts):
                return [
                    SimpleNamespace(
                        indices=numpy.array([3, 700_000]), values=numpy.array([1.5, 0.1])
                    )
                    for _ in texts
                ]

        client = embeddings.Bm25SparseClient(model=FakeSparseModel())
        (indices, values), = client.embed_sparse(["text"])

        assert type(indices) is list and type(values) is list

    def test_active_config_sparse_block_keeps_idf_semantics(self):
        """BM25 scores only with Qdrant's IDF modifier on; the model name is a choice."""
        sparse_block = load_config("default")["embeddings"]["sparse"]

        assert isinstance(sparse_block["model"], str) and sparse_block["model"]
        assert sparse_block["requires_idf"] is True


class TestEmbedCache:
    def test_key_binds_vectors_to_the_model_that_produced_them(self):
        assert embeddings.EmbedCache.key("model/a", "text") != embeddings.EmbedCache.key(
            "model/b", "text"
        )
        assert embeddings.EmbedCache.key("model/a", "text") == embeddings.EmbedCache.key(
            "model/a", "text"
        )

    def test_entries_survive_a_new_instance(self, tmp_path):
        cache = embeddings.EmbedCache(tmp_path / "embed_cache.jsonl")
        cache.put("m/a", "text one", [0.1, 0.2])

        reloaded = embeddings.EmbedCache(tmp_path / "embed_cache.jsonl")

        assert reloaded.get("m/a", "text one") == [0.1, 0.2]
        assert reloaded.get("m/a", "text two") is None

    def test_fresh_vectors_cache_and_replay_without_a_new_transport_call(self, tmp_path):
        transport = FakeTransport(dim=2048)
        inner = embeddings.EndpointEmbeddings(
            "https://host.example/api/v1",
            "nvidia/nemotron-3-embed-1b:free",
            transport=transport,
        )
        wrapped = embeddings.CachedEmbeddings(inner, embeddings.EmbedCache(tmp_path / "c.jsonl"))

        first = wrapped.embed(["a", "b", "c"])
        calls_after_first = len(transport.calls)

        second = wrapped.embed(["a", "b", "c"])

        assert second == first
        assert len(transport.calls) == calls_after_first  # cache replay: ZERO new requests
        assert wrapped.last_cache_hits == 3
        assert wrapped.total_prompt_tokens == inner.total_prompt_tokens  # accounted upward

    def test_partial_hits_keep_order_and_only_send_misses(self, tmp_path):
        transport = FakeTransport(dim=2048)
        inner = embeddings.EndpointEmbeddings(
            "https://host.example/api/v1", "m", transport=transport
        )
        cache = embeddings.EmbedCache(tmp_path / "c.jsonl")
        cache.put("m", "already paid", [9.9, 9.9])
        wrapped = embeddings.CachedEmbeddings(inner, cache)

        vectors = wrapped.embed(["already paid", "fresh one"])

        assert vectors[0] == [9.9, 9.9]  # the cached vector, first position kept
        assert len(vectors[1]) == 2048  # the fresh vector came back from the transport
        # exactly one fresh text went out to the transport
        assert transport.calls[0][1]["input"] == ["fresh one"]
        assert wrapped.last_cache_hits == 1
        assert len(vectors) == 2

    def test_sparse_is_never_cached_always_recomputed(self, tmp_path):
        class Delegate:
            def __init__(self) -> None:
                self.sparses = 0

            def embed_sparse(self, texts):
                self.sparses += 1
                return [([1], [1.0]) for _ in texts]

        delegate = Delegate()
        wrapped = embeddings.CachedEmbeddings(
            delegate, embeddings.EmbedCache(tmp_path / "c.jsonl")
        )

        wrapped.embed_sparse(["a", "b"])

        assert delegate.sparses == 1  # the delegate ran, not a cache lookup

    def test_config_with_cache_path_wraps_the_client(self, tmp_path, monkeypatch):
        config = {"embeddings": {"base_url": "https://h/api/v1", "model": "m"}}
        monkeypatch.chdir(tmp_path)  # never touch the repo's data dir
        block = dict(config["embeddings"], cache_path=str(tmp_path / "c.jsonl"))
        config = {"embeddings": block}

        wrapped = embeddings.embeddings_from_config(config)
        plain = embeddings.embeddings_from_config(
            {"embeddings": {"base_url": "https://h/api/v1", "model": "m"}}
        )

        assert isinstance(wrapped, embeddings.CachedEmbeddings)
        assert isinstance(plain, embeddings.EmbeddingClient)


class TestCompositeEmbeddings:
    """The protocol object ingest consumes: dense + sparse behind one instance."""

    def test_client_satisfies_the_embeddings_protocol(self):
        transport = FakeTransport()

        class FakeSparseModel:
            def embed(self, texts):
                return [SimpleNamespace(indices=[7], values=[1.0]) for _ in texts]

        client = embeddings.EmbeddingClient(
            dense=embeddings.EndpointEmbeddings(
                "http://localhost:8081", "BAAI/bge-m3", transport=transport
            ),
            sparse=embeddings.Bm25SparseClient(model=FakeSparseModel()),
        )

        assert isinstance(client, Embeddings)
        vectors = client.embed(["q"])
        sparse = client.embed_sparse(["q"])
        assert len(sparse) == 1 and sparse[0] == ([7], [1.0])
        assert vectors and len(vectors[0]) == 4

    def test_builders_are_config_driven(self):
        config = {
            "embeddings": {
                "base_url": "https://openrouter.ai/api/v1",
                "model": "nvidia/nemotron-3-embed-1b:free",
                "dimensions": 2048,
                "send_dimensions": False,
                "retries": 5,
                "batch_size": 64,
                "sparse": {"model": "Qdrant/bm25"},
            }
        }
        # the dense half builds without touching the network (lazy sparse model)
        client = embeddings.embeddings_from_config(config)
        assert client.dense.model == "nvidia/nemotron-3-embed-1b:free"
        assert client.dense.batch_size == 64
        assert client.dense.dimensions == 2048
        assert client.dense.send_dimensions is False
        assert client.dense.retries == 5
        assert client.dense.base_url == "https://openrouter.ai/api/v1"
        assert client.dense.route == "https://openrouter.ai/api/v1/embeddings"
