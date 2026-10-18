"""Embeddings adapters over seams: fake HTTP transport (dense), request-shape seam (sparse).

No network, no docker: the dense adapter is observed through a fake transport
(the URL it posts to and the batched body shape); the sparse client is observed
through the model seam it is handed instead of instantiating FastEmbed itself.
"""

import pytest

from rag_core import embeddings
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


class TestSparseBm25Client:
    def test_sparse_client_shape_comes_from_its_model_seam(self):
        class FakeSparseModel:
            def embed(self, texts):
                # fastembed's SparseEmbedding carries array-backed .indices/.values
                from types import SimpleNamespace

                return [SimpleNamespace(indices=[1, 2], values=[0.5, 0.25]) for _ in texts]

        client = embeddings.Bm25SparseClient(model=FakeSparseModel())

        assert client.embed_sparse(["a", "b"]) == [([1, 2], [0.5, 0.25])] * 2

    def test_bm25_client_never_returns_numpy_not_plain_lists(self):
        class FakeSparseModel:
            def embed(self, texts):
                from types import SimpleNamespace

                import numpy

                return [
                    SimpleNamespace(
                        indices=numpy.array([3, 700_000]), values=numpy.array([1.5, 0.1])
                    )
                    for _ in texts
                ]

        client = embeddings.Bm25SparseClient(model=FakeSparseModel())
        (indices, values), = client.embed_sparse(["text"])

        assert type(indices) is list and type(values) is list

    def test_config_block_drives_the_sparse_model_name(self):
        # the default config names the verified fastembed BM25 model with IDF semantics
        from rag_core.config import load_config

        sparse_block = load_config("default")["embeddings"]["sparse"]
        assert sparse_block["model"] == "Qdrant/bm25"
        assert sparse_block["requires_idf"] is True


class TestCompositeEmbeddings:
    """The protocol object ingest consumes: dense + sparse behind one instance."""

    def test_client_satisfies_the_embeddings_protocol(self):
        transport = FakeTransport()

        class FakeSparseModel:
            def embed(self, texts):
                from types import SimpleNamespace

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
                "model": "openai/text-embedding-3-small",
                "dimensions": 1536,
                "batch_size": 128,
                "sparse": {"model": "Qdrant/bm25"},
            }
        }
        # the dense half builds without touching the network (lazy sparse model)
        client = embeddings.embeddings_from_config(config)
        assert client.dense.model == "openai/text-embedding-3-small"
        assert client.dense.batch_size == 128
        assert client.dense.dimensions == 1536
        assert client.dense.base_url == "https://openrouter.ai/api/v1"
        assert client.dense.route == "https://openrouter.ai/api/v1/embeddings"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
