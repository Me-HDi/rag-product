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
        transport = FakeTransport(dim=1024)
        adapter = embeddings.EndpointEmbeddings(
            "http://localhost:8081", "BAAI/bge-m3", transport=transport
        )

        vectors = adapter.embed(["hello world"])

        url, payload = transport.calls[0]
        assert url == "http://localhost:8081/v1/embeddings"
        assert payload == {"model": "BAAI/bge-m3", "input": ["hello world"]}
        assert len(vectors[0]) == 1024

    def test_trailing_slash_and_v1_in_base_url_are_tolerated(self):
        adapter = embeddings.EndpointEmbeddings(
            "http://localhost:8081/", "BAAI/bge-m3", transport=FakeTransport()
        )
        transport_v1 = FakeTransport()
        adapter_v1 = embeddings.EndpointEmbeddings(
            "http://localhost:8081/v1", "BAAI/bge-m3", transport=transport_v1
        )

        adapter.embed(["x"])
        adapter_v1.embed(["x"])

        # both spellings land on the same canonical route
        assert adapter.transport.calls[0][0] == "http://localhost:8081/v1/embeddings"
        assert transport_v1.calls[0][0] == "http://localhost:8081/v1/embeddings"

    def test_embed_splits_inputs_into_batches_under_the_batch_size(self):
        transport = FakeTransport()
        adapter = embeddings.EndpointEmbeddings(
            "http://localhost:8081", "BAAI/bge-m3", transport=transport, batch_size=2
        )

        vectors = adapter.embed(["a", "b", "c", "d", "e"])

        assert [len(call[1]["input"]) for call in transport.calls] == [2, 2, 1]
        assert len(vectors) == 5  # batches are flattened back into one vector list
        order = [payload["input"][0] for _, payload in transport.calls]
        assert order == ["a", "c", "e"]

    def test_empty_input_makes_no_call(self):
        transport = FakeTransport()
        adapter = embeddings.EndpointEmbeddings(
            "http://localhost:8081", "BAAI/bge-m3", transport=transport
        )

        assert adapter.embed([]) == []
        assert transport.calls == []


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
                "base_url": "http://localhost:8081",
                "model": "BAAI/bge-m3",
                "dimensions": 1024,
                "batch_size": 8,
                "sparse": {"model": "Qdrant/bm25"},
            }
        }
        # the sparse model materializes lazily — building never touches the network
        client = embeddings.embeddings_from_config(config)
        assert client.dense.model == "BAAI/bge-m3"
        assert client.dense.batch_size == 8
        assert client.dense.base_url == "http://localhost:8081"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
