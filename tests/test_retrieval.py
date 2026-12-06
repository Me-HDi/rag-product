"""Retriever over a fake Qdrant client seam: dense and hybrid query shapes, payload fidelity.

No network, no docker: the retriever is observed through a fake client (the
collection it queries and the exact query_points kwargs) and a fake embedder
(the dense/sparse query vectors). The Chunks' payload fidelity is the real
contract — fields must survive the store round-trip unchanged.
"""

import pytest

from rag_core import retrieval
from rag_core.config import load_config
from rag_core.ingest import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from rag_core.interfaces import Chunk, Retriever

PAYLOAD_FIELDS = ["doc_id", "doc_name", "page", "section_path", "chunk_hash", "text"]

STORED_PAYLOAD = [
    {
        "doc_id": "u1",
        "doc_name": "AMD_2022_10K",
        "page": 33,
        "section_path": ["Item 8", "Statements"],
        "chunk_hash": "a" * 64,
        "text": "Total current assets were 1,349 million dollars.",
    },
    {
        "doc_id": "u2",
        "doc_name": "AMCOR_2023_10K",
        "page": 57,
        "section_path": [],
        "chunk_hash": "b" * 64,
        "text": "The quick ratio improved from 0.67 to 0.69 times.",
    },
]


class FakeQueryClient:
    """The client seam: records query_points kwargs; returns canned scored points."""

    def __init__(self, points: list[dict]) -> None:
        self.points = points
        self.calls: list[dict] = []

    def query_points(self, collection: str, **kwargs) -> dict:
        self.calls.append({"collection": collection, **kwargs})
        return {"points": self.points}


class FakeQueryEmbedder:
    """The embedder seam: records texts; returns fixed dense + sparse shapes."""

    def __init__(self) -> None:
        self.embed_text: list[str] = []
        self.sparse_text: list[str] = []

    def embed(self, texts):
        self.embed_text.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_sparse(self, texts):
        self.sparse_text.extend(texts)
        return [([3, 7], [1.0, 2.0]) for _ in texts]


def scored(payload: dict, score: float) -> dict:
    def point(payload, score):
        return {"id": payload["chunk_hash"], "payload": payload, "score": score}

    return point(payload, score)


def fake_points() -> list[dict]:
    return [
        scored(STORED_PAYLOAD[0], 0.91),
        scored(STORED_PAYLOAD[1], 0.74),
    ]


def make_retriever(client, embedder, **overrides) -> retrieval.QdrantRetriever:
    params = {
        "collection": "docs_active",
        "top_k": 8,
        "prefetch_multiplier": 4,
        "rrf_k": 60,
    }
    params.update(overrides)
    return retrieval.QdrantRetriever(client, embedder, **params)


class TestDenseMode:
    def test_single_query_points_call_against_the_alias(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder())

        chunks = retriever.retrieve("What is the FY2023 quick ratio?", mode="dense")

        assert chunks  # types enter the test below

        assert len(client.calls) == 1  # ONE call — dense needs no prefetch
        call = client.calls[0]
        assert call["collection"] == "docs_active"  # reads follow the alias
        assert call["using"] == DENSE_VECTOR_NAME
        assert call["query"] == [0.1, 0.2, 0.3]  # the query text's dense vector
        assert call["limit"] == 8  # top_k from config/constructor
        assert "prefetch" not in call  # dense is a single bare query, no prefetch stages

    def test_chunks_carry_the_six_payload_fields_plus_score(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder())

        chunks = retriever.retrieve("q", mode="dense")

        first = chunks[0]
        assert isinstance(first, Chunk)
        assert first.doc_id == "u1"
        assert first.doc_name == "AMD_2022_10K"
        assert first.page == 33  # served page (1-indexed) survives the round-trip
        assert first.section_path == ["Item 8", "Statements"]
        assert first.chunk_hash == "a" * 64
        assert first.text == STORED_PAYLOAD[0]["text"]
        assert first.score == pytest.approx(0.91)

    def test_ordering_follows_the_store_not_the_names(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder())

        chunks = retriever.retrieve("q", mode="dense")

        assert [c.doc_name for c in chunks] == ["AMD_2022_10K", "AMCOR_2023_10K"]

    def test_top_k_override_sizes_the_call(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder())

        retriever.retrieve("q", mode="dense", top_k=3)

        assert client.calls[0]["limit"] == 3

    def test_only_the_six_payload_fields_are_requested(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder())

        retriever.retrieve("q", mode="dense")

        assert set(client.calls[0]["with_payload"]) == set(PAYLOAD_FIELDS)


class TestHybridMode:
    def test_prefetch_of_both_named_vectors_fused_with_rrf(self):
        client = FakeQueryClient(fake_points())
        embedder = FakeQueryEmbedder()
        retriever = make_retriever(client, embedder)

        chunks = retriever.retrieve("FY2023 quick ratio?", mode="hybrid")

        assert len(client.calls) == 1  # ONE fused call
        call = client.calls[0]
        prefetch = call["prefetch"]
        assert len(prefetch) == 2
        dense_prefetch, sparse_prefetch = prefetch
        assert dense_prefetch.using == DENSE_VECTOR_NAME
        assert dense_prefetch.query == [0.1, 0.2, 0.3]
        # prefetch is WIDER than the top_k cut (fusion needs competition)
        assert dense_prefetch.limit == 32  # top_k 8 x prefetch_multiplier 4
        assert sparse_prefetch.using == SPARSE_VECTOR_NAME
        assert sparse_prefetch.limit == 32
        # the sparse half is the BM25 query vector, indices/values shape
        assert sparse_prefetch.query.indices == [3, 7]
        assert sparse_prefetch.query.values == [1.0, 2.0]
        # the fusion: config-named rrf_k=60 goes out explicitly
        assert call["query"].rrf.k == 60
        assert call["limit"] == 8  # the CUT stays top_k
        assert "FY2023 quick ratio?" in embedder.embed_text  # the SAME query text, both halves
        assert "FY2023 quick ratio?" in embedder.sparse_text
        assert [c.score for c in chunks] == pytest.approx([0.91, 0.74])

    def test_config_rrf_k_is_sent_as_the_explicit_rrf_k(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder(), rrf_k=17)

        retriever.retrieve("q", mode="hybrid")

        assert client.calls[0]["query"].rrf.k == 17

    def test_unset_rrf_k_falls_back_to_plain_rrf_fusion(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder(), rrf_k=None)

        retriever.retrieve("q", mode="hybrid")

        query = client.calls[0]["query"]
        assert query.fusion == "rrf"

    def test_prefetch_multiplier_widens_the_prefetch(self):
        client = FakeQueryClient(fake_points())
        retriever = make_retriever(client, FakeQueryEmbedder(), prefetch_multiplier=2, top_k=3)

        retriever.retrieve("q", mode="hybrid")

        assert all(stage.limit == 6 for stage in client.calls[0]["prefetch"])


class TestModeValidation:
    def test_unknown_mode_raises_instead_of_silently_sounding_dense(self):
        client = FakeQueryClient(fake_points())

        with pytest.raises(ValueError) as box:
            make_retriever(client, FakeQueryEmbedder()).retrieve("q", mode="semantic")  # type: ignore[arg-type]

        assert "semantic" in str(box.value)
        assert client.calls == []


class TestRetrieverConfigAndProtocol:
    def test_client_satisfies_the_retriever_protocol(self):
        client = FakeQueryClient(fake_points())
        assert isinstance(
            make_retriever(client, FakeQueryEmbedder(), rrf_k=None), Retriever
        )

    def test_retriever_from_config_uses_alias_and_retrieval_block(self):
        client = FakeQueryClient(fake_points())
        embedder = FakeQueryEmbedder()
        config = {
            "store": {"url": "http://localhost:6333", "alias": "docs_active"},
            "retrieval": {"top_k": 5, "prefetch_multiplier": 3, "rrf_k": 42},
            "embeddings": {"model": "nvidia/nemotron-3-embed-1b:free"},
        }

        retriever = retrieval.retriever_from_config(
            config, client=client, embedder=embedder
        )

        assert retriever.collection == "docs_active"
        assert retriever.top_k == 5
        retriever.retrieve("q", mode="hybrid")
        assert client.calls[0]["query"].rrf.k == 42

    def test_retriever_from_config_falls_back_to_the_model_collection_without_alias(self):
        client = FakeQueryClient(fake_points())
        config = {
            "store": {"url": "http://localhost:6333", "alias": None},
            "retrieval": {"top_k": 8, "prefetch_multiplier": 4, "rrf_k": 60},
            "embeddings": {"model": "some/Model"},
        }

        retriever = retrieval.retriever_from_config(config, client=client,
                                                    embedder=FakeQueryEmbedder())

        assert retriever.collection == "docs_some_model_v1"  # the sanitizer contract

    def test_active_config_builds_the_alias_read_path(self):
        """The ACTIVE config reads through the store alias (a fake client: no Qdrant)."""
        config = load_config("default")

        retriever = retrieval.retriever_from_config(config, client=FakeQueryClient([]))

        assert retriever.collection == config["store"]["alias"]
        assert retriever.top_k == config["retrieval"]["top_k"]
        assert retriever.rrf_k == config["retrieval"]["rrf_k"]
        assert retriever.embedder is not None  # built from the embeddings block (lazy sparse)
