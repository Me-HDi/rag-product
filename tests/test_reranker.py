"""Reranker over a fake transport seam: the TEI-shaped /rerank body, ordering, the gate.

No network and no live rerank anywhere (the composed TEI serves embeddings, not
a reranker): the client is observed through a fake transport — the route it
posts to, the request body shape, and how the response's best-first results
reorder the candidate Chunks.
"""

import pytest

from rag_core import reranker
from rag_core.interfaces import Chunk, Reranker


def candidate(rank: int, text: str | None = None) -> Chunk:
    return Chunk(
        doc_id=f"doc-{rank}",
        doc_name="AMD_2022_10K",
        page=rank,
        section_path=["Item 7"],
        chunk_hash=f"hash-{rank}",
        text=text or f"candidate text {rank}",
        score=0.5 * (4 - rank) / 3,  # some earlier retrieval score to be replaced
    )


class FakeRerankTransport:
    """The transport seam: records (url, payload); answers a canned TEI shape.

    `order` names candidate indices (0-based into texts) best-first.
    """

    def __init__(self, order: list[int], scores: list[float] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.order = order
        self.scores = scores or [1.0 - 0.1 * i for i in range(len(order))]

    def __call__(self, url: str, payload: dict) -> dict:
        self.calls.append((url, payload))
        return {
            "results": [
                {"index": index, "score": score}
                for index, score in zip(self.order, self.scores)
            ]
        }


class TestTeiRerankShape:
    def test_posts_to_the_tei_rerank_route_with_query_and_texts(self):
        transport = FakeRerankTransport(order=[1, 0])
        client = reranker.TeiReranker("http://localhost:8081", transport=transport)

        client.rerank("quick ratio question", [candidate(0), candidate(1)])

        url, payload = transport.calls[0]
        assert url == "http://localhost:8081/rerank"
        assert payload["query"] == "quick ratio question"
        assert payload["texts"] == ["candidate text 0", "candidate text 1"]
        assert payload["raw_scores"] is True  # comparable scores, not squashed
        assert payload["return_text"] is False  # text is already present

    def test_results_reorder_the_candidates_best_first(self):
        transport = FakeRerankTransport(order=[2, 0, 1])
        client = reranker.TeiReranker("http://localhost:8081", transport=transport)

        chunks = client.rerank("q", [candidate(0), candidate(1), candidate(2)])

        assert [c.chunk_hash for c in chunks] == ["hash-2", "hash-0", "hash-1"]

    def test_chunk_identity_is_preserved_and_score_is_replaced(self):
        transport = FakeRerankTransport(order=[0], scores=[0.97])
        client = reranker.TeiReranker("http://localhost:8081", transport=transport)
        original = candidate(0)

        (chunk,) = client.rerank("q", [original])

        assert chunk == Chunk(  # every field intact, EXCEPT the score of this stage
            doc_id=original.doc_id,
            doc_name=original.doc_name,
            page=original.page,
            section_path=original.section_path,
            chunk_hash=original.chunk_hash,
            text=original.text,
            score=0.97,
        )

    def test_empty_candidates_never_fire_a_request(self):
        transport = FakeRerankTransport(order=[])
        client = reranker.TeiReranker("http://localhost:8081", transport=transport)

        assert client.rerank("q", []) == []
        assert transport.calls == []


class TestRerankerGate:
    def test_the_client_satisfies_the_reranker_protocol(self):
        client = reranker.TeiReranker("http://localhost:8081", transport=FakeRerankTransport([0]))
        assert isinstance(client, Reranker)

    def test_enabled_false_by_config_means_no_reranker_at_all(self):
        config = {
            "reranker": {
                "enabled": False,
                "base_url": "http://localhost:8081",
                "timeout": 60,
            }
        }

        assert reranker.reranker_if_enabled(config) is None  # the default state

    def test_enabled_true_builds_the_engine_from_the_block(self):
        config = {
            "reranker": {
                "enabled": True,
                "base_url": "http://localhost:8081",
                "timeout": 60,
            }
        }

        client = reranker.reranker_if_enabled(config)

        assert isinstance(client, reranker.TeiReranker)
        assert client.route == "http://localhost:8081/rerank"
        assert client.timeout == 60.0

    def test_missing_reranker_block_gates_off(self):
        assert reranker.reranker_if_enabled({}) is None

    def test_forcing_builds_regardless_of_the_enabled_gate(self):
        """tei_reranker_from_config ignores the gate — the CALLER decides (CLI --rerank)."""
        config = {
            "reranker": {
                "enabled": False,
                "base_url": "http://localhost:8081",
                "timeout": 45,
            }
        }

        client = reranker.tei_reranker_from_config(config)

        assert client.route == "http://localhost:8081/rerank"
        assert client.timeout == 45.0

    def test_building_from_a_block_touches_nothing_networked(self):
        client = reranker.TeiReranker("http://localhost:8081")

        assert callable(client.transport)  # the production transport waits, unused


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
