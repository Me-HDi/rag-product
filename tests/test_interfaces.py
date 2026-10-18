"""Smoke contract for the four provider-agnostic interfaces (ADR-0001 tests at the seams)."""

from rag_core import LLM, Chunk, Embeddings, Reranker, Retriever


class FakeLLM:
    def complete(self, prompt: str) -> str:
        return "cited answer [1]"


class FakeEmbeddings:
    def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]

    def embed_sparse(self, texts):
        return [([1], [0.5]) for _ in texts]


class FakeRetriever:
    def retrieve(self, query, *, mode="dense", top_k=None):
        return []


class FakeReranker:
    def rerank(self, query, chunks):
        return list(chunks)


def test_llm_protocol_is_satisfied_structurally():
    assert isinstance(FakeLLM(), LLM)


def test_embeddings_protocol_is_satisfied_structurally():
    assert isinstance(FakeEmbeddings(), Embeddings)


def test_retriever_protocol_is_satisfied_structurally():
    assert isinstance(FakeRetriever(), Retriever)


def test_reranker_protocol_is_satisfied_structurally():
    assert isinstance(FakeReranker(), Reranker)


def test_chunk_carries_glossary_payload_fields():
    chunk = Chunk(
        doc_id="d1",
        doc_name="AMD_2022_10K",
        page=12,
        section_path=["Item 7"],
        chunk_hash="abc",
        text="Some filing text.",
    )
    assert chunk.doc_name == "AMD_2022_10K"
    assert chunk.page == 12  # served page (1-indexed)
    assert chunk.section_path == ["Item 7"]  # headings path, list[str]
    assert chunk.score is None  # ordered retrieval may attach a score; it stays optional
