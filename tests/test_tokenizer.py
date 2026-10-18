"""The real-tokenizer chunking path, gated to stay offline: skip without a local HF cache.

The smoketest runs build_chunks against the ACTIVE embedding model's real tokenizer
(model id from config `embeddings.model`, BAAI/bge-m3) while the test session is
offline (`HF_HUB_OFFLINE=1` pinned in the test). It only runs when that tokenizer's
HF cache is already present — the acceptance demo run warms the cache, so locally the
skip is rare; a bare CI clone stays network-free and skips with a clear reason.
"""

import pytest

from rag_core import chunking
from rag_core.chunking import build_chunks, resolve_embedding_tokenizer
from tests.unit_filing import UNIT_DOC_NAME

EMBEDDING_MODEL = "BAAI/bge-m3"  # the ACTIVE embedding model per config embeddings


def test_tokenizer_cache_gate_reports_presence_truthfully(tmp_path, monkeypatch):
    fake_cache = tmp_path / "hub"
    monkeypatch.setattr(chunking, "hf_hub_cache_dir", lambda: fake_cache)

    assert chunking.hf_tokenizer_cached(EMBEDDING_MODEL) is False  # nothing downloaded yet

    model_dir = fake_cache / "models--BAAI--bge-m3" / "snapshots" / "abc123"
    model_dir.mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    assert chunking.hf_tokenizer_cached(EMBEDDING_MODEL) is True


@pytest.mark.skipif(
    not chunking.hf_tokenizer_cached(EMBEDDING_MODEL),
    reason="no local HF cache for the BAAI/bge-m3 tokenizer — run the parse demo first "
    "(python -m apps.worker parse) to warm the hub cache; the test session is offline",
)
def test_build_chunks_smoketests_the_real_embedding_tokenizer(unit_parsed_filing, monkeypatch):
    """The HybridChunker tokenizes against the active model, fully offline."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # the session must not reach the hub

    tokenizer = resolve_embedding_tokenizer(EMBEDDING_MODEL)
    chunks = build_chunks(unit_parsed_filing, embedding_tokenizer=tokenizer)

    assert [chunk.text for chunk in chunks] == list(  # actual token-budgeted chunking ran
        {
            "Cash and cash equivalents were 689 million dollars.",
            "Net sales were 34000 million dollars.",
        }
    )
    assert all(1 <= chunk.page <= 2 for chunk in chunks)
    assert all(chunk.chunk_hash for chunk in chunks)
    doc_id_values = {chunk.doc_id for chunk in chunks}
    assert doc_id_values == {chunking.doc_id(UNIT_DOC_NAME)}
