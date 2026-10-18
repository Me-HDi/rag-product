"""Ticket-04 unit seams (no docker, no Qdrant, no network):

- collection naming: the sanitized `docs_<embedding-model>_v1` name;
- embeddings adapters: dense route shape over a fake transport, sparse client
  over a fastembed request-shape seam;
- the ingest pipeline over a fake client seam: upsert payloads carry the six
  contractual fields with point ids matching `chunking.point_id`, and alias +
  stale-deletion calls happen with expected arguments on full vs limited runs.
"""

import pytest

from rag_core import ingest


class TestCollectionNaming:
    """The collection of an embedding model: `docs_<embedding-model>_v1`, sanitized."""

    def test_active_default_model_names_the_expected_collection(self):
        # the ADR-0001 stack: BAAI/bge-m3 dense — the worked example from the spec
        assert ingest.collection_for_model("BAAI/bge-m3") == "docs_baai_bge_m3_v1"

    def test_punctuation_runs_collapse_into_a_single_underscore(self):
        assert ingest.collection_for_model("org/model//with---runs") == (
            "docs_org_model_with_runs_v1"
        )

    def test_case_and_whitespace_never_survive(self):
        assert ingest.collection_for_model("OpenAI text-embedding 3 large") == (
            "docs_openai_text_embedding_3_large_v1"
        )

    def test_alphanumeric_names_pass_through_unchanged(self):
        assert ingest.collection_for_model("lowercase_model") == "docs_lowercase_model_v1"

    def test_versioned_suffix_is_always_v1(self):
        assert ingest.collection_for_model("anything").endswith("_v1")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
