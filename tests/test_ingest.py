"""Ticket-04 unit seams (no docker, no Qdrant server, no network):

- collection naming: the sanitized `docs_<embedding-model>_v1` name;
- embeddings adapters: dense route shape over a fake transport, sparse client
  over a fastembed request-shape seam (covered in tests/test_embeddings.py);
- the ingest pipeline over a fake client seam: upsert payloads carry the six
  contractual fields with point ids matching `chunking.point_id`, and alias +
  stale-deletion calls happen with expected arguments on full vs limited runs.

The Fakes replay the REAL REST shapes: qdrant models are constructed offline
(pydantic, no network) exactly as `rag_core.ingest` builds them in production.
"""

import json

import pytest
from qdrant_client import models as qmodels

from rag_core import chunking, ingest
from rag_core.interfaces import Chunk
from tests.unit_filing import WordTokenizer, unit_document

EMBEDDING_MODEL = "BAAI/bge-m3"
COLLECTION = "docs_baai_bge_m3_v1"


class TestCollectionNaming:
    """The collection of an embedding model: `docs_<embedding-model>_v1`, sanitized."""

    def test_active_default_model_names_the_expected_collection(self):
        # the ADR-0001 stack: BAAI/bge-m3 dense — the worked example from the spec
        assert ingest.collection_for_model("BAAI/bge-m3") == "docs_baai_bge_m3_v1"

    def test_active_hosted_model_names_yet_another_collection(self):
        assert ingest.collection_for_model("openai/text-embedding-3-small") == (
            "docs_openai_text_embedding_3_small_v1"
        )

    def test_active_free_tier_model_names_its_collection(self):
        # digits survive sanitization (`1b` is alphanumeric); the colon suffix runs together
        assert ingest.collection_for_model("nvidia/nemotron-3-embed-1b:free") == (
            "docs_nvidia_nemotron_3_embed_1b_free_v1"
        )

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


class FakeClient:
    """The client seam: every qdrant call the ingest pipeline may make, with state."""

    def __init__(self) -> None:
        self.collections: dict[str, dict] = {}
        self.upserts: list[tuple[str, list]] = []  # (collection, points) per call
        self.deletes: list[tuple[str, object]] = []
        self.alias_ops: list[object] = []
        self.aliases: list[qmodels.AliasDescription] = []
        self.count_calls: list[tuple[str, bool]] = []

    # -- collections ----------------------------------------------------
    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(
        self, collection_name: str, *, vectors_config: object, sparse_vectors_config: object
    ) -> bool:
        self.collections[collection_name] = {
            "vectors_config": vectors_config,
            "sparse_vectors_config": sparse_vectors_config,
        }
        return True

    # -- points ---------------------------------------------------------
    def upsert(self, collection_name: str, *, points: list, wait: bool = True) -> bool:
        self.upserts.append((collection_name, points))
        return True

    def delete(self, collection_name: str, points_selector: object) -> bool:
        self.deletes.append((collection_name, points_selector))
        return True

    def count(self, collection_name: str, *, exact: bool = True):
        """The point-count observation the idempotency proof is built on."""
        from types import SimpleNamespace

        self.count_calls.append((collection_name, exact))
        return SimpleNamespace(count=len(self.stored_ids()))

    def stored_points(self) -> dict[str, dict]:
        points: dict[str, dict] = {}
        for collection, batch in self.upserts:
            for point in batch:
                points[str(point.id)] = point.payload  # later upserts overwrite same ids
        return points

    def stored_ids(self) -> set[str]:
        return set(self.stored_points())

    # -- aliases --------------------------------------------------------
    def get_aliases(self) -> qmodels.CollectionsAliasesResponse:
        return qmodels.CollectionsAliasesResponse(aliases=list(self.aliases))

    def update_collection_aliases(self, *, change_aliases_operations: list) -> None:
        for operation in change_aliases_operations:
            self.alias_ops.append(operation)
            delete_op = getattr(operation, "delete_alias", None)
            if delete_op is not None:
                self.aliases = [a for a in self.aliases if a.alias_name != delete_op.alias_name]
            create_op = getattr(operation, "create_alias", None)
            if create_op is not None:
                self.aliases = [
                    a for a in self.aliases if a.alias_name != create_op.alias_name
                ]
                self.aliases.append(
                    qmodels.AliasDescription(
                        alias_name=create_op.alias_name,
                        collection_name=create_op.collection_name,
                    )
                )


class NoopEmbedder:
    """The embedder seam: constant dense vectors, one stable sparse shape."""

    def __init__(self) -> None:
        self.embed_batches: list[int] = []
        self.sparse_batches: list[int] = []

    def embed(self, texts):
        self.embed_batches.append(len(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_sparse(self, texts):
        self.sparse_batches.append(len(texts))
        return [([9], [1.0]) for _ in texts]


# -- the offline fixture Filing: real ParsedFiling, real HybridChunker -------------


def unit_parsed_filing(doc_name: str = "UNIT_2023_10K"):
    from rag_core.parsing import ParsedFiling, page_infos

    document = unit_document()
    return ParsedFiling(doc_name=doc_name, document=document, pages=page_infos(document))


def unit_chunks(doc_name: str = "UNIT_2023_10K") -> list[Chunk]:
    """The offline 2-page Filing, chunked with the WordTokenizer stand-in: 2 Chunks."""
    return chunking.build_chunks(unit_parsed_filing(doc_name), embedding_tokenizer=WordTokenizer())


class TestEnsureCollection:
    def test_missing_collection_is_created_with_named_dense_and_sparse_vectors(self):
        client = FakeClient()

        ingest.ensure_collection(client, COLLECTION, dimensions=1024, sparse_idf=True)

        created = client.collections[COLLECTION]
        dense = created["vectors_config"][ingest.DENSE_VECTOR_NAME]
        sparse = created["sparse_vectors_config"][ingest.SPARSE_VECTOR_NAME]
        assert dense.size == 1024 and dense.distance == qmodels.Distance.COSINE
        assert sparse.modifier == qmodels.Modifier.IDF

    def test_existing_collection_is_a_noop(self):
        client = FakeClient()
        client.collections[COLLECTION] = {"preexisting": True}

        ingest.ensure_collection(client, COLLECTION, dimensions=1024, sparse_idf=True)

        assert client.collections[COLLECTION] == {"preexisting": True}  # untouched
        # no duplicate creation happened
        assert "vectors_config" not in client.collections[COLLECTION]

    def test_sparse_index_without_idf_when_the_model_does_not_want_it(self):
        client = FakeClient()

        ingest.ensure_collection(client, COLLECTION, dimensions=8, sparse_idf=False)

        sparse = client.collections[COLLECTION]["sparse_vectors_config"]["sparse"]
        assert sparse.modifier == qmodels.Modifier.NONE


class TestCountPoints:
    def test_a_missing_collection_counts_as_zero(self):
        client = FakeClient()

        assert ingest.count_points(client, "docs_missing_v1") == 0
        assert client.count_calls == []  # no count call: the probe never 404s on first runs

    def test_counts_the_stored_points_of_an_existing_collection(self):
        client = FakeClient()
        client.create_collection("docs_x_v1", vectors_config={}, sparse_vectors_config={})
        client.upsert("docs_x_v1", points=[stand_in_points(unit_chunks())[0]])

        assert ingest.count_points(client, "docs_x_v1") == 1
        assert client.count_calls == [("docs_x_v1", True)]


class TestBuildPoints:
    def test_points_carry_point_id_and_the_six_contractual_payload_fields(self):
        chunks = unit_chunks()
        dense = [[0.1, 0.2, 0.3] for _ in chunks]
        sparse = [([9], [1.0]) for _ in chunks]

        points = ingest.build_points(chunks, dense_vectors=dense, sparse_vectors=sparse)

        for chunk, point in zip(chunks, points):
            expected_id = chunking.point_id(chunk.doc_id, chunk.chunk_hash)
            assert str(point.id) == expected_id
            assert point.payload == {
                "doc_id": chunk.doc_id,
                "doc_name": chunk.doc_name,
                "page": chunk.page,
                "section_path": chunk.section_path,
                "chunk_hash": chunk.chunk_hash,
                "text": chunk.text,
            }
            assert point.vector["dense"] == [0.1, 0.2, 0.3]
            assert point.vector["sparse"].indices == [9]
            assert point.vector["sparse"].values == [1.0]

    def test_point_ids_are_deterministic_across_rebuilds(self):
        first = stand_in_points(unit_chunks())
        second = stand_in_points(unit_chunks())
        assert [str(point.id) for point in first] == [str(point.id) for point in second]

    def test_payload_round_trips_plain_json(self):
        points = stand_in_points(unit_chunks())

        json.dumps(points[0].payload)  # the stage-log representation is JSON


def _stand_in_embeddings(
    count: int,
) -> tuple[list[list[float]], list[tuple[list[int], list[float]]]]:
    return ([[0.1, 0.2, 0.3]] * count, [([9], [1.0])] * count)


def stand_in_points(chunks):
    """build_points over the stand-in dense/sparse shapes."""
    dense, sparse = _stand_in_embeddings(len(chunks))
    return ingest.build_points(chunks, dense_vectors=dense, sparse_vectors=sparse)


class TestPublishAlias:
    def test_alias_swaps_from_another_collection_with_delete_then_create(self):
        client = FakeClient()
        client.aliases = [
            qmodels.AliasDescription(alias_name="docs_active", collection_name="docs_other_v1")
        ]

        previous = ingest.publish_alias(client, COLLECTION, alias="docs_active")

        assert previous == "docs_other_v1"
        deletes = [op.delete_alias for op in client.alias_ops if getattr(op, "delete_alias", None)]
        creates = [op.create_alias for op in client.alias_ops if getattr(op, "create_alias", None)]
        assert [d.alias_name for d in deletes] == ["docs_active"]
        assert creates == [
            qmodels.CreateAlias(collection_name=COLLECTION, alias_name="docs_active")
        ]
        assert [(a.alias_name, a.collection_name) for a in client.aliases] == [
            ("docs_active", COLLECTION)
        ]  # alias ends up pointing at exactly one collection

    def test_alias_already_on_the_target_collection_is_a_noop(self):
        client = FakeClient()
        client.aliases = [
            qmodels.AliasDescription(alias_name="docs_active", collection_name=COLLECTION)
        ]

        ingest.publish_alias(client, COLLECTION, alias="docs_active")

        assert client.alias_ops == []  # nothing rewritten

    def test_fresh_collection_gets_a_first_alias_create(self):
        client = FakeClient()

        previous = ingest.publish_alias(client, COLLECTION, alias="docs_active")

        assert previous is None
        creates = [
            op.create_alias for op in client.alias_ops if getattr(op, "create_alias", None)
        ]
        assert creates == [
            qmodels.CreateAlias(collection_name=COLLECTION, alias_name="docs_active")
        ]


class TestActiveCollection:
    def test_reads_resolve_through_the_alias(self):
        client = FakeClient()
        client.aliases = [
            qmodels.AliasDescription(alias_name="docs_active", collection_name="docs_scratch_v1")
        ]

        assert ingest.active_collection(client, EMBEDDING_MODEL) == "docs_scratch_v1"

    def test_without_an_alias_the_active_collection_is_the_model_collection(self):
        client = FakeClient()

        assert ingest.active_collection(client, EMBEDDING_MODEL) == COLLECTION


class TestDeleteStalePoints:
    def test_selector_survives_everything_but_the_listed_filings(self):
        client = FakeClient()

        ingest.delete_stale_points(client, COLLECTION, present_doc_names=["KEEP_A", "KEEP_B"])

        (collection, selector), = client.deletes
        assert collection == COLLECTION
        excluded = selector.filter.must_not[0].match.any
        assert sorted(excluded) == ["KEEP_A", "KEEP_B"]


class TestIngestPlaylist:
    """The end-to-end pipeline over the fake client + fake parse seam."""

    @staticmethod
    def run(client: FakeClient, playlist: list[str], *, full_list: bool) -> ingest.IngestReport:
        def offline_parse(doc_name, **_): return unit_parsed_filing(doc_name)

        return ingest.ingest_playlist(
            client,
            NoopEmbedder(),
            playlist,
            embedding_model=EMBEDDING_MODEL,
            dimensions=8,
            full_list=full_list,
            parse=offline_parse,
        )

    def test_full_run_upserts_all_chunks_and_publishes_the_alias(self):
        client = FakeClient()
        playlist = ["UNIT_2023_10K", "DOC_B_2023_10K"]

        report = self.run(client, playlist, full_list=True)

        assert report.collection == COLLECTION
        assert report.chunk_count == 4  # the fixture yields two chunks per Filing
        assert set(client.stored_points()) == {
            str(chunking.point_id(chunk.doc_id, chunk.chunk_hash))
            for chunk in unit_chunks("UNIT_2023_10K") + unit_chunks("DOC_B_2023_10K")
        }
        creates = [op.create_alias for op in client.alias_ops if getattr(op, "create_alias", None)]
        assert len(creates) == 1  # exactly one publish
        assert creates[0].collection_name == COLLECTION

    def test_limited_run_never_deletes_and_never_publishes_the_alias(self):
        client = FakeClient()

        report = self.run(client, ["UNIT_2023_10K"], full_list=False)

        assert report.collection == COLLECTION  # the slice grows the model collection
        assert client.deletes == []  # a partial run is not an intent to shrink
        assert client.alias_ops == []  # alias publishes only after a FULL success

    def test_full_run_deletes_filings_no_longer_on_the_list(self):
        client = FakeClient()
        client.aliases = [
            qmodels.AliasDescription(alias_name="docs_active", collection_name=COLLECTION)
        ]

        self.run(client, ["UNIT_2023_10K"], full_list=True)

        (collection, selector), = client.deletes
        assert collection == COLLECTION
        excluded = selector.filter.must_not[0].match.any
        assert excluded == ["UNIT_2023_10K"]  # nothing off the list survives

    def test_second_full_run_hits_the_same_point_ids(self):
        client = FakeClient()

        first = self.run(client, ["UNIT_2023_10K"], full_list=True)
        ids_first = client.stored_ids()
        second = self.run(client, ["UNIT_2023_10K"], full_list=True)

        assert client.stored_ids() == ids_first  # unchanged point count, same keys
        assert first.chunk_count == second.chunk_count  # every upsert overwrote the value
        assert len(client.upserts) == 2  # the re-run really went through the upserts again

    def test_flaky_filing_does_not_block_others_but_no_alias_publishes(self):
        """A failing Filing is reported; an incomplete run is not a full success."""
        client = FakeClient()

        def flaky_parse(doc_name, **_):
            if doc_name == "DOC_B_2023_10K":
                raise RuntimeError("flaky parse")
            return unit_parsed_filing(doc_name)

        report = ingest.ingest_playlist(
            client,
            NoopEmbedder(),
            ["UNIT_2023_10K", "DOC_B_2023_10K"],
            embedding_model=EMBEDDING_MODEL,
            dimensions=8,
            full_list=True,
            parse=flaky_parse,
        )

        assert report.failures == ["DOC_B_2023_10K"]
        assert client.alias_ops == []  # NOT published over an incomplete corpus
        assert len(client.upserts) == 1  # the healthy Filing still went up

    def test_embed_failure_fails_the_filing_and_others_still_ingest(self):
        """The embed stage holds the same live: quota-ran-out does NOT kill the run."""
        client = FakeClient()

        class ExhaustedEmbedder:
            def embed(self, texts):
                raise RuntimeError("daily embeddings quota exhausted")

            def embed_sparse(self, texts):  # BM25 is client-side and would still work
                return []

        report = ingest.ingest_playlist(
            client,
            ExhaustedEmbedder(),
            ["UNIT_2023_10K", "DOC_B_2023_10K"],
            embedding_model=EMBEDDING_MODEL,
            dimensions=8,
            full_list=True,
            parse=lambda name, **_: unit_parsed_filing(name),
        )

        assert report.failures == ["UNIT_2023_10K", "DOC_B_2023_10K"]
        assert client.upserts == []  # nothing upserted over a dead embedder
        assert client.alias_ops == []  # and no alias over an incomplete corpus


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
