"""Embeddings adapters: dense vectors from an OpenAI-compatible endpoint, sparse client-side.

Dense: every model endpoint exposing `POST {base_url}/v1/embeddings` with
`{"model": ..., "input": [texts]}` — per ADR-0001 this is the local TEI service
serving bge-m3, but the adapter knows only the route: base_url, model, api key
and batch size come entirely from config, so an endpoint swap is an edit, not a
refactor. Batches flow through a `transport` seam (the only networked spot, one
function) and arrive flattened back into one vector list per input text.

Sparse: FastEmbed's BM25 (`Qdrant/bm25`, idf-corrected against the collection's
own statistics per the `Modifier.IDF` index) computed client-side — the served
endpoint has no sparse route for this model. Vectors come out as plain
`(indices, values)` list tuples, the shape Qdrant named-sparse vectors take.

All of it is assembled config-driven into one object satisfying the
`Embeddings` protocol (`embed` + `embed_sparse`).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

# A transport posts one request: (url, json body) -> parsed json payload. The
# only network seam in this module — tests hand a callable, production builds
# the urllib one below with the configured key baked into its headers.
Transport = Callable[[str, dict], Any]

DEFAULT_DENSE_BATCH_SIZE = 16  # texts per /v1/embeddings request
QDRANT_BM25 = "Qdrant/bm25"


def urllib_transport(api_key: str | None = None) -> Transport:
    """The production transport: plain urllib POST, JSON both ways, optional bearer."""

    def post(url: str, payload: dict) -> Any:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"embeddings request failed [{error.code}]: {detail}") from error

    return post


class EndpointEmbeddings:
    """Dense embeddings from one OpenAI-compatible `{base_url}/v1/embeddings` route."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        transport: Transport | None = None,
        batch_size: int = DEFAULT_DENSE_BATCH_SIZE,
        dimensions: int | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.transport = transport if transport is not None else urllib_transport(api_key)
        self.batch_size = max(1, int(batch_size))
        self.dimensions = dimensions

    @property
    def route(self) -> str:
        """The OpenAI-compatible embeddings route this adapter posts to."""
        return f"{self.base_url}/v1/embeddings"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in batches; return one dense vector per text, input order kept."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self.transport(self.route, {"model": self.model, "input": batch})
            data = sorted(response["data"], key=lambda item: item["index"])
            vectors.extend([list(item["embedding"]) for item in data])
        return vectors


class Bm25SparseClient:
    """Sparse vectors from FastEmbed's BM25, computed client-side.

    `model` is the seam (a FastEmbed `SparseTextEmbedding` in production, any
    stand-in in tests that answers `embed(texts)` with `.indices`/`.values`
    objects); `model_name` selects which one to lazily instantiate — untouched
    until the first `embed_sparse`, so building the client never downloads.
    """

    def __init__(self, *, model: Any = None, model_name: str = QDRANT_BM25) -> None:
        self._model = model
        self.model_name = model_name

    def _ensure_model(self) -> Any:
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    def embed_sparse(self, texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        """(indices, values) list tuples, plain lists — Qdrant sparse-vector shape."""
        model = self._ensure_model()
        return [
            ([int(i) for i in item.indices], [float(v) for v in item.values])
            for item in model.embed(list(texts))
        ]


class EmbeddingClient:
    """Composite `Embeddings`: dense via the endpoint, sparse via BM25 client-side."""

    def __init__(self, dense: EndpointEmbeddings, sparse: Bm25SparseClient) -> None:
        self.dense = dense
        self.sparse = sparse

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.dense.embed(texts)

    def embed_sparse(self, texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        return self.sparse.embed_sparse(texts)


def embeddings_from_config(config: Mapping[str, Any]) -> EmbeddingClient:
    """The `Embeddings` the config's `embeddings:` block describes.

    Provider details live only here (ADR-0001): base_url, model, dimensions,
    batch size, api key resolved through `api_key_env`, and the sparse
    sub-block naming the client-side BM25 model. The sparse model materializes
    on first use — building never touches the network.
    """
    block = config["embeddings"]
    api_key: str | None = None
    if block.get("api_key_env"):
        import os

        api_key = os.environ.get(str(block["api_key_env"])) or None
    dims = block.get("dimensions")
    dense = EndpointEmbeddings(
        str(block["base_url"]),
        str(block["model"]),
        batch_size=int(block.get("batch_size") or DEFAULT_DENSE_BATCH_SIZE),
        dimensions=int(dims) if dims else None,
        api_key=api_key,
    )
    sparse_block = block.get("sparse") or {}
    sparse = Bm25SparseClient(
        model_name=str(sparse_block.get("model") or QDRANT_BM25),
    )
    return EmbeddingClient(dense=dense, sparse=sparse)


def sparse_requires_idf(config: Mapping[str, Any]) -> bool:
    """Whether the configured sparse model expects the IDF collection modifier.

    Verified fact for `Qdrant/bm25` (`requires_idf=True` in fastembed): its
    scores are raw term frequencies and need `Modifier.IDF` on the sparse index.
    The flag is config-declared next to the model name so the collection
    bootstrap never silently assumes the wrong modifier for a swap.
    """
    return bool((config["embeddings"].get("sparse") or {}).get("requires_idf"))
