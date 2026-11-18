"""Embeddings adapters: dense vectors from an OpenAI-compatible endpoint, sparse client-side.

Dense: every model endpoint exposing `POST {base_url}/embeddings` with
`{"model": ..., "input": [texts]}` under an OpenAI-style `/v1` API root — per
ADR-0001 the active endpoint comes entirely from config (hosted here, local TEI
as the compose fallback), so an endpoint swap is an edit, not a refactor.
Batches flow through a `transport` seam (the only networked spot, one function)
and arrive flattened back into one vector list per input text. Response usage
fields are summed into `total_prompt_tokens` for cost accounting. Free-tier
hosting rate-limits: 429 responses retry with exponential backoff (`retries`,
config-declared). The `dimensions` request parameter is NEVER sent by default
(`send_dimensions`): the collection is sized by the model's NATIVE dimension
(config `embeddings.dimensions`), which several served models reject as a
request parameter — `probe_endpoint` asserts the returned vector length
against that config value instead.

Sparse: FastEmbed's BM25 (`Qdrant/bm25`, idf-corrected against the collection's
own statistics per the `Modifier.IDF` index) computed client-side — the served
endpoint has no sparse route for this model. Vectors come out as plain
`(indices, values)` list tuples, the shape Qdrant named-sparse vectors take.

All of it is assembled config-driven into one object satisfying the
`Embeddings` protocol (`embed` + `embed_sparse`).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

# A transport posts one request: (url, json body) -> parsed json payload. The
# only network seam in this module — tests hand a callable, production builds
# the urllib one below with the configured key baked into its headers.
Transport = Callable[[str, dict], Any]

DEFAULT_DENSE_BATCH_SIZE = 16  # texts per /v1/embeddings request
DEFAULT_RETRIES = 5  # 429 rate-limit retry attempts (free-tier hosting rate-limits)
QDRANT_BM25 = "Qdrant/bm25"


class TransportError(RuntimeError):
    """A transport-level HTTP failure, carrying the status code for retry decisions."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP request failed [{status}]: {detail}")
        self.status = status
        self.detail = detail


# ONE retry policy for BOTH adapters (embeddings, chat) — ADR-0002. Retried:
# BURST 429 rate limits plus transient upstream failures a fresh identical
# request can plausibly survive (the 408/425 timeout classes and the 5xx
# flicker; observed live: OpenRouter→NVIDIA "Failed to generate completions"
# 502s killing generation attempts mid-run). Fatal (raised immediately):
# client errors, and the DAILY-quota 429 (its detail carries `per-day` —
# retrying within seconds can never succeed and would burn the day's budget).
TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

# Cloudflare-fronted API edges (Groq's is one) answer 403 error-1010 to
# urllib's default `Python-urllib/3.x` signature — the same lesson the PDF
# fetcher learned live (parsing._BROWSER_USER_AGENT): requests ride a
# browser-like User-Agent so the edge treats them as a client, not a bot.
_TRANSPORT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)


def should_retry(error: TransportError, attempt: int, retries: int) -> bool:
    """Whether one transport error is retried with exponential backoff (ADR-0002)."""
    daily = "per-day" in error.detail  # daily-quota 429: only a reset can help
    # status 0 = NO HTTP response at all (stalled read or failed connection):
    # the 408-class "a fresh identical request can plausibly survive" shape —
    # free-tier endpoints stall instead of answering (observed live: Google's
    # compat edge hung past the socket budget, 15 Nov 2026)
    transient = error.status in TRANSIENT_STATUSES or error.status == 0
    return transient and not daily and attempt < retries


def openai_route_base(base_url: str) -> str:
    """The OpenAI-style API root for a `base_url`: `/v1` appended only when no
    version segment exists anywhere in the path.

    Some hosts name the version in the path themselves and must NOT get the
    conventional `/v1` bolted on: Google's OpenAI-compat base
    `.../v1beta/openai` carries `v1beta` mid-path (appending `/v1` produced
    the corrupt route `.../openai/v1/chat/completions`, observed live
    15 Nov 2026), while `/api/v1`-style bases and bare hosts keep working:
    `https://openrouter.ai/api/v1` unchanged, `http://localhost:8081` gets
    `/v1`.
    """
    base = base_url.rstrip("/")
    if re.search(r"/v\d+[a-z]*(?:/|$)", base):
        return base
    return f"{base}/v1"


def urllib_transport(api_key: str | None = None, *, timeout: float | None = None) -> Transport:
    """The production transport: plain urllib POST, JSON both ways, optional bearer.

    `timeout` (seconds) bounds the wait for the response body on the socket —
    the chat adapter passes its configured endpoint budget here.
    """

    def post(url: str, payload: dict) -> Any:
        headers = {"Content-Type": "application/json", "User-Agent": _TRANSPORT_USER_AGENT}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise TransportError(error.code, detail) from error
        except (urllib.error.URLError, TimeoutError) as error:
            # NO HTTP response: stalled read or failed connection (the
            # traceback showed a bare TimeoutError escaping, unclassified,
            # un-retried) — status 0, the retryable no-response class
            raise TransportError(0, f"{type(error).__name__}: {error}") from error

    return post


class EndpointEmbeddings:
    """Dense embeddings from one OpenAI-compatible `{base_url}/embeddings` route.

    `base_url` is OpenAI-style: it names the `/v1` API root (`https://host/api/v1`,
    or a bare address which gets `/v1` appended), and the route is the
    embeddings resource under it — the same shape TEI and every
    OpenAI-compatible host expose.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        transport: Transport | None = None,
        batch_size: int = DEFAULT_DENSE_BATCH_SIZE,
        dimensions: int | None = None,
        send_dimensions: bool = False,
        retries: int = DEFAULT_RETRIES,
        api_key: str | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = openai_route_base(base_url)
        self.model = model
        self.transport = transport if transport is not None else urllib_transport(api_key)
        self.batch_size = max(1, int(batch_size))
        self.dimensions = dimensions
        self.send_dimensions = bool(send_dimensions)
        self.retries = max(0, int(retries))
        self.sleeper = sleeper
        self.total_prompt_tokens = 0  # summed response usage, for cost accounting

    @property
    def route(self) -> str:
        """The OpenAI-compatible embeddings route this adapter posts to."""
        return f"{self.base_url}/embeddings"

    def request_payload(self, input_texts: list[str]) -> dict:
        """One request body. `dimensions` goes out ONLY when the config asks for it:
        several served models reject a dimensions parameter and serve their NATIVE
        dimension, which the collection is sized by instead (config embeddings.dimensions).
        """
        payload: dict = {"model": self.model, "input": input_texts}
        if self.send_dimensions and self.dimensions is not None:
            payload["dimensions"] = self.dimensions
        return payload

    def _post_once(self, payload: dict) -> Any:
        """One transport call, then the body usability check: a 200 WITHOUT
        `data` — an upstream pool failing behind an HTTP 200 — is the same
        transient class as a 5xx (ADR-0002) and raises a 502-class
        TransportError instead of leaking a KeyError into `embed`."""
        response = self.transport(self.route, payload)
        data = (
            response.get("data")
            if isinstance(response, Mapping)
            else getattr(response, "data", None)
        )
        if not data:
            body = (
                json.dumps(response)[:300]
                if isinstance(response, Mapping)
                else str(response)[:300]
            )
            raise TransportError(502, f"embeddings body unusable (no data): {body}")
        return response

    def _transport_with_retries(self, payload: dict) -> Any:
        """One transport call, retried per the ADR-0002 policy (backoff 2s, 4s, 8s...).

        Burst 429 rate limits AND transient upstream failures (the 5xx flicker)
        retry with exponential backoff on the config's shared `retries` budget.
        A 429 that announces a DAILY quota (its detail carries `per-day`) is
        not transient: retrying within seconds cannot ever succeed, so it is
        raised immediately and the per-Filing failure path reports it.
        """
        for attempt in range(self.retries + 1):
            try:
                return self._post_once(payload)
            except TransportError as error:
                if not should_retry(error, attempt, self.retries):
                    raise
                self.sleeper(min(30.0, 2.0 ** (attempt + 1)))
        raise TransportError(0, "unreachable: retry loop exhausted")  # pragma: no cover

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in batches; return one dense vector per text, input order kept."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self._transport_with_retries(self.request_payload(batch))
            usage = response.get("usage") if isinstance(response, Mapping) else None
            if usage and usage.get("prompt_tokens"):
                self.total_prompt_tokens += int(usage["prompt_tokens"])
            data = sorted(response["data"], key=lambda item: item["index"])
            vectors.extend([list(item["embedding"]) for item in data])
        return vectors


class EmbedCache:
    """A persistent append-only dense-vector store, git-ignored JSONL.

    Keys are `sha256(model_id + "\\0" + text)` so a model swap can never recycle
    another model's vectors. One line per entry: `{"key":…, "v":[floats]}` — the
    file is loaded once, appended after each fresh batch, never rewritten.
    """

    def __init__(self, path: str | Any) -> None:
        self.path = Path(path)
        self._entries: dict[str, list[float]] | None = None

    def _load(self) -> dict[str, list[float]]:
        if self._entries is None:
            entries: dict[str, list[float]] = {}
            if self.path.is_file():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        record = json.loads(line)
                        entries[record["key"]] = record["v"]
            self._entries = entries
        return self._entries

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\0{text}".encode("utf-8")).hexdigest()

    def get(self, model: str, text: str) -> list[float] | None:
        return self._load().get(self.key(model, text))

    def put(self, model: str, text: str, vector: list[float]) -> None:
        self._load()[self.key(model, text)] = vector
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps({"key": self.key(model, text), "v": vector}) + "\n")


class CachedEmbeddings:
    """Wraps an `Embeddings`: dense vectors replayed from cache when already paid for.

    Fresh texts go to the wrapped embedder in ONE pass (its own batching applies)
    and land in the cache afterwards; sparse vectors are always recomputed
    client-side (BM25 is local, free, and cheap). Restarted or repeated runs hit
    the cache — a rate-limited provider is never re-billed for work already done.
    """

    def __init__(self, embedder: Any, cache: EmbedCache) -> None:
        self.embedder = embedder
        self.cache = cache
        self.last_cache_hits = 0  # how many vectors the last embed() took from cache

    def model(self) -> str:
        return str(getattr(dense_client(self.embedder), "model", ""))

    @property
    def total_prompt_tokens(self) -> int:
        """Usage of the underlying dense endpoint (cached vectors are free)."""
        return int(getattr(dense_client(self.embedder), "total_prompt_tokens", 0))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model_id = self.model()
        vectors: dict[int, list[float]] = {}
        fresh: list[tuple[int, str]] = []
        for position, text in enumerate(texts):
            cached = self.cache.get(model_id, text)
            if cached is None:
                fresh.append((position, text))
            else:
                vectors[position] = cached
        self.last_cache_hits = len(texts) - len(fresh)
        if fresh:
            fresh_vectors = self.embedder.embed([text for _, text in fresh])
            for (position, text), vector in zip(fresh, fresh_vectors):
                vectors[position] = vector
                self.cache.put(model_id, text, vector)
        return [vectors[position] for position in range(len(texts))]

    def embed_sparse(self, texts: Sequence[str]) -> list:
        return self.embedder.embed_sparse(texts)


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


def dense_client(embedder: Any) -> Any:
    """The dense endpoint object behind an (optionally wrapped) `Embeddings`."""
    target = embedder
    for _ in range(4):
        if hasattr(target, "total_prompt_tokens"):
            return target
        target = getattr(target, "dense", target)
    return target


def probe_endpoint(
    embedder: Any,
    *,
    expected_dimensions: int,
    texts: Sequence[str] = ("hello world", "second probe text"),
) -> dict:
    """Boot-check the configured route BEFORE anything is created: one small embed.

    Asserts the served vector length equals the config dimension the collection
    will be sized by — a mismatch must STOP the run (no collection bootstrap on a
    wrong-sized contract), never be worked around with a guessed size. Returns an
    artifact-ready dict (model id, served dims, latency, usage) — never the key.
    """
    started = time.perf_counter()
    vectors = embedder.embed(list(texts))
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    dims = [len(vector) for vector in vectors]
    if any(dim != expected_dimensions for dim in dims):
        raise ValueError(
            f"probe failed: served dense dims {sorted(set(dims))} but config expects "
            f"{expected_dimensions} — refusing to bootstrap a collection on this contract"
        )
    dense = dense_client(embedder)
    return {
        "model": str(getattr(dense, "model", "")),
        "route": str(getattr(dense, "route", "")),
        "texts": len(vectors),
        "dense_dims": dims if len(set(dims)) > 1 else dims[0],
        "latency_ms": latency_ms,
        "prompt_tokens": getattr(dense, "total_prompt_tokens", 0),
        "send_dimensions": bool(getattr(dense, "send_dimensions", False)),
    }


def embeddings_from_config(config: Mapping[str, Any]) -> EmbeddingClient:
    """The `Embeddings` the config's `embeddings:` block describes.

    Provider details live only here (ADR-0001): base_url, model, dimensions,
    batch_size, whether the `dimensions` request parameter goes out at all,
    rate-limit retries, api key resolved through the block, the sparse
    sub-block naming the client-side BM25 model, and the optional
    `cache_path` (set = dense vectors are stored/replayed across runs). The
    sparse model materializes on first use — building never touches the network.
    """
    block = config["embeddings"]
    # the key a config block resolves to: literal `api_key` (secrets.yaml) wins,
    # else the `api_key_env` indirection — callers never print or store it
    from rag_core.config import resolve_api_key

    api_key = resolve_api_key(block)
    dims = block.get("dimensions")
    dense = EndpointEmbeddings(
        str(block["base_url"]),
        str(block["model"]),
        batch_size=int(block.get("batch_size") or DEFAULT_DENSE_BATCH_SIZE),
        dimensions=int(dims) if dims else None,
        send_dimensions=bool(block.get("send_dimensions")),
        retries=int(block.get("retries") or DEFAULT_RETRIES),
        api_key=api_key,
    )
    sparse_block = block.get("sparse") or {}
    sparse = Bm25SparseClient(
        model_name=str(sparse_block.get("model") or QDRANT_BM25),
    )
    client = EmbeddingClient(dense=dense, sparse=sparse)
    cache_path = block.get("cache_path")
    if cache_path:
        # store round-trip: restarted and repeated runs replay instead of re-billing
        return CachedEmbeddings(client, EmbedCache(str(cache_path)))
    return client


def sparse_requires_idf(config: Mapping[str, Any]) -> bool:
    """Whether the configured sparse model expects the IDF collection modifier.

    Verified fact for `Qdrant/bm25` (`requires_idf=True` in fastembed): its
    scores are raw term frequencies and need `Modifier.IDF` on the sparse index.
    The flag is config-declared next to the model name so the collection
    bootstrap never silently assumes the wrong modifier for a swap.
    """
    return bool((config["embeddings"].get("sparse") or {}).get("requires_idf"))
