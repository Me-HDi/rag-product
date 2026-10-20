"""Reranker: a TEI-shaped POST `/rerank` client, OFF by default (`reranker.enabled`).

TEI's rerank route is `POST {base_url}/rerank` with
`{"query": ..., "texts": [...], "raw_scores": true, "return_text": false, "truncate": true}`
and answers `{"results": [{"index": <position in texts>, "score": ...}, ...]}`,
best score first. This client sends exactly that shape (the transport is the
only networked spot, shared with the other endpoint adapters).

This milestone's composed TEI serves a bge-m3 EMBEDDING model — `/rerank` needs
a reranker-serving TEI (a compose position, deliberately left commented), so
the stage is seam-tested with a fake transport only and NO live rerank is
attempted anywhere. `reranker.enabled` is false in config by default: the stage
never quietly enters the baseline (spec user story 15); the ask CLI's `--rerank`
forces exactly one call when asked. On a rerank, each Chunk's score field IS
re-attached (it carries the score of its most recent ranking stage — the
retrieval score is replaced), and order is the reranker's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from rag_core.embeddings import Transport, urllib_transport
from rag_core.interfaces import Chunk

DEFAULT_TIMEOUT = 60.0  # seconds per rerank request

RERANK_PAYLOAD_FIELDS = ("raw_scores", "return_text", "truncate")


class TeiReranker:
    """The `Reranker` over one TEI `/rerank` route: query + candidates in, reordered out."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: Transport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.transport = (
            transport
            if transport is not None
            else urllib_transport(api_key, timeout=self.timeout)
        )

    @property
    def route(self) -> str:
        """The TEI rerank route this adapter posts to."""
        return f"{self.base_url}/rerank"

    def rerank(self, query: str, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Re-score the candidates against the query; return them best-first.

        Zero candidates rerank to zero (an empty call never fires — the
        pipeline's no-source path skips the stage entirely, which the gate
        keeps hold of).
        """
        if not chunks:
            return []
        payload = {
            "query": query,
            "texts": [chunk.text for chunk in chunks],
            "raw_scores": True,  # comparable scores, not squashed probabilities
            "return_text": False,  # text is already here — only indices+scores return
            "truncate": True,  # over-budget texts drop tails, never the request
        }
        response = self.transport(self.route, payload)
        results = (
            response.get("results") if isinstance(response, Mapping) else response["results"]
        ) or []
        ordered: list[Chunk] = []
        for result in results:
            index = int(result["index"])
            score = float(result["score"])
            chunk = chunks[index]
            ordered.append(
                dataclasses.replace(chunk, score=score)  # the stage's own score lands here
            )
        return ordered


def tei_reranker_from_config(
    config: Mapping[str, Any], *, transport: Transport | None = None
) -> TeiReranker:
    """The reranker the config's `reranker` block names: base_url, timeout.

    Builds REGARDLESS of `reranker.enabled` — the gate is the caller's policy
    (see `reranker_if_enabled`), so a forced `--rerank` call can drive the same
    engine the config names. Building touches nothing networked.
    """
    block = config["reranker"]
    return TeiReranker(
        str(block["base_url"]),
        timeout=float(block.get("timeout") or DEFAULT_TIMEOUT),
        transport=transport,
    )


def reranker_if_enabled(
    config: Mapping[str, Any], *, transport: Transport | None = None
) -> TeiReranker | None:
    """The configured reranker ONLY when `reranker.enabled` says so — else None.

    The gate: enabled is false in config by default, so the default path never
    reranks, whatever endpoint happens to be reachable today.
    """
    if not bool((config.get("reranker") or {}).get("enabled")):
        return None
    return tei_reranker_from_config(config, transport=transport)
