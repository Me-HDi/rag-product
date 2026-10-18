"""FinanceBench question-data fetcher: the two benchmark JSONLs into `data/`, idempotently.

`data/` is git-ignored milestone storage — benchmark data never enters version control.
Only files missing on disk are downloaded, so re-runs (and partial-failure retries) fetch
nothing extra. The fetch seam `fetch(target_path, url)` is injectable; it defaults to
`http_fetch`.

Upstream: the FinanceBench authors' own repo `patronus-ai/financebench` on GitHub. The
HuggingFace mirrors (`mitinthefield/financebench`, `Plaban81/financebench`) are gated and
answer HTTP 401 to anonymous resolve requests, while this upstream serves the same files
byte-identical to the verified reference copies (checked md5) at the paths below.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

DATA_DIR = Path("data")

UPSTREAM_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data"
QUESTIONS_FILE = "financebench_open_source.jsonl"
DOC_INFO_FILE = "financebench_document_information.jsonl"

DOWNLOADS: Mapping[str, str] = {
    QUESTIONS_FILE: f"{UPSTREAM_BASE}/{QUESTIONS_FILE}",
    DOC_INFO_FILE: f"{UPSTREAM_BASE}/{DOC_INFO_FILE}",
}

Fetch = Callable[[Path, str], None]


def fetch_missing(data_dir: Path = DATA_DIR, *, fetch: Fetch | None = None) -> list[str]:
    """Download each benchmark file missing from `data_dir`; return the names fetched.

    Present files are left untouched (file-exists check only, no markers), so a second
    call with a satisfied `data_dir` performs zero fetches and returns `[]`.
    """
    fetcher = http_fetch if fetch is None else fetch
    fetched: list[str] = []
    for name, url in DOWNLOADS.items():
        target = Path(data_dir) / name
        if target.is_file():
            continue
        fetcher(target, url)
        fetched.append(name)
    return fetched


def http_fetch(
    target: Path, url: str, *, headers: Mapping[str, str] | None = None, timeout: float = 300.0
) -> None:
    """Download `url` to `target` through a `.part` scratch file, then rename into place.

    `headers` extends the seam for fetchers that need request decoration (the PDF
    fetcher toggles User-Agent on 403); the default benchmark fetch is unchanged.
    A socket-level timeout raises URLError — the stubborn PDF fetcher retries those.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers=dict(headers or {}))
    with urllib.request.urlopen(request, timeout=timeout) as response, scratch.open("wb") as sink:
        shutil.copyfileobj(response, sink)
    scratch.replace(target)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse a JSON-lines file: one record per non-blank line."""
    with Path(path).open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]
