"""Config layering contract: base config + named overlay deep-merge, name recorded on the result."""

import re

import pytest
import yaml

from rag_core import ingest
from rag_core.config import Config, deep_merge, load_config, resolve_api_key


def write_overlay(config_dir, name, payload):
    path = config_dir / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


@pytest.fixture()
def base_config(tmp_path):
    return load_config("missing-file", config_dir=tmp_path)  # no overlay: pure base


@pytest.mark.parametrize(
    ("path", "keys"),
    [
        pytest.param(
            ("serving", "llm"),
            {"provider", "base_url", "model", "api_key_env", "temperature", "retries", "timeout"},
            id="serving.llm",
        ),
        pytest.param(
            ("embeddings",),
            {
                "provider",
                "base_url",
                "model",
                "dimensions",
                "send_dimensions",
                "api_key_env",
                "batch_size",
                "retries",
                "tokenizer",
                "chunk_max_tokens",  # the chunker's per-chunk budget lives in config (ADR-0001)
                "sparse",
                "cache_path",
            },
            id="embeddings",
        ),
        pytest.param(("store",), {"url", "alias", "upsert_batch_size"}, id="store"),
        pytest.param(("retrieval",), {"top_k", "prefetch_multiplier", "rrf_k"}, id="retrieval"),
        pytest.param(
            ("reranker",), {"enabled", "base_url", "model", "timeout"}, id="reranker"
        ),
    ],
)
def test_base_block_carries_exactly_the_spec_keys(base_config, path, keys):
    block = base_config
    for part in path:
        block = block[part]

    assert set(block) == keys


def test_base_eval_block_carries_the_judge_embeddings_and_limit(base_config):
    assert set(base_config["eval"]) >= {"judge_llm", "embeddings", "limit"}


def test_base_defaults_match_the_spec(base_config):
    """The package's base.yaml is the spec's default stack (overlays move providers)."""
    assert base_config["serving"]["llm"]["temperature"] == 0  # PINNED: runs never vary
    assert base_config["eval"]["judge_llm"]["temperature"] == 0  # the judge pins 0 too
    assert base_config["serving"]["llm"]["timeout"] == 60  # per-request endpoint budget
    assert base_config["embeddings"]["send_dimensions"] is False  # native-dims default
    assert int(base_config["embeddings"]["retries"]) > 0  # 429 backoff is configured
    assert base_config["embeddings"]["model"] == "BAAI/bge-m3"  # the spec stack's model
    assert base_config["embeddings"]["dimensions"] == 1024
    assert base_config["store"]["alias"] == "docs_active"
    assert base_config["retrieval"]["top_k"] == 8
    assert base_config["retrieval"]["rrf_k"] == 60  # the RRF fusion k for hybrid mode
    assert base_config["reranker"]["enabled"] is False
    assert base_config["gold_page_offset"] == 1
    assert base_config["numeric_tolerance"] == 0.01


def test_active_named_config_keeps_every_base_key(base_config):
    """configs/default.yaml overlays base.yaml without dropping a key."""
    config = load_config("default")

    for block in ("serving", "embeddings", "store", "retrieval", "reranker", "eval"):
        assert set(config[block]) >= set(base_config[block]), block


def test_active_named_config_endpoints_are_well_formed():
    """Every endpoint the active config names is usable in shape.

    Which provider and model are operator choices that change between runs: they are
    deliberately NOT pinned here (a test restating config values breaks on every swap).
    API keys come from the git-ignored configs/secrets.yaml and are not asserted.
    """
    config = load_config("default")

    for endpoint in (config["embeddings"], config["serving"]["llm"], config["eval"]["judge_llm"]):
        assert str(endpoint["base_url"]).startswith(("http://", "https://"))
        assert isinstance(endpoint["model"], str) and endpoint["model"]
    dimensions = config["embeddings"]["dimensions"]
    assert isinstance(dimensions, int) and dimensions > 0  # sizes the collection
    collection = ingest.collection_for_model(config["embeddings"]["model"])
    assert re.fullmatch(r"docs_[a-z0-9_]+_v1", collection)  # the sanitizer contract


def test_active_named_config_keeps_the_pinned_invariants():
    """Run-to-run determinism and the off-by-default reranker are contracts, not choices."""
    config = load_config("default")

    assert config["serving"]["llm"]["temperature"] == 0
    assert config["eval"]["judge_llm"]["temperature"] == 0
    assert config["reranker"]["enabled"] is False


def test_overlay_wins_over_nested_base_keys(tmp_path):
    write_overlay(
        tmp_path,
        "alpha",
        {"serving": {"llm": {"retries": 9, "extra_flag": True}}, "retrieval": {"top_k": 3}},
    )

    config = load_config("alpha", config_dir=tmp_path)

    assert config["serving"]["llm"]["retries"] == 9  # overlay wins in nested dicts
    assert config["serving"]["llm"]["extra_flag"] is True  # overlay may add new keys
    assert config["serving"]["llm"]["temperature"] == 0  # untouched base keys survive
    assert config["retrieval"]["top_k"] == 3


def test_lists_replace_instead_of_merge():
    assert deep_merge({"tags": ["a", "b"]}, {"tags": ["c"]}) == {"tags": ["c"]}
    assert deep_merge({"a": {"x": 1}}, {"a": None}) == {"a": None}  # scalar replaces a dict


def test_config_name_is_recorded_on_the_result():
    config = load_config()  # reads the repo configs/ directory; absent today -> base only

    assert config.name == "default"


def test_secrets_overlay_layers_last(tmp_path):
    write_overlay(tmp_path, "alpha", {"serving": {"llm": {"retries": 9}}})
    write_overlay(tmp_path, "secrets", {"serving": {"llm": {"api_key": "sk-local"}}})

    config = load_config("alpha", config_dir=tmp_path)

    assert config["serving"]["llm"]["retries"] == 9  # named overlay still applies
    assert config["serving"]["llm"]["api_key"] == "sk-local"  # secrets sit above everything


def test_resolve_api_key_prefers_the_literal_value():
    block = {"api_key": "sk-local", "api_key_env": "NVIDIA_API_KEY"}

    assert resolve_api_key(block, env={"NVIDIA_API_KEY": "never-read"}) == "sk-local"


def test_resolve_api_key_falls_back_to_env():
    assert resolve_api_key({"api_key_env": "MY_KEY"}, env={"MY_KEY": "from-env"}) == "from-env"


def test_resolve_api_key_without_any_key_is_none():
    assert resolve_api_key({"api_key_env": "MY_KEY"}, env={}) is None
    assert resolve_api_key({}, env={}) is None


def test_overlay_path_name_is_recorded(tmp_path):
    write_overlay(tmp_path, "alpha", {"retrieval": {"top_k": 3}})

    config = load_config("alpha", config_dir=tmp_path)

    assert config.name == "alpha"
    assert isinstance(config, Config)
