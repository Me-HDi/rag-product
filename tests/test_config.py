"""Config layering contract: base config + named overlay deep-merge, name recorded on the result."""

import yaml

from rag_core.config import Config, deep_merge, load_config, resolve_api_key


def write_overlay(config_dir, name, payload):
    path = config_dir / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


def test_base_defaults_match_the_spec(tmp_path):
    config = load_config("missing-file", config_dir=tmp_path)  # no overlay: pure base

    assert set(config["serving"]["llm"]) == {
        "provider",
        "base_url",
        "model",
        "api_key_env",
        "temperature",
        "retries",
        "timeout",
    }
    assert config["serving"]["llm"]["temperature"] == 0  # PINNED: sampling never varies runs
    assert config["serving"]["llm"]["timeout"] == 60  # per-request endpoint budget

    assert set(config["embeddings"]) == {
        "provider",
        "base_url",
        "model",
        "dimensions",
        "send_dimensions",
        "api_key_env",
        "batch_size",
        "retries",
        "tokenizer",
        "chunk_max_tokens",  # the chunker's per-chunk budget moved into config (ADR-0001)
        "sparse",
        "cache_path",
    }
    assert config["embeddings"]["send_dimensions"] is False  # native-dims serving default
    assert int(config["embeddings"]["retries"]) > 0  # 429 backoff is configured
    assert config["embeddings"]["model"] == "BAAI/bge-m3"  # the ACTIVE model (spec stack)
    assert config["embeddings"]["dimensions"] == 1024
    assert set(config["store"]) == {"url", "alias", "upsert_batch_size"}
    assert config["store"]["alias"] == "docs_active"
    assert set(config["retrieval"]) == {"top_k", "prefetch_multiplier", "rrf_k"}
    assert config["retrieval"]["top_k"] == 8  # spec default
    assert config["retrieval"]["rrf_k"] == 60  # the RRF fusion k for hybrid mode
    assert set(config["reranker"]) == {"enabled", "base_url", "model", "timeout"}
    assert config["reranker"]["enabled"] is False  # off by default
    assert config["eval"]["judge_llm"]["temperature"] == 0  # the judge block pins 0 too
    assert set(config["eval"]) >= {"judge_llm", "embeddings", "limit"}
    assert config["gold_page_offset"] == 1
    assert config["numeric_tolerance"] == 0.01


def test_active_named_config_carries_the_free_tier_hosted_block():
    """configs/default.yaml IS the active named config: a hosted free-tier embeddings block."""
    from rag_core.config import load_config

    config = load_config("default")
    embeddings_block = config["embeddings"]

    assert embeddings_block["base_url"] == "https://openrouter.ai/api/v1"
    assert embeddings_block["model"] == "nvidia/nemotron-3-embed-1b:free"
    assert embeddings_block["dimensions"] == 2048  # the model's NATIVE dimension
    assert embeddings_block["send_dimensions"] is False  # never send `dimensions` to this model
    assert embeddings_block["tokenizer"] == "nvidia/Nemotron-3-Embed-1B-BF16"
    assert isinstance(embeddings_block["api_key"], str) and embeddings_block["api_key"]
    # dimension collection name matches the sanitizer contract
    from rag_core import ingest

    assert ingest.collection_for_model(str(embeddings_block["model"])) == (
        "docs_nvidia_nemotron_3_embed_1b_free_v1"
    )

    # ticket 06 surface on the SAME active config
    serving = config["serving"]["llm"]
    assert serving["base_url"] == "https://openrouter.ai/api/v1"
    assert serving["model"] == "nvidia/nemotron-3.5-super-vl:free"  # user-verified live
    assert serving["temperature"] == 0  # PINNED
    assert isinstance(serving["api_key"], str) and serving["api_key"]  # secrets carry the key
    judge = config["eval"]["judge_llm"]  # ticket 08's block, wired into config now
    assert judge["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert judge["model"] == "gemini-3.8-flash"  # the live free judge (Google AI Studio pool)
    assert isinstance(judge["api_key"], str) and judge["api_key"]
    reranker_block = config["reranker"]  # implemented but OFF by default
    assert reranker_block["base_url"] == "http://localhost:8081"  # local TEI position
    assert reranker_block["enabled"] is False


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
