"""Config layering contract: base config + named overlay deep-merge, name recorded on the result."""

import yaml

from rag_core.config import Config, deep_merge, load_config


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
    }
    assert set(config["embeddings"]) == {
        "provider",
        "base_url",
        "model",
        "dimensions",
        "api_key_env",
    }
    assert set(config["retrieval"]) == {"top_k", "prefetch_multiplier", "rrf_k"}
    assert config["retrieval"]["top_k"] == 8  # spec default
    assert config["reranker"]["enabled"] is False  # off by default
    assert set(config["eval"]) >= {"judge_llm", "embeddings", "limit"}
    assert config["gold_page_offset"] == 1
    assert config["numeric_tolerance"] == 0.01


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


def test_overlay_path_name_is_recorded(tmp_path):
    write_overlay(tmp_path, "alpha", {"retrieval": {"top_k": 3}})

    config = load_config("alpha", config_dir=tmp_path)

    assert config.name == "alpha"
    assert isinstance(config, Config)
