from __future__ import annotations

import pytest

from semantic_cache.cache.key import (
    compose_key,
    fingerprint_messages,
    system_prompt_hash,
)
from semantic_cache.cache.ttl import classify_ttl

from .conftest import make_chat_request


def test_compose_key_is_stable_across_whitespace() -> None:
    a = make_chat_request(user="hello   world")
    b = make_chat_request(user="hello world")
    assert compose_key(a).key == compose_key(b).key


def test_compose_key_differs_on_model() -> None:
    a = make_chat_request(user="x", model="gpt-4o-mini")
    b = make_chat_request(user="x", model="gpt-4o")
    assert compose_key(a).key != compose_key(b).key


def test_compose_key_differs_on_system_prompt() -> None:
    a = make_chat_request(user="x", system="be helpful")
    b = make_chat_request(user="x", system="be terse")
    assert compose_key(a).system_prompt_hash != compose_key(b).system_prompt_hash
    assert compose_key(a).key != compose_key(b).key


def test_compose_key_temperature_matters() -> None:
    a = make_chat_request(user="x", temperature=0.0)
    b = make_chat_request(user="x", temperature=0.7)
    assert compose_key(a).key != compose_key(b).key


def test_fingerprint_excludes_system_messages() -> None:
    a = make_chat_request(user="hello", system="ignore me")
    b = make_chat_request(user="hello", system=None)
    assert fingerprint_messages(a.messages) == fingerprint_messages(b.messages)


def test_system_prompt_hash_no_system_is_stable() -> None:
    a = make_chat_request(user="x")
    b = make_chat_request(user="y")
    assert system_prompt_hash(a.messages) == system_prompt_hash(b.messages) == "no-system"


def test_classify_ttl_bypass_above_temp() -> None:
    req = make_chat_request(temperature=1.6)
    d = classify_ttl(
        req,
        high_temp_cutoff=0.4,
        bypass_above_temp=1.5,
        ttl_short_s=60,
        ttl_default_s=300,
        ttl_long_s=600,
    )
    assert d.cacheable is False
    assert d.tier == "bypass"


def test_classify_ttl_long_for_low_temp() -> None:
    req = make_chat_request(temperature=0.0)
    d = classify_ttl(
        req,
        high_temp_cutoff=0.4,
        bypass_above_temp=1.5,
        ttl_short_s=60,
        ttl_default_s=300,
        ttl_long_s=600,
    )
    assert d.cacheable is True
    assert d.tier == "long"


def test_classify_ttl_short_for_creative() -> None:
    req = make_chat_request(temperature=1.0)
    d = classify_ttl(
        req,
        high_temp_cutoff=0.4,
        bypass_above_temp=1.5,
        ttl_short_s=60,
        ttl_default_s=300,
        ttl_long_s=600,
    )
    assert d.tier == "short"


def test_classify_ttl_default_band() -> None:
    req = make_chat_request(temperature=0.6)
    d = classify_ttl(
        req,
        high_temp_cutoff=0.4,
        bypass_above_temp=1.5,
        ttl_short_s=60,
        ttl_default_s=300,
        ttl_long_s=600,
    )
    assert d.tier == "default"


def test_classify_ttl_explicit_override() -> None:
    req = make_chat_request(cache_ttl_s=120)
    d = classify_ttl(
        req,
        high_temp_cutoff=0.4,
        bypass_above_temp=1.5,
        ttl_short_s=60,
        ttl_default_s=300,
        ttl_long_s=600,
    )
    assert d.tier == "override"
    assert d.ttl_seconds == 120


def test_classify_ttl_explicit_bypass_flag() -> None:
    req = make_chat_request(cache_bypass=True, temperature=0.0)
    d = classify_ttl(
        req,
        high_temp_cutoff=0.4,
        bypass_above_temp=1.5,
        ttl_short_s=60,
        ttl_default_s=300,
        ttl_long_s=600,
    )
    assert d.cacheable is False
    assert d.tier == "bypass"


def test_settings_rejects_bad_thresholds() -> None:
    from semantic_cache.config import load_settings

    with pytest.raises(ValueError, match="threshold_low_temp"):
        load_settings(threshold_low_temp=0.99, threshold_high_temp=0.90)
    with pytest.raises(ValueError, match="ttl_short_s"):
        load_settings(ttl_short_s=100, ttl_default_s=50)
