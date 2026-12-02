from __future__ import annotations

from app.services.normalizer import expand_tokens, tokenize
from app.services.prompt_builder import build_preview_system_prompt


def test_what_people_write_is_treated_as_what_the_catalogue_says():
    # found by running messy descriptions against the work library: each of these was a real miss
    assert "fuse" in expand_tokens({"consumer"})
    assert "waterproofing" in expand_tokens({"tank"})
    assert "dish" in expand_tokens({"dishwasher"})
    assert "connect" in expand_tokens({"hookup"})
    assert "wc" in expand_tokens({"toilet"})
    assert "vanity" in expand_tokens({"basin"})
    assert "replace" in expand_tokens({"change"})


def test_take_out_and_plumb_in_read_as_remove_and_connect():
    assert "remove" in tokenize("take out the old units")
    assert "remove" in tokenize("rip out tiles")
    assert "connect" in tokenize("plumb in the dishwasher")


def test_the_matcher_prompt_carries_the_trade_glossary():
    prompt = build_preview_system_prompt()
    for phrase in (
        '"tanking" = waterproofing',
        '"consumer unit" = fuse board',
        "never reject a row only because the prompt uses a different word",
    ):
        assert phrase in prompt
