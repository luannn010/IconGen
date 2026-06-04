"""Tests for prompt assembly. Run: cd svg-generator && pytest tests/test_prompt_builder.py -v"""
import pytest
from app.prompt_builder import apply_trigger, build_prompt


FLAT_PROFILE = {
    "name": "flat-icon",
    "style_prefix": "flat vector icon of ",
    "style_suffix": ", simple shapes, solid fill",
    "negative_prompt": "photorealistic, 3d",
    "steps": 10,
    "cfg": 5.5,
    "threshold": 128,
    "despeckle": True,
    "width": 512,
    "height": 512,
    "vtracer_overrides": {}
}


def test_build_prompt_assembles_correctly():
    full, neg = build_prompt(FLAT_PROFILE, "a house")
    assert full == "flat vector icon of a house, simple shapes, solid fill"
    assert neg == "photorealistic, 3d"


def test_build_prompt_strips_user_whitespace():
    full, neg = build_prompt(FLAT_PROFILE, "  a house  ")
    assert full == "flat vector icon of a house, simple shapes, solid fill"


def test_build_prompt_empty_raises():
    with pytest.raises(ValueError, match="prompt"):
        build_prompt(FLAT_PROFILE, "")


def test_build_prompt_whitespace_only_raises():
    with pytest.raises(ValueError, match="prompt"):
        build_prompt(FLAT_PROFILE, "   ")


def test_build_prompt_missing_prefix_raises():
    bad = dict(FLAT_PROFILE)
    del bad["style_prefix"]
    with pytest.raises(KeyError):
        build_prompt(bad, "a house")


def test_apply_trigger_prepends_keyword():
    assert apply_trigger("flat icon of a house", "icons") == "icons, flat icon of a house"


def test_apply_trigger_empty_returns_unchanged():
    assert apply_trigger("flat icon of a house", "") == "flat icon of a house"


def test_apply_trigger_strips_whitespace_trigger():
    assert apply_trigger("a house", "  icons  ") == "icons, a house"


def test_apply_trigger_none_returns_unchanged():
    assert apply_trigger("a house", None) == "a house"
