import pytest

from classifier import ResultTier, classify
from parser import ParsedLabel

FAKE_SYNONYMS = {
    "groundnut": ["peanuts"],
    "peanut butter": ["peanuts"],
    "butter": ["milk"],
    "whey": ["milk"],
    "nut": ["tree nuts"],
    "almond": ["tree nuts"],
    "soy": ["soya"],
}


def fake_lookup(term):
    return FAKE_SYNONYMS.get(term, [])


def fake_terms_for(canonical):
    return [t for t, cs in FAKE_SYNONYMS.items() if canonical in cs]


def run(ingredients, profile, traces=(), low=()):
    parsed = ParsedLabel(ingredients=list(ingredients), trace_terms=list(traces))
    return classify(parsed, profile, list(low), fake_lookup, fake_terms_for)


# Normal
@pytest.mark.parametrize("ingredients, profile, traces, expected", [
    (["sugar", "peanuts"], ["peanuts"], [], ResultTier.CONTAINS),      # direct match
    (["groundnut oil"], ["peanuts"], [], ResultTier.CONTAINS),         # synonym
    (["sugar"], ["tree nuts"], ["nuts"], ResultTier.MAY_CONTAIN),      # trace only
    (["sugar", "cocoa"], ["sesame"], [], ResultTier.SAFE),             # no match
])
def test_tiers(ingredients, profile, traces, expected):
    assert run(ingredients, profile, traces).tier == expected


def test_contains_beats_may_contain():
    result = run(["almonds"], ["tree nuts"], traces=["nuts"])
    assert result.tier == ResultTier.CONTAINS
    assert result.may_contain == []

def test_profile_synonym_matches_label_name():
    assert run(["sugar", "soya"], ["soy"]).tier == ResultTier.CONTAINS

# Boundary
def test_peanut_butter_does_not_flag_milk():
    assert run(["peanut butter"], ["milk"]).tier == ResultTier.SAFE


def test_coconut_is_not_nut():
    assert run(["coconut"], ["tree nuts"]).tier == ResultTier.SAFE


def test_low_conf_turns_safe_into_uncertain():
    assert run(["sugar", "sesme"], ["sesame"], low=["sesme"]).tier == ResultTier.UNCERTAIN


def test_misread_synonym_is_uncertain():
    assert run(["sugar", "graundnut"], ["peanuts"], low=["graundnut"]).tier == ResultTier.UNCERTAIN


def test_unrelated_low_conf_word_stays_safe():
    assert run(["whole milk"], ["chicken"], low=["whole-milk"]).tier == ResultTier.SAFE


def test_low_conf_does_not_hide_contains():
    assert run(["peanuts", "sesme"], ["peanuts"], low=["sesme"]).tier == ResultTier.CONTAINS


# Invalid / error states (must never be Safe)
@pytest.mark.parametrize("parsed, profile, reason", [
    (ParsedLabel(ingredients=[]), ["peanuts"], "NO_INGREDIENTS_FOUND"),
    (ParsedLabel(ingredients=["peanuts"]), [], "EMPTY_PROFILE"),
    (None, ["peanuts"], "PRODUCT_NOT_FOUND"),  # unrecognised barcode
])
def test_error_states(parsed, profile, reason):
    result = classify(parsed, profile, [], fake_lookup, fake_terms_for)
    assert result.tier == ResultTier.ERROR
    assert result.reason == reason


def test_lookup_crash_is_error_not_safe():
    def broken(term):
        raise RuntimeError("database unavailable")
    result = classify(ParsedLabel(ingredients=["sugar"]), ["milk"], [], broken, fake_terms_for)
    assert result.tier == ResultTier.ERROR


# Determinism
def test_same_input_same_output():
    args = (["whey", "groundnut oil", "sesme"], ["peanuts", "milk", "tree nuts"])
    first = run(*args, traces=["nuts"], low=["sesme"]).to_dict()
    for _ in range(50):
        assert run(*args, traces=["nuts"], low=["sesme"]).to_dict() == first
