import pytest

from parser import (
    candidate_forms,
    clean_ingredients,
    extract_trace_terms,
    find_low_conf_ingredients,
    normalise_term,
)

@pytest.mark.parametrize("raw, expected", [
    ("Wheat Flour", "wheat flour"),
    ("Sugar (12%)", "sugar"),            # percentage removed
    ("Cow\u2019s Milk", "cow's milk"),   # curly apostrophe folded
])
def test_normalise_term_normal(raw, expected):
    assert normalise_term(raw) == expected


@pytest.mark.parametrize("raw", ["", "12%", "and", "a"])
def test_normalise_term_rejects_junk(raw):
    # Numbers, filler words and 1-character fragments must not become ingredients
    assert normalise_term(raw) == ""


def test_clean_ingredients_flattens_nested_brackets():
    result = clean_ingredients("Chocolate (sugar, cocoa butter (milk))")
    assert result == ["chocolate", "sugar", "cocoa butter", "milk"]


def test_clean_ingredients_unclosed_bracket_keeps_contents():
    # OCR often drops a closing bracket; the allergen inside must not be lost
    assert clean_ingredients("Oil (palm, peanut") == ["oil", "palm", "peanut"]


def test_extract_trace_terms():
    statements = ["May contain traces of nuts, sesame seeds and lupin."]
    assert extract_trace_terms(statements) == ["nuts", "sesame seeds", "lupin"]


def test_candidate_forms_whole_words_only():
    # "coconut" must never produce "nut" (substring matching would cause false alarms)
    assert "nut" not in candidate_forms("coconut")
    assert "sesame" in candidate_forms("sesame seeds")

def test_low_conf_matches_whole_words_only():
    # "oil" must flag "olive oil" but not "boil in bag rice"
    ingredients = ["olive oil", "boil in bag rice"]
    assert find_low_conf_ingredients(ingredients, ["oil"]) == ["olive oil"]