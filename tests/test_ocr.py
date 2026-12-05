import numpy as np
import pytest
import pytesseract

import ocr
from ocr import Token, extract_tokens, parse_text_with_ranges, run_ocr
from preprocessing import PreprocessResult


@pytest.fixture
def fake_prep(monkeypatch):
    monkeypatch.setattr(ocr, "preprocess_image",
                        lambda b: PreprocessResult(success=True, image=np.zeros((10, 10), np.uint8)))


def tokens(*pairs):
    return [Token(w, c, c < ocr.WORD_CONF_THRESHOLD, (1, 1, 1)) for w, c in pairs]


def test_parse_no_header_gives_empty_ingredients():
    # no header must mean "nothing found", never an invented list
    assert parse_text_with_ranges("Nutrition per 100g")[0] == ""


@pytest.mark.parametrize("error, expected_reason", [
    (pytesseract.TesseractNotFoundError(), ocr.REASON_TESSERACT_MISSING),
    (RuntimeError("engine crashed"),       ocr.REASON_ENGINE_ERROR),
    (ValueError("bad output"),             ocr.REASON_BAD_OUTPUT),
    (Exception("anything else"),           ocr.REASON_UNEXPECTED),
])
def test_run_ocr_never_raises(fake_prep, monkeypatch, error, expected_reason):
    # Whatever Tesseract throws, run_ocr must return a failure, never crash
    def boom(image):
        raise error
    monkeypatch.setattr(ocr, "extract_tokens", boom)

    result = run_ocr(b"x")
    assert (result.success, result.reason) == (False, expected_reason)


def test_confident_text_without_ingredients_is_failure(fake_prep, monkeypatch):
    monkeypatch.setattr(ocr, "extract_tokens",
                        lambda image: tokens(("Nutrition", 90), ("per", 90), ("100g", 90)))
    result = run_ocr(b"x")
    assert (result.success, result.reason) == (False, ocr.REASON_NO_INGREDIENTS)


@pytest.mark.parametrize("conf, should_succeed", [
    (19.9, False),   # just below MEAN_CONF_THRESHOLD
    (20.0, True),    # exactly on it
])
def test_mean_confidence_boundary(fake_prep, monkeypatch, conf, should_succeed):
    monkeypatch.setattr(ocr, "extract_tokens",
                        lambda image: tokens(("Ingredients:", conf), ("salt", conf)))
    result = run_ocr(b"x")

    assert result.success is should_succeed
    if not should_succeed:
        assert result.reason == ocr.REASON_LOW_CONFIDENCE


@pytest.mark.parametrize("conf, expected_low", [
    (19.9, True),    # just below WORD_CONF_THRESHOLD: flagged
    (20.0, False),   # exactly on it: not flagged
])
def test_word_confidence_boundary(monkeypatch, conf, expected_low):
    fake_data = {
        "text": ["salt"], "conf": [conf],
        "block_num": [1], "par_num": [1], "line_num": [1],
    }
    monkeypatch.setattr(ocr.pytesseract, "image_to_data",
                        lambda *args, **kwargs: fake_data)

    assert extract_tokens(np.zeros((10, 10), np.uint8))[0].is_low_conf is expected_low