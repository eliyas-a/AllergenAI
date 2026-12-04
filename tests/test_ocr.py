import numpy as np
import pytest
import pytesseract

import ocr
from ocr import Token, parse_text_with_ranges, run_ocr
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


def test_run_ocr_never_raises(fake_prep, monkeypatch):
    def boom(image):
        raise pytesseract.TesseractNotFoundError()
    monkeypatch.setattr(ocr, "extract_tokens", boom)

    result = run_ocr(b"x")
    assert (result.success, result.reason) == (False, ocr.REASON_TESSERACT_MISSING)


def test_low_confidence_is_rejected(fake_prep, monkeypatch):
    monkeypatch.setattr(ocr, "extract_tokens",
                        lambda image: tokens(("Ingredients:", 20), ("salt", 20)))
    assert run_ocr(b"x").reason == ocr.REASON_LOW_CONFIDENCE


def test_confident_text_without_ingredients_is_failure(fake_prep, monkeypatch):
    monkeypatch.setattr(ocr, "extract_tokens",
                        lambda image: tokens(("Nutrition", 90), ("per", 90), ("100g", 90)))
    result = run_ocr(b"x")
    assert (result.success, result.reason) == (False, ocr.REASON_NO_INGREDIENTS)