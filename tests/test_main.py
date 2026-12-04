from fastapi.testclient import TestClient

import main
from ocr import OCRScanResult

client = TestClient(main.app)


def test_scan_never_succeeds_with_empty_ingredient_list(monkeypatch):
    # OCR "succeeded" but the text parses to nothing: must be an error, not "no allergens"
    monkeypatch.setattr(main, "run_ocr", lambda b: OCRScanResult(success=True, ingredients_text="12%, -"))
    response = client.post("/api/scan", files={"file": ("l.jpg", b"x", "image/jpeg")})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "NO_INGREDIENTS_FOUND"