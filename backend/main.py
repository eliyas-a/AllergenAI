import base64
import shutil
from pathlib import Path

import cv2
import pytesseract
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import FileResponse, JSONResponse

from preprocessing import preprocess_image
from ocr import run_ocr, REASON_NO_INGREDIENTS
from parser import parse_ocr_result
from classifier import classify, label_allergens, ResultTier
from db import init_db, get_profile, add_allergen, remove_allergen, clear_profile, clean_name

# Locate the Tesseract binary on PATH
tesseract_path = shutil.which("tesseract") or "/usr/bin/tesseract"
pytesseract.pytesseract.tesseract_cmd = tesseract_path

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI()
init_db()

# What the user sees for each failure reason
ERROR_MESSAGES = {
    "NO_IMAGE": "No image was received. Please choose a photo.",
    "INVALID_IMAGE_DECODE": "That file couldn't be read as an image. Please upload a JPG or PNG.",
    "PIPELINE_ERROR": "Something went wrong processing that image. Please try again.",
    "NO_TEXT_DETECTED": "No text was found. Make sure the label fills the photo.",
    "LOW_CONFIDENCE": "The text was hard to read. Try better lighting and fewer shadows.",
    "NO_INGREDIENTS_FOUND": "Couldn't find an ingredients list in that photo.",
    "TESSERACT_NOT_FOUND": "The text reader isn't installed on this device. Please contact support.",
    "OCR_ENGINE_ERROR": "The text reader ran into a problem. Please try again.",
    "OCR_OUTPUT_INVALID": "The text reader gave an unexpected result. Please retake the photo.",
    "OCR_UNEXPECTED_ERROR": "Something unexpected went wrong. Please try again.",
    "EMPTY_INPUT": "No image was received. Please choose a photo.",
    "EMPTY_PROFILE": "Add at least one allergen to your profile before scanning.",
    "PRODUCT_NOT_FOUND": "That product wasn't recognised. Try scanning the ingredients label instead.",
    "CLASSIFIER_ERROR": "Couldn't check this label against your allergens. Please try again.",
}


def error_response(code: str, message: str, status: int = 400, extra: dict | None = None):
    """One error shape for everything: {"success": false, "error": {...}}"""
    content = {"success": False, "error": {"code": code, "message": message}}
    if extra:
        content.update(extra)
    return JSONResponse(status_code=status, content=content)


def preprocessed_preview(image_bytes: bytes) -> str | None:
    """Returns the preprocessed image as base64 PNG for the test page, or None."""
    pre = preprocess_image(image_bytes)
    if not pre.success or pre.image is None:
        return None
    ok, png = cv2.imencode(".png", pre.image)
    return base64.b64encode(png.tobytes()).decode("ascii") if ok else None


@app.get("/api/profile")
def read_profile():
    return {"success": True, "allergens": get_profile()}


@app.post("/api/profile")
async def create_allergen(request: Request):
    # Parsed by hand so every error uses our one error shape
    try:
        body = await request.json()
    except Exception:
        return error_response("INVALID_BODY", "Request body must be JSON.")

    if not isinstance(body, dict):
        return error_response("INVALID_BODY", "Request body must be a JSON object.")

    name = body.get("name")
    is_custom = body.get("is_custom", False)

    if not isinstance(name, str) or not clean_name(name):
        return error_response(
            "INVALID_NAME", "Enter a name between 1 and 50 characters."
        )
    if not isinstance(is_custom, bool):
        return error_response("INVALID_BODY", "is_custom must be true or false.")

    if not add_allergen(name, is_custom):
        return error_response(
            "DUPLICATE", f"'{clean_name(name)}' is already in your profile.", 409
        )

    return {"success": True, "allergens": get_profile()}


@app.delete("/api/profile/{name}")
def delete_allergen(name: str):
    if not remove_allergen(name):
        return error_response("NOT_FOUND", "That allergen isn't in your profile.", 404)

    return {"success": True, "allergens": get_profile()}


@app.delete("/api/profile")
def reset_profile():
    clear_profile()
    return {"success": True, "allergens": []}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health_check():
    return {
        "status": "online",
        "tesseract_version": str(pytesseract.get_tesseract_version()),
        "binary_path": tesseract_path,
    }


@app.post("/api/scan")
def scan(file: UploadFile | None = File(None)):
    if file is None:
        return error_response("NO_IMAGE", ERROR_MESSAGES["NO_IMAGE"])

    image_bytes = file.file.read()
    if not image_bytes:
        return error_response("EMPTY_FILE", "The uploaded file is empty.")

    preview = {"preprocessed_image": preprocessed_preview(image_bytes)}

    result = run_ocr(image_bytes)

    if not result.success:
        code = (result.reason or "UNKNOWN").split(":")[0]
        message = ERROR_MESSAGES.get(code, "Something went wrong reading that image.")
        return error_response(code, message, 422, extra=preview)

    parsed = parse_ocr_result(result)

    print("INGREDIENTS:", parsed.ingredients)
    print("DECLARED:", parsed.declared_terms)
    print("TRACE:", parsed.trace_terms)

    # An empty term list must never reach the classifier as "no allergens".
    if not parsed.ingredients:
        return error_response(
            REASON_NO_INGREDIENTS,
            ERROR_MESSAGES[REASON_NO_INGREDIENTS],
            422,
            extra=preview,
        )

    profile = [item["name"] for item in get_profile()]
    classification = classify(parsed, profile, result.low_conf_words)

    try:
        on_label = label_allergens(parsed)
    except Exception:
        on_label = None

    if classification.tier == ResultTier.ERROR:
        return error_response(
            classification.reason,
            ERROR_MESSAGES[classification.reason],
            422,
            extra=preview,
        )

    return {
        "success": True,
        "classification": classification.to_dict(),
        "label_allergens": on_label,
        "raw_text": result.raw_text,
        "preprocessed_image": preview["preprocessed_image"],
        "mean_confidence": result.mean_confidence,
        "has_low_conf": result.has_low_conf,
        "low_conf_words": result.low_conf_words,
        "ingredients": parsed.ingredients,
        "trace_terms": parsed.trace_terms,
        "declared_terms": parsed.declared_terms,
        "low_conf_ingredients": classification.low_conf_ingredients,
    }
