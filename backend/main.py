import shutil
from dataclasses import asdict
from pathlib import Path

import pytesseract
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from ocr import run_ocr

# Locate the Tesseract binary on PATH
tesseract_path = shutil.which("tesseract") or "/usr/bin/tesseract"
pytesseract.pytesseract.tesseract_cmd = tesseract_path

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI()

# What the user sees for each failure reason that run_ocr can return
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
}


def error_response(code: str, message: str, status: int = 400):
    """One error shape for everything: {"success": false, "error": {...}}"""
    return JSONResponse(
        status_code=status,
        content={"success": False, "error": {"code": code, "message": message}},
    )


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

    result = run_ocr(image_bytes)

    if not result.success:
        code = (result.reason or "UNKNOWN").split(":")[0]
        message = ERROR_MESSAGES.get(code, "Something went wrong reading that image.")
        return error_response(code, message, 422)

    return asdict(result)