# debug_ocr.py
from ocr import run_ocr, INGREDIENTS_PATTERN

r = run_ocr(open("shayan_image.jpg", "rb").read())
print(r.success, r.reason, r.mean_confidence)
print(repr(r.raw_text))
print("header match:", INGREDIENTS_PATTERN.search(r.raw_text))
print("ingredients:", r.ingredients_text)
print("trace:", r.trace_statements)