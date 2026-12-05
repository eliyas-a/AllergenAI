import pytesseract
from preprocessing import preprocess_image

prep = preprocess_image(open("shayan_image.jpg", "rb").read())
for psm in (4, 6, 11, 12):
    text = pytesseract.image_to_string(prep.image, config=f"--oem 3 --psm {psm}")
    print(psm, "sesame" in text.lower(), "lupin" in text.lower(), len(text))