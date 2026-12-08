from dataclasses import dataclass, field
from typing import List, Optional
import re

import numpy as np
import pytesseract

from preprocessing import preprocess_image, TEST_IMAGE


### CONSTANTS ###

MEAN_CONF_THRESHOLD = 20.0
WORD_CONF_THRESHOLD = 20.0
TESSERACT_CONFIG = "--oem 3 --psm 4"

# Failure reason codes
REASON_TESSERACT_MISSING = "TESSERACT_NOT_FOUND"
REASON_ENGINE_ERROR = "OCR_ENGINE_ERROR"
REASON_BAD_OUTPUT = "OCR_OUTPUT_INVALID"
REASON_UNEXPECTED = "OCR_UNEXPECTED_ERROR"
REASON_NO_TEXT = "NO_TEXT_DETECTED"
REASON_LOW_CONFIDENCE = "LOW_CONFIDENCE"
REASON_NO_INGREDIENTS = "NO_INGREDIENTS_FOUND"

# Matches an ingredients heading at the beginning of a line.
_HEADER = r"[il1|]ngr.dients?(?:\s*/\s*[il1|]ngr.dients?)?"

INGREDIENTS_PATTERN = re.compile(
    rf"(?:^[ \t]*[^\w\s]{{0,3}}[ \t]*{_HEADER}\b\s*:?" 
    rf"|(?<![a-z]){_HEADER}\s*:)"
    r"\s*",
    re.IGNORECASE | re.MULTILINE,
)

LOOSE_HEADER = re.compile(
    r"(?:^[ \t]*[^\w\s]{0,3}[ \t]*[il1|]ngr\w{0,8}\b" 
    r"|(?<![a-z])[il1|]ngr\w{0,8}\s*[:;])"
    r"(?:\s*/\s*[il1|]ngr\w{0,8})?\s*[:;.]?\s*",
    re.IGNORECASE | re.MULTILINE,
)

# Matches common trace/allergen advisory formulations.
TRACE_PATTERN = re.compile(
    r"\b("
    r"may[\s,]+(?:also\s+)?con\w*"
    r"|traces?\s+of"
    r"|produced\s+in\s+a\s+(?:factory|facility)\s+"
    r"that\s+(?:also\s+)?handles"
    r"|made\s+in\s+a\s+(?:factory|facility)\s+"
    r"that\s+(?:also\s+)?handles"
    r"|manufactured\s+in\s+a\s+(?:factory|facility)\s+"
    r"that\s+(?:also\s+)?handles"
    r"|made\s+on\s+(?:shared\s+)?equipment\s+"
    r"that\s+(?:also\s+)?processes"
    r"|manufactured\s+on\s+(?:shared\s+)?equipment"
    r"|produced\s+on\s+(?:shared\s+)?equipment"
    r")\b[^.]{0,200}\.?",                  # capped, so it can't swallow the whole label
    re.IGNORECASE,
)


# Section headings that indicate ingredients list has finished
END_PATTERN = re.compile(
    r"^[ \t]*("
    r"nutrition\w*"
    r"|typical\s+values"
    r"|storage"
    r"|store\s+in"
    r"|best\s+before"
    r"|use\s+by"
    r"|directions"
    r"|manufactured\s+by"
    r"|ingr\w*\s*:"
    r"|contains\s*:"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

# "Contains:" allergen declaration anywhere in the text
CONTAINS_PATTERN = re.compile(r"\bcontains\s*:\s*([^.\n]*)", re.IGNORECASE)

# Non-ingredient phrases that OCR may leave on the same line as the list.
INLINE_END_PATTERN = re.compile(
    r"\b(?:store\s+in|best\s+before|use\s+by|manufactured\s+by"
    r"|keep\s+(?:in|refrigerated|cool|dry)"
    r"|nutri\w*|valeurs|energy|[ée]nergie"
    r"|suresnes|cedex)\b",
    re.IGNORECASE,
)

# Anything matching one of these ends the ingredients section.
SECTION_END_PATTERNS = (END_PATTERN, INLINE_END_PATTERN, CONTAINS_PATTERN, TRACE_PATTERN)

### DATA CLASSES ###

@dataclass
class Token:
    word: str
    confidence: float
    is_low_conf: bool
    line_id: tuple
    top: int = 0
    left: int = 0
    height: int = 0


@dataclass
class OCRScanResult:
    success: bool
    reason: Optional[str] = None
    raw_text: str = ""
    ingredients_text: str = ""
    trace_statements: List[str] = field(default_factory=list)
    contains_statements: List[str] = field(default_factory=list)
    tokens: List[Token] = field(default_factory=list)

    # confidence
    mean_confidence: float = 0.0
    has_low_conf: bool = False
    low_conf_words: List[str] = field(default_factory=list)


### TOKEN EXTRACTION ###

def extract_tokens(image: np.ndarray) -> List[Token]:
    """Runs Tesseract and returns recognised words with confidence scores."""

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )

    required = ("text", "conf", "block_num", "par_num", "line_num")

    if any(key not in data for key in required):
        raise ValueError("Tesseract output is missing expected fields")

    if len({len(data[key]) for key in required}) != 1:
        raise ValueError("Tesseract output columns have mismatched lengths")

    tokens = []

    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        confidence = float(data["conf"][i])

        # Ignore empty entries and layout boxes without recognised words.
        if word and confidence >= 0:
            line_id = (
                data["block_num"][i],
                data["par_num"][i],
                data["line_num"][i],
            )

            tokens.append(
                Token(
                    word=word,
                    confidence=confidence,
                    is_low_conf=confidence < WORD_CONF_THRESHOLD,
                    line_id=line_id,

                    top=data["top"][i],
                    left=data["left"][i],
                    height=data["height"][i],
                )
            )

    return tokens


### TEXT RECONSTRUCTION ###

def regroup_by_position(tokens: List[Token]) -> List[Token]:
    """Puts words into visual lines (top to bottom, left to right), ignoring Tesseract's block order."""
    if not tokens:
        return tokens

    heights = sorted(t.height for t in tokens)
    tolerance = max(heights[len(heights) // 2] * 0.6, 1)   # 0.6 x median word height

    lines = []   # each: [centre_y, [tokens]]
    for token in sorted(tokens, key=lambda t: t.top + t.height / 2):
        centre = token.top + token.height / 2
        if lines and abs(centre - lines[-1][0]) <= tolerance:
            lines[-1][1].append(token)
        else:
            lines.append([centre, [token]])

    ordered = []
    for index, (_, line_tokens) in enumerate(lines):
        for token in sorted(line_tokens, key=lambda t: t.left):
            token.line_id = (0, 0, index)
            ordered.append(token)
    return ordered

def build_text_with_spans(tokens: List[Token]):
    """
    Reconstructs OCR text and records the character positions occupied by each token.

    Allows confidence scores to be associated with ingredients and trace sections rather than unrelated text
    """

    parts = []
    token_spans = []
    position = 0

    for i, token in enumerate(tokens):

        if i > 0:
            same_line = token.line_id == tokens[i - 1].line_id
            separator = " " if same_line else "\n"

            parts.append(separator)
            position += len(separator)

        start = position

        parts.append(token.word)
        position += len(token.word)

        token_spans.append((start, position, token))

    return "".join(parts), token_spans


### SECTION PARSING ###

def parse_text_with_ranges(text: str):
    """
    Finds the ingredients section, trace statements and "Contains:" lines.

    Returns raw strings only; splitting them into terms is parser.py's job.
    Also returns character ranges so confidence only covers relevant text.
    """

    ingredients_text = ""
    trace_statements = []
    contains_statements = []
    relevant_ranges = []

    header = INGREDIENTS_PATTERN.search(text) or LOOSE_HEADER.search(text)
    
    if header:
        start = header.end()
        end = len(text)

        # The section ends at whichever end marker comes first.
        for pattern in SECTION_END_PATTERNS:
            match = pattern.search(text, start)
            if match:
                end = min(end, match.start())

        section = text[start:end]
        ingredients_text = section.strip()

        if ingredients_text:
            actual_start = start + len(section) - len(section.lstrip())
            relevant_ranges.append(
                (actual_start, actual_start + len(ingredients_text))
            )

    if not ingredients_text:
        ingredients_text = text.strip()
        relevant_ranges.append((0, len(text)))

    for match in TRACE_PATTERN.finditer(text):
        statement = cut_at_section_end(match.group(0))

        if statement:
            trace_statements.append(statement)
            relevant_ranges.append(
                (match.start(), match.start() + len(statement))
            )

    for match in CONTAINS_PATTERN.finditer(text):
        body = cut_at_section_end(match.group(1))

        if body:
            contains_statements.append(body)
            relevant_ranges.append(
                (match.start(1), match.start(1) + len(body))
            )

    return ingredients_text, trace_statements, contains_statements, relevant_ranges


def cut_at_section_end(statement: str) -> str:
    """Cuts a statement at the first section heading or storage phrase."""

    cut = len(statement)

    for pattern in (END_PATTERN, INLINE_END_PATTERN, CONTAINS_PATTERN):
        match = pattern.search(statement)
        if match:
            cut = min(cut, match.start())

    return statement[:cut].strip()


### CONFIDENCE CALCULATION ###

def calculate_relevant_confidence(token_spans, relevant_ranges):
    """
    Identifies tokens within the ingredients and trace sections.
    These tokens are used for the confidence calculation.
    """

    relevant_tokens = []

    for token_start, token_end, token in token_spans:

        # Ignore punctuation-only tokens.
        if not any(char.isalnum() for char in token.word):
            continue

        # Check whether the token overlaps a relevant text section.
        for range_start, range_end in relevant_ranges:

            if token_start < range_end and token_end > range_start:
                relevant_tokens.append(token)
                break

    return relevant_tokens

### LOW-CONFIDENCE MAPPING ###

def _word_set(text: str) -> set:
    """Lower-case alphabetic words, so matching is by whole word."""
    return set(re.findall(r"[a-z]+", text.lower()))


def find_low_conf_ingredients(
    ingredients: List[str],
    low_conf_words: List[str],
) -> List[str]:
    """
    Returns the ingredients containing at least one low-confidence word.

    Whole-word matching is used, not substrings, so 'oil' does not
    match 'boil'. Over-flagging is the safe direction here.
    """

    low_set = set()
    for word in low_conf_words:
        low_set |= _word_set(word)

    return [
        ingredient for ingredient in ingredients
        if _word_set(ingredient) & low_set
    ]

### MAIN OCR FUNCTION ###

def _run_ocr_pipeline(image_bytes: bytes) -> OCRScanResult:
    """Actual OCR pipeline. May raise - run_ocr handles that."""

    prep = preprocess_image(image_bytes)

    if not prep.success:
        return OCRScanResult(success=False, reason=prep.reason)

    tokens = extract_tokens(prep.image)

    tokens = regroup_by_position(tokens)

    if not tokens:
        return OCRScanResult(success=False, reason=REASON_NO_TEXT)

    raw_text, token_spans = build_text_with_spans(tokens)

    ingredients_text, trace_statements, contains_statements, relevant_ranges = (
        parse_text_with_ranges(raw_text)
    )

    relevant_tokens = calculate_relevant_confidence(token_spans, relevant_ranges)

    if not ingredients_text or not relevant_tokens:
        relevant_tokens = [
            token for token in tokens
            if any(char.isalnum() for char in token.word)
        ]

    scored = [token.confidence for token in relevant_tokens]
    mean_confidence = float(np.mean(scored)) if scored else 0.0

    low_conf_words = [t.word for t in relevant_tokens if t.is_low_conf]

    result = OCRScanResult(
        success=False,
        raw_text=raw_text,
        ingredients_text=ingredients_text,
        trace_statements=trace_statements,
        contains_statements=contains_statements,
        tokens=tokens,
        mean_confidence=mean_confidence,
        has_low_conf=bool(low_conf_words),
        low_conf_words=low_conf_words,
    )

    if mean_confidence < MEAN_CONF_THRESHOLD:
        result.reason = REASON_LOW_CONFIDENCE
    elif not ingredients_text:
        result.reason = REASON_NO_INGREDIENTS
    else:
        result.success = True

    return result

def run_ocr(image_bytes: bytes) -> OCRScanResult:
    """
    Preprocesses an image, performs OCR and extracts ingredients.

    Never raises. Every failure comes back as OCRScanResult(success=False)
    with a reason code, mirroring preprocess_image. In a safety-critical
    app a crash must not be able to turn into a false "Safe".
    """

    try:
        return _run_ocr_pipeline(image_bytes)

    # from specific to general.
    except pytesseract.TesseractNotFoundError:
        return OCRScanResult(success=False, reason=REASON_TESSERACT_MISSING)

    except RuntimeError:
        # Covers pytesseract.TesseractError - a RuntimeError subclass.
        return OCRScanResult(success=False, reason=REASON_ENGINE_ERROR)

    except (KeyError, ValueError, TypeError, IndexError):
        return OCRScanResult(success=False, reason=REASON_BAD_OUTPUT)

    except Exception:
        return OCRScanResult(success=False, reason=REASON_UNEXPECTED)


### TESTING ###

if __name__ == "__main__":

    try:
        with open(TEST_IMAGE, "rb") as f:
            result = run_ocr(f.read())

        print(f"Success: {result.success}")
        print(f"Reason: {result.reason}")
        print(f"Mean confidence: {result.mean_confidence:.1f}")
        print(f"Low confidence words: {result.has_low_conf}")
        print(f"Ingredients: {result.ingredients_text}")
        print(f"Trace statements: {result.trace_statements}")

    except FileNotFoundError:
        print(f"Could not find {TEST_IMAGE}")