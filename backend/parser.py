import re
from dataclasses import dataclass, field
from typing import List


### CONSTANTS ###

MIN_TERM_LENGTH = 2

# Whole fragments that carry no allergen information.
FILLER_WORDS = {"and", "or", "of", "the", "with", "other", "following"}

# Separators between terms. "and/or" is listed before "/" so it matches first.
SPLIT_PATTERN = re.compile(
    r"\s*(?:,|;|:|\band/or\b|\band\b|\bor\b|/|&)\s*",
    re.IGNORECASE,
)

# Lead-in phrases at the start of a trace statement. Removed repeatedly so
# "may contain traces of nuts" loses both "may contain" and "traces of".
TRACE_LEAD_IN_PATTERN = re.compile(
    r"^\s*(?:"
    r"may\s+(?:also\s+)?contains?"
    r"|traces?\s+of"
    r"|(?:produced|made|manufactured)\s+in\s+a\s+(?:factory|facility)"
    r"\s+that\s+(?:also\s+)?(?:handles|processes|uses)"
    r"|(?:produced|made|manufactured)\s+on\s+(?:shared\s+)?equipment"
    r"(?:\s+that\s+(?:also\s+)?(?:handles|processes|uses))?"
    r"|the\s+following"
    r")\s*:?\s*",
    re.IGNORECASE,
)


### DATA CLASS ###

@dataclass
class ParsedLabel:
    ingredients: List[str] = field(default_factory=list)
    trace_terms: List[str] = field(default_factory=list)
    trace_text: str = ""


### NORMALISATION ###

def normalise_term(term: str) -> str:
    """
    Lower-cases a term, removes percentages and punctuation, and collapses
    whitespace. Returns "" if nothing meaningful is left.
    """

    term = term.lower()

    # Any percentage OCR left behind, e.g. "12.5%".
    term = re.sub(r"\d+(?:\.\d+)?\s*%", " ", term)

    # Keep letters (including accented), digits, spaces, hyphens, apostrophes.
    term = re.sub(r"[^\w\s'\-]|_", " ", term)

    term = re.sub(r"\s+", " ", term).strip(" -'")

    # Reject fragments with no letters at all (e.g. "12", "-", "0.5").
    if not re.search(r"[^\W\d_]", term):
        return ""

    if len(term) < MIN_TERM_LENGTH or term in FILLER_WORDS:
        return ""

    return term


def split_terms(text: str) -> List[str]:
    """Splits one fragment into separate normalised terms."""

    terms = []

    for part in SPLIT_PATTERN.split(text):
        cleaned = normalise_term(part)

        if cleaned:
            terms.append(cleaned)

    return terms


def remove_duplicates(terms: List[str]) -> List[str]:
    """Removes duplicates while preserving the original order."""

    return list(dict.fromkeys(terms))


### INGREDIENTS ###

def clean_ingredients(raw_ingredients: List[str]) -> List[str]:
    """Normalises and splits the ingredient strings from ocr.py."""

    terms = []

    for item in raw_ingredients:
        terms.extend(split_terms(item))

    return remove_duplicates(terms)


### TRACE STATEMENTS ###

def strip_trace_lead_in(statement: str) -> str:
    """Removes phrases such as 'may contain' and 'traces of'."""

    while True:
        stripped = TRACE_LEAD_IN_PATTERN.sub("", statement, count=1)

        if stripped == statement:
            return statement.strip()

        statement = stripped


def extract_trace_terms(trace_statements: List[str]) -> List[str]:
    """
    "May contain traces of nuts, sesame seeds and lupin."
    becomes ["nuts", "sesame seeds", "lupin"]
    """

    terms = []

    for statement in trace_statements:
        terms.extend(split_terms(strip_trace_lead_in(statement)))

    return remove_duplicates(terms)


### PUBLIC ENTRY POINT ###

def parse_ocr_result(ocr_result) -> ParsedLabel:
    """Takes an OCRScanResult from ocr.py and returns clean terms."""

    return ParsedLabel(
        ingredients=clean_ingredients(ocr_result.ingredients),
        trace_terms=extract_trace_terms(ocr_result.trace_statements),
        trace_text=" ".join(s.strip() for s in ocr_result.trace_statements),
    )


if __name__ == "__main__":

    from ocr import run_ocr
    from preprocessing import TEST_IMAGE

    try:
        with open(TEST_IMAGE, "rb") as f:
            ocr_result = run_ocr(f.read())

        print(f"OCR success: {ocr_result.success} ({ocr_result.reason})")
        print(f"Mean confidence: {ocr_result.mean_confidence:.1f}")

        parsed = parse_ocr_result(ocr_result)
        print(f"Ingredients: {parsed.ingredients}")
        print(f"Trace terms: {parsed.trace_terms}")

    except FileNotFoundError:
        print(f"Could not find {TEST_IMAGE}")