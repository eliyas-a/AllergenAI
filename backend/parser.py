import re
import unicodedata
from dataclasses import dataclass, field
from typing import List


### CONSTANTS ###

MIN_TERM_LENGTH = 2

# Longest run of words tried as one phrase when matching,
# e.g. "cereals containing gluten" is 3 words.
MAX_PHRASE_WORDS = 4

# Whole fragments that carry no allergen information.
FILLER_WORDS = {"and", "or", "of", "the", "with", "other", "following"}

OPENING_BRACKETS = "([{"
CLOSING_BRACKETS = ")]}"

# Separators between terms. "and/or" is listed before "/" so it matches first.
# A full stop only counts as a separator when followed by space or the end.
SPLIT_PATTERN = re.compile(
    r"\s*(?:,|;|:|\band/or\b|\band\b|\bor\b|/|&|\.(?=\s|$))\s*",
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

# Percentages, including comma decimals ("12,5%") and a space before the sign.fspl
PERCENT_PATTERN = re.compile(r"\d+(?:[.,]\d+)?\s*%")

# Brackets left empty once a percentage is removed, e.g. "Sugar (12%)".
EMPTY_BRACKETS = re.compile(r"[(\[{]\s*[)\]}]")

# A word split across two lines with a hyphen: "Sun-\nflower".
HYPHEN_BREAK = re.compile(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)")

BULLET_PATTERN = re.compile("[\u2022\u00b7\u25cf\u25aa\u25e6*\u00a2\u00ab\u00bb\u00b0|]|(?<=\\s)e(?=\\s)")

# Curly quotes become straight ones, so "Cow’s" survives normalisation.
QUOTE_TABLE = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u02bc": "'",
    "\u201c": '"', "\u201d": '"',
})


### DATA CLASS ###

@dataclass
class ParsedLabel:
    ingredients: List[str] = field(default_factory=list)
    trace_terms: List[str] = field(default_factory=list)
    declared_terms: List[str] = field(default_factory=list)   # from "Contains:" lines
    trace_text: str = ""


### NORMALISATION ###

def fold_unicode(text: str) -> str:
    """NFKC fixes ligatures and odd spaces; the table fixes curly quotes."""
    return unicodedata.normalize("NFKC", text).translate(QUOTE_TABLE)


def normalise_term(term: str) -> str:
    """
    Lower-cases a term, removes percentages and punctuation, and collapses
    whitespace. Returns "" if nothing meaningful is left.
    """

    term = fold_unicode(term).lower()

    term = re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", term)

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

def prepare_text(text: str) -> str:
    """
    Text-level repairs, done before any splitting.
    Order matters: hyphen breaks need the newlines, so they go first.
    """

    text = fold_unicode(text)
    text = HYPHEN_BREAK.sub("", text)
    text = text.replace("\n", " ")
    text = BULLET_PATTERN.sub(",", text)
    text = PERCENT_PATTERN.sub(" ", text)
    text = EMPTY_BRACKETS.sub(" ", text)

    return text


def split_brackets(text: str) -> List[str]:
    """
    Returns the top-level comma-separated fragments, followed by the
    contents of every bracket group (recursively).

    "Oil (palm, sunflower)" gives ["Oil ", "palm", " sunflower"].
    Stray closing brackets are ignored and an unclosed group keeps its
    contents, so one misread bracket cannot hide an ingredient.
    """

    parts = []
    groups = []
    current = []
    group = []
    depth = 0

    for char in text:

        if char in OPENING_BRACKETS:
            if depth > 0:
                group.append(char)
            depth += 1

        elif char in CLOSING_BRACKETS:
            if depth == 0:
                continue

            depth -= 1

            if depth == 0:
                groups.append("".join(group))
                group = []
            else:
                group.append(char)

        elif depth > 0:
            group.append(char)

        elif char == ",":
            parts.append("".join(current))
            current = []

        else:
            current.append(char)

    parts.append("".join(current))

    # Preserve the contents of an unclosed group.
    if depth > 0 and group:
        groups.append("".join(group))

    fragments = list(parts)

    for inner in groups:
        fragments.extend(split_brackets(inner))

    return fragments


def clean_ingredients(ingredients_text: str) -> List[str]:
    """Raw ingredients section text in, clean list of terms out."""

    terms = []

    for fragment in split_brackets(prepare_text(ingredients_text)):
        terms.extend(split_terms(fragment))

    return remove_duplicates(terms)


### TRACE AND DECLARED STATEMENTS ###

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


def extract_declared_terms(contains_statements: List[str]) -> List[str]:
    """
    Terms from "Contains:" lines. ocr.py already removed the "Contains:"
    lead-in, so only splitting and normalising are needed.
    """

    terms = []

    for statement in contains_statements:
        terms.extend(split_terms(statement))

    return remove_duplicates(terms)


### MATCHING FORMS (plurals and compound terms) ###

def singular_forms(word: str) -> List[str]:
    """
    Possible singular forms of a word, original first.

    Candidates are only used for lookups, so a wrong one (e.g. "molasse")
    simply fails to match. A missed match is the dangerous outcome, so this
    errs on the side of generating too many.
    """

    forms = [word]

    if len(word) > 3:
        if word.endswith("ies"):
            forms.append(word[:-3] + "y")          # berries -> berry
        if word.endswith("es"):
            forms.append(word[:-2])                # potatoes -> potato
        if word.endswith("s") and not word.endswith("ss"):
            forms.append(word[:-1])                # nuts -> nut

    return remove_duplicates(forms)


def candidate_forms(term: str) -> List[str]:
    """
    Every form of a term worth looking up, most specific first.

    "sesame seeds" -> ["sesame seeds", "sesame seed", "sesame", "seeds", "seed"]

    Whole words only, never substrings, so "coconut" does not produce "nut".
    Only the last word of a phrase is made singular, as that is the noun.
    """

    words = [w for w in re.split(r"[\s\-]+", term.lower()) if w]
    candidates = [term]
    longest = min(len(words), MAX_PHRASE_WORDS)

    for size in range(longest, 0, -1):
        for start in range(len(words) - size + 1):
            window = words[start:start + size]

            for last in singular_forms(window[-1]):
                candidates.append(" ".join(window[:-1] + [last]))

    return remove_duplicates(candidates)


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

    return [i for i in ingredients if _word_set(i) & low_set]


### PUBLIC ENTRY POINT ###

def parse_ocr_result(ocr_result) -> ParsedLabel:
    """Takes an OCRScanResult from ocr.py and returns clean terms."""

    return ParsedLabel(
        ingredients=clean_ingredients(ocr_result.ingredients_text),
        trace_terms=extract_trace_terms(ocr_result.trace_statements),
        declared_terms=extract_declared_terms(ocr_result.contains_statements),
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
        print(f"Declared terms: {parsed.declared_terms}")

    except FileNotFoundError:
        print(f"Could not find {TEST_IMAGE}")