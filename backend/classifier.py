import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from typing import Callable, List, Optional

from parser import (
    ParsedLabel,
    candidate_forms,
    find_low_conf_ingredients,
    normalise_term,
    singular_forms,
)


### RESULT TIERS ###

class ResultTier(Enum):
    CONTAINS = "Contains"
    MAY_CONTAIN = "May Contain"
    SAFE = "Safe"
    UNCERTAIN = "Uncertain - retake photo"
    ERROR = "Unable to determine"


# Error reason codes (ERROR is never shown as Safe)
REASON_NO_PRODUCT = "PRODUCT_NOT_FOUND"        # e.g. unrecognised barcode
REASON_NO_INGREDIENTS = "NO_INGREDIENTS_FOUND"
REASON_EMPTY_PROFILE = "EMPTY_PROFILE"
REASON_ENGINE_ERROR = "CLASSIFIER_ERROR"
REASON_LOW_CONFIDENCE = "LOW_CONFIDENCE"       # used with UNCERTAIN

# How alike a low-confidence word and an allergen term must be (0-1) to
# count as a possible misread. 0.75 lets "sesme" match "sesame" (0.91)
# but not unrelated words like "milk" vs "chicken".
SIMILARITY_CUTOFF = 0.75

FUZZY_CUTOFF = 0.8
MIN_FUZZY_LENGTH = 5 

# Where a term came from on the label
SOURCE_INGREDIENTS = "ingredients"
SOURCE_DECLARED = "contains statement"
SOURCE_TRACE = "trace statement"


### DATA CLASSES ###

@dataclass
class Match:
    allergen: str   # the profile allergen that was hit, e.g. "peanuts"
    term: str       # the label term that caused it, e.g. "groundnut oil"
    source: str     # SOURCE_INGREDIENTS / SOURCE_DECLARED / SOURCE_TRACE
    method: str     # "profile" (direct match) or "synonym"


@dataclass
class ClassificationResult:
    tier: ResultTier
    reason: Optional[str] = None
    contains: List[str] = field(default_factory=list)
    may_contain: List[str] = field(default_factory=list)
    matches: List[Match] = field(default_factory=list)
    low_conf_ingredients: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tier": self.tier.name,
            "label": self.tier.value,
            "reason": self.reason,
            "contains": self.contains,
            "may_contain": self.may_contain,
            "matches": [vars(m) for m in self.matches],
            "low_conf_ingredients": self.low_conf_ingredients,
        }


### MATCHING ###

def default_lookup(term: str) -> List[str]:
    """Synonym lookup through the database (imported here so tests can avoid it)."""
    from db import lookup_synonym

    found = lookup_synonym(term)

    if not found:
        return []
    if isinstance(found, str):
        return [found]
    return list(found)


def default_terms_for(canonical: str) -> List[str]:
    """Every synonym term for one allergen, from the database."""
    from db import get_synonym_terms

    return get_synonym_terms(canonical)

def _looks_like(part: str, ref: str, cutoff: float = SIMILARITY_CUTOFF) -> bool:
    """True if a word resembles an allergen term, even when glued to another word."""
    if SequenceMatcher(None, part, ref).ratio() >= cutoff:
        return True
    n = len(ref)
    return any(
        SequenceMatcher(None, part[i:i + n], ref).ratio() >= cutoff
        for i in range(len(part) - n + 1)
    )


def fuzzy_match_term(term: str, profile_keys: dict) -> List[tuple]:
    """Possible allergen hits for a misread word in a trace or Contains statement."""
    folded = unicodedata.normalize("NFKD", term).encode("ascii", "ignore").decode()
    hits = []
    for part in re.findall(r"[a-z]{4,}", folded.lower()):
        for key, allergen in profile_keys.items():
            if len(key) >= MIN_FUZZY_LENGTH and _looks_like(part, key, FUZZY_CUTOFF):
                hits.append((allergen, "fuzzy"))
    return list(dict.fromkeys(hits))


def could_be_allergen(low_conf_words: List[str], profile: List[str],
                      terms_for: Callable) -> bool:
    """True if any low-confidence word looks like a profile allergen or synonym"""

    references = set()
    for allergen in profile:
        clean = normalise_term(allergen)
        if clean:
            references.add(clean)
            references.update(normalise_term(t) for t in terms_for(clean))

    for word in low_conf_words:
        for part in re.findall(r"[a-z]{3,}", word.lower()):
            for ref in references:
                if SequenceMatcher(None, part, ref).ratio() >= SIMILARITY_CUTOFF:
                    return True
    return False

def build_profile_keys(profile: List[str], lookup: Callable = default_lookup) -> dict:
    """
    Maps every form of each profile allergen back to it, including the
    standard names it is a synonym for. "soy" -> {"soy", "soya"} -> "soy"
    """

    keys = {}
    for allergen in profile:
        clean = normalise_term(allergen)
        if not clean:
            continue
        names = [clean] + [normalise_term(c) for c in lookup(clean)]
        for name in names:
            for form in singular_forms(name):
                keys[form] = clean
    return keys

def match_term(term: str, profile_keys: dict, lookup: Callable) -> List[tuple]:
    """
    Returns (allergen, method) pairs for one label term.

    Forms are tried most specific first. Once a phrase is recognised, the
    smaller words inside it are skipped, so "peanut butter" does not also
    flag "butter" (milk). Words outside it are still checked, so
    "milk chocolate peanut butter" still flags milk.
    """

    hits = []
    covered = set()   # words already inside a recognised phrase

    for form in candidate_forms(term):
        words = set(form.split())
        if words <= covered:
            continue

        known = False

        # 1. Normalised match against the profile itself
        if form in profile_keys:
            hits.append((profile_keys[form], "profile"))
            known = True

        # 2. Synonym lookup (canonical name must be in the profile)
        for canonical in lookup(form):
            known = True
            for c_form in singular_forms(normalise_term(canonical)):
                if c_form in profile_keys:
                    hits.append((profile_keys[c_form], "synonym"))
                    break

        if known:
            covered |= words

    return list(dict.fromkeys(hits))


### MAIN ENTRY POINT ###

def classify(
    parsed: Optional[ParsedLabel],
    profile: List[str],
    low_conf_words: List[str] = (),
    lookup: Callable = default_lookup,
    terms_for: Callable = default_terms_for,
) -> ClassificationResult:
    """
    Classifies a parsed label against the user's allergen profile.

    Error states are checked first, so missing data can never become Safe.
    """

    if parsed is None:
        return ClassificationResult(ResultTier.ERROR, REASON_NO_PRODUCT)

    if not any(normalise_term(a) for a in profile):
        return ClassificationResult(ResultTier.ERROR, REASON_EMPTY_PROFILE)

    if not parsed.ingredients:
        return ClassificationResult(ResultTier.ERROR, REASON_NO_INGREDIENTS)

    try:
        profile_keys = build_profile_keys(profile)
        matches = []

        sources = (
            (SOURCE_INGREDIENTS, parsed.ingredients),
            (SOURCE_DECLARED, parsed.declared_terms),
            (SOURCE_TRACE, parsed.trace_terms),
        )

        for source, terms in sources:
            for term in terms:
                found = match_term(term, profile_keys, lookup)
                if source != SOURCE_INGREDIENTS:
                    found = list(dict.fromkeys(found + fuzzy_match_term(term, profile_keys)))
                for allergen, method in found:
                    matches.append(Match(allergen, term, source, method))

        possible_misread = could_be_allergen(low_conf_words, profile, terms_for)

    except Exception:
        # A crash must never fall through to Safe
        return ClassificationResult(ResultTier.ERROR, REASON_ENGINE_ERROR)

    # Escalation rule: Contains beats May Contain for the same allergen
    contains = sorted({m.allergen for m in matches if m.source != SOURCE_TRACE})
    may_contain = sorted(
        {m.allergen for m in matches if m.source == SOURCE_TRACE} - set(contains)
    )

    if contains:
        tier = ResultTier.CONTAINS
    elif may_contain:
        tier = ResultTier.MAY_CONTAIN
    else:
        tier = ResultTier.SAFE

    # Low-confidence rule: never Safe if a misread word could be an allergen
    reason = None
    if tier == ResultTier.SAFE and possible_misread:
        tier = ResultTier.UNCERTAIN
        reason = REASON_LOW_CONFIDENCE

    return ClassificationResult(
        tier=tier,
        reason=reason,
        contains=contains,
        may_contain=may_contain,
        matches=matches,
        low_conf_ingredients=find_low_conf_ingredients(
            parsed.ingredients, list(low_conf_words)
        ),
    )

STANDARD_ALLERGENS = [
    "celery", "crustaceans", "eggs", "fish", "gluten", "lupin", "milk",
    "molluscs", "mustard", "peanuts", "sesame", "soya", "sulphites", "tree nuts",
]


def label_allergens(parsed, lookup: Callable = default_lookup) -> dict:
    """Every standard allergen found on the label, whether or not it is in the profile."""

    # no_synonyms: the 14 names only, so e.g. "legumes" is not treated as soya
    keys = build_profile_keys(STANDARD_ALLERGENS, lambda term: [])

    def found(terms):
        names = set()
        for term in terms:
            for allergen, _method in match_term(term, keys, lookup):
                names.add(allergen)
        return names

    contains = found(parsed.ingredients) | found(parsed.declared_terms)
    may_contain = found(parsed.trace_terms) - contains

    return {"contains": sorted(contains), "may_contain": sorted(may_contain)}
