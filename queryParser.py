import re
from dataclasses import dataclass, field
from jsonHelper import load_json


PEOPLE = load_json("people")

OCCASION_SYNONYMS = load_json("occasion_synonyms")

# Age ranges in years: lower bound inclusive, upper bound exclusive.
AGE_STAGES = {
    "newborn": (0, 0.25), "baby": (0, 1), "infant": (0, 1),
    "toddler": (1, 3), "preschooler": (3, 5), "kindergartner": (5, 6),
}

# Words that carry no visual meaning once the filters are removed.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "with", "from",
    "during", "when", "was", "were", "is", "as", "his", "her", "their", "our",
    "my", "show", "me", "find", "videos", "video", "clips", "clip", "footage",
    "all", "any", "some", "age", "aged", "years", "year", "old", "s",
}


@dataclass
class ParsedQuery:
    filters: list = field(default_factory=list)   # list of Chroma conditions
    visual_text: str = ""                         # leftover words for CLIP
    notes: list = field(default_factory=list)     # human-readable interpretation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _phrase_pattern(phrases):
    """One regex matching any phrase as whole words, longest first."""
    ordered = sorted(phrases, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in ordered) + r")\b")


_ALIAS_TO_SLUG = {a: slug for slug, p in PEOPLE.items() for a in p["aliases"]}
# Optional possessive ('s or s') right after the name, captured so we know
# whether this person "owns" the birthday.
_PERSON_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in sorted(_ALIAS_TO_SLUG, key=len, reverse=True))
    + r")('s|s')?\b")
_OCCASION_LOOKUP = {s: cls for cls, syns in OCCASION_SYNONYMS.items() for s in syns}
_OCCASION_RE = _phrase_pattern(_OCCASION_LOOKUP)
_STAGE_RE = re.compile(r"\b(" + "|".join(AGE_STAGES) + r")s?\b")   # "toddler(s)"
_EXACT_AGE_RE = re.compile(
    r"\b(?:at age|aged|age|at|was)\s+(\d{1,2})\b|\b(\d{1,2})\s+years?\s+old\b")
_DECADE_RE = re.compile(r"\b(?:19)?([89]0)'?s\b|\b(2000|2010)s\b")
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")


def _remove(text, match):
    """Fill the location of match with empty quotes so later rules and the leftover text skip it."""
    match_length = match.end() - match.start()
    text = text[:match.start()] + " " * (match_length) + text[match.end():]
    return text


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def parse_query(query):
    result = ParsedQuery()

    text = query.lower()

    # Occasion
    occasion = None
    m = _OCCASION_RE.search(text)
    if m:
        occasion = _OCCASION_LOOKUP[m.group(1)]
        result.filters.append({"occasion_pred": occasion})
        result.notes.append(f"occasion = {occasion}")
        text = _remove(text, m)
        

    # People (every mention; several people means all must be present)
    people, possessive = [], []
    for m in list(_PERSON_RE.finditer(text)):
        slug = _ALIAS_TO_SLUG[m.group(1)]
        if slug not in people:
            people.append(slug)
            # If the query text includes a person with an apostrophe + s
            # Example: Adele's Recital
            if m.group(2):
                possessive.append(slug)

    for m in _PERSON_RE.finditer(text):
        text = _remove(text, m)

    # Filter on whose birthday it is, not just presence
    if occasion == "birthday" and len(possessive) == 1:
        owner = possessive[0]
        result.filters.append({"found_birthday": PEOPLE[owner]["name"]})
        result.notes.append(f"found birthday = {PEOPLE[owner]['name']}")
        people.remove(owner)
    for slug in people:
        result.filters.append({f"has_{slug}": 1.0})
        result.notes.append(f"{PEOPLE[slug]['name']} is present")

    # Age: a stage word ("toddler") or an exact age ("at 4", "4 years old")
    age_range = None
    m = _STAGE_RE.search(text)
    if m:
        age_range = AGE_STAGES[m.group(1)]
        text = _remove(text, m)
    else:
        m = _EXACT_AGE_RE.search(text)
        if m:
            age = int(m.group(1) or m.group(2))
            age_range = (age, age + 1)
            text = _remove(text, m)

    if age_range:
        targets = people or possessive
        if len(targets) == 1:
            slug = targets[0]
            lo, hi = age_range
            result.filters += [{f"age_{slug}": {"$gte": lo}}, {f"age_{slug}": {"$lt": hi}}]
            result.notes.append(f"{PEOPLE[slug]['name']} aged {lo}-{hi}")
        else:
            # Ignore instead of guess: an age only means something for one person
            result.notes.append("age ignored: name exactly one person to filter by age")

    # Date
    # Try decade first, so "90s" isn't left behind for the year rule
    m = _DECADE_RE.search(text)
    if m:
        start = 1900 + int(m.group(1)) if m.group(1) else int(m.group(2))
        result.filters += [{"year": {"$gte": start}}, {"year": {"$lte": start + 9}}]
        result.notes.append(f"years {start}-{start + 9}")
        text = _remove(text, m)
    years = [int(y) for y in _YEAR_RE.findall(text)]
    if len(years) == 1:
        result.filters.append({"year": years[0]})
        result.notes.append(f"year = {years[0]}")
    elif len(years) >= 2:               # "between 2001 and 2003"
        lo, hi = min(years), max(years)
        result.filters += [{"year": {"$gte": lo}}, {"year": {"$lte": hi}}]
        result.notes.append(f"years {lo}-{hi}")
    text = _YEAR_RE.sub(" ", text)

    # Use leftover text to describe the visual context
    words = re.findall(r"[a-z0-9]+", text)
    result.visual_text = " ".join(w for w in words if w not in STOPWORDS)
    if result.visual_text:
        result.notes.append(f'visual search = "{result.visual_text}"')
    return result


def create_where_arg(conditions):
    """Chroma needs a single condition on its own, or $and with 2+ conditions."""
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def get_text_for_clip(parsed):
    """Text to send to CLIP. When the query was all filters ("Andrew's birthday"),
    fall back to a generic description so there's still something to rank by."""
    if parsed.visual_text:
        return parsed.visual_text
    occasion = next((f["occasion_pred"] for f in parsed.filters if "occasion_pred" in f), None)
    return f"a home video of a {occasion.replace('_', ' ')}" if occasion else "a family home video"