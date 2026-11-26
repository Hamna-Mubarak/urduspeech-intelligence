"""Emotion taxonomy for UrduSpeech.

The UrduSpeech corpus does NOT ship categorical emotion labels. Its
`model_paralinguistic.emotion` field is a free-text description written by
Gemini 2.5 Pro (e.g. "consoling and concerned, with an undercurrent of fear").
Across the 66,653 corpus paralinguistic rows there are ~26,400 distinct strings.

To obtain a supervised SER target we map each free-text description to one of
five coarse classes with a transparent keyword lexicon:

    neutral, happy, angry, sad, fear

Rules (deterministic, documented in the report):
  1. Lower-case the description.
  2. If it describes an emotional *shift* ("initially ...", "shifting to ...",
     "begins ...", "then ...") it is discarded: one clip-level label cannot
     represent it.
  3. Find every class whose lexicon stems occur at a word boundary.
  4. Keep the clip only if exactly ONE class matches. Zero matches (e.g.
     "inquisitive", "assertive", "contemplative" - speech acts / stances
     rather than basic emotions) and multi-class matches are discarded.

This yields weak labels derived from LLM annotations. They are noisy by
construction, which is itself one of the project's findings.

Pure standard library so it can be imported anywhere (download scripts,
app, notebook).
"""
from __future__ import annotations

import re

EMOTION_CLASSES = ["neutral", "happy", "angry", "sad", "fear"]

LEXICON: dict[str, list[str]] = {
    "angry": [
        "angry", "anger", "agitated", "annoyed", "irritated", "frustrat",
        "exasperat", "furious", "hostile", "confrontational", "aggressive",
        "indignant", "outraged", "enraged", "irate", "heated", "scolding",
        "combative", "rage", "resentful", "defiant",
    ],
    "happy": [
        "happy", "joy", "cheerful", "amused", "playful", "lighthearted",
        "light-hearted", "delighted", "excited", "jovial", "gleeful", "elated",
        "humorous", "laughing", "mirth", "upbeat", "jubilant", "celebratory",
    ],
    "sad": [
        "sad", "sorrow", "melanchol", "somber", "sombre", "grief", "griev",
        "mournful", "despair", "dejected", "gloomy", "heartbroken", "tearful",
        "lament", "wistful", "nostalgic", "regretful", "hopeless",
        "disappointed", "crying", "weeping", "anguish",
    ],
    "fear": [
        "fear", "afraid", "scared", "anxious", "anxiety", "nervous", "worried",
        "apprehensive", "panic", "terrified", "frightened", "alarmed",
        "uneasy", "tense",
    ],
    "neutral": [
        "neutral", "calm", "matter-of-fact", "informative", "composed",
        "declarative", "factual", "even-toned", "unemotional", "objective",
        "instructional", "descriptive", "explanatory", "detached",
    ],
}

_SHIFT = re.compile(
    r"\b(initially|shift|shifting|becom|turn(s|ing)? to|transition|then|"
    r"begins|starts|later|evolv|moving to|changes)\b"
)
_PATTERNS = {
    c: [re.compile(r"\b" + re.escape(w)) for w in ws] for c, ws in LEXICON.items()
}


def map_emotion(description: str | None) -> str | None:
    """Map a free-text emotion description to a coarse class or None."""
    if not description:
        return None
    text = description.strip().lower()
    if _SHIFT.search(text):
        return None
    hits = {c for c, pats in _PATTERNS.items() if any(p.search(text) for p in pats)}
    return hits.pop() if len(hits) == 1 else None


def map_emotion_verbose(description: str | None) -> str:
    """Like map_emotion but returns the reason for exclusion ('shift',
    'no_match', 'ambiguous', 'missing') - used for dataset statistics."""
    if not description:
        return "missing"
    text = description.strip().lower()
    if _SHIFT.search(text):
        return "excluded:shift"
    hits = {c for c, pats in _PATTERNS.items() if any(p.search(text) for p in pats)}
    if not hits:
        return "excluded:no_match"
    if len(hits) > 1:
        return "excluded:ambiguous"
    return hits.pop()


def map_gender(g: str | None) -> str | None:
    g = (g or "").strip().lower()
    return g if g in ("male", "female") else None
