"""Shared text preprocessing utilities used during both ML training and inference.

Design goals:
- Preserve negation words (e.g., "not", "never", "don't", "can't") because negation flips emotion.
- Normalize contractions, URLs, mentions, repeated punctuation, and elongated characters.
- Keep punctuation-free clean text for TF-IDF while offering lightweight raw cues
  (exclamation count, question marks, uppercase ratio) for context/requirement modules.
"""

import html
import re
from typing import Dict, Any

# Common English contractions expanded cleanly so negation & auxiliary cues remain explicit
CONTRACTIONS = {
    "ain't": "am not",
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he's": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it's": "it is",
    "let's": "let us",
    "mustn't": "must not",
    "shan't": "shall not",
    "she's": "she is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what's": "what is",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS.keys(), key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_USER_MENTION_RE = re.compile(r"@\w+")
_REDDIT_NAME_RE = re.compile(r"\[NAME\]", flags=re.IGNORECASE)
_RELIGION_RE = re.compile(r"\[RELIGION\]", flags=re.IGNORECASE)
_ELONGATED_RE = re.compile(r"(.)\1{2,}")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s']")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str, keep_apostrophe: bool = False) -> str:
    """Clean and normalize user or dataset text for NLP modeling."""
    if not isinstance(text, str):
        return ""
    s = html.unescape(text)
    s = _URL_RE.sub(" ", s)
    s = _USER_MENTION_RE.sub(" ", s)
    s = _REDDIT_NAME_RE.sub(" someone ", s)
    s = _RELIGION_RE.sub(" ", s)
    s = s.replace("’", "'").replace("`", "'").replace("“", '"').replace("”", '"')
    s = s.lower()
    s = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0).lower()], s)
    # Reduce "soooo" -> "soo" while preserving normal doubles like "good", "feel"
    s = _ELONGATED_RE.sub(r"\1\1", s)
    if keep_apostrophe:
        s = _NON_ALPHA_RE.sub(" ", s)
    else:
        s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def extract_surface_features(raw_text: str) -> Dict[str, Any]:
    """Extract lightweight linguistic surface cues from the original uncleaned text."""
    text = (raw_text or "").strip()
    words = text.split()
    alpha_chars = [c for c in text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    return {
        "char_length": len(text),
        "word_count": len(words),
        "sentence_count": max(1, len(re.findall(r"[.!?]+", text))),
        "question_marks": text.count("?"),
        "exclamation_marks": text.count("!"),
        "uppercase_ratio": round(len(upper_chars) / len(alpha_chars), 3) if alpha_chars else 0.0,
        "has_first_person": bool(re.search(r"\b(i|me|my|myself|mine)\b", text, flags=re.IGNORECASE)),
        "has_negation": bool(
            re.search(
                r"\b(not|never|no|none|nothing|nobody|neither|hardly|barely|without|cannot|can't|don't|won't|didn't|isn't|aren't)\b",
                text,
                flags=re.IGNORECASE,
            )
        ),
        "has_question_word": bool(
            re.search(r"\b(what|why|how|should|could|would|can|where|when|which)\b", text, flags=re.IGNORECASE)
        ),
    }


def is_meaningful_text(text: str) -> bool:
    """Return True if text contains enough alphabetic content to analyze meaningfully."""
    cleaned = clean_text(text)
    alpha_tokens = [tok for tok in cleaned.split() if any(ch.isalpha() for ch in tok)]
    return len(alpha_tokens) >= 1 and len(cleaned) >= 2
