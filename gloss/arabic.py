"""Arabic text normalisation helpers."""
import re

# Short vowels, tanwin, shadda, sukun, dagger alif and the Quranic annotation
# marks (small high signs, end-of-ayah, sajdah, ...).
_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ࣓-ࣿ]")
_TATWEEL = "ـ"
_ALIF_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_PUNCT = re.compile(r"[،؛؟!.,:;«»\"'()\[\]{}…\-–—*۔]")


def strip_diacritics(text):
    """Remove vocalisation so the text looks like ordinary unvocalised Arabic."""
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    return text.replace("ٱ", "ا")


def match_key(text):
    """Loose key for comparing roots and lemmas across spelling conventions."""
    return strip_diacritics(text or "").translate(_ALIF_FORMS).replace("ى", "ي").strip()


def tokenize_words(text):
    """Split free Arabic text into whitespace words, dropping punctuation."""
    return [w for w in _PUNCT.sub(" ", text).split() if w]
