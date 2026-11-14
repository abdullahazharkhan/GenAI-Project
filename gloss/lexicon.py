"""Corpus-derived sense inventory.

For every lemma we collect the contextual English glosses it receives across
the whole Quran. After stripping translator insertions and function words,
the most frequent one becomes the lemma's context-free "literal" meaning
(`lit`) and the others are its attested alternate senses.
"""
import re
from collections import Counter, defaultdict

from .arabic import match_key
from .utils import read_json, write_json

# Words that come from clitics, pronouns and English grammar rather than from
# the lemma itself. They are stripped from both ends of a gloss.
STOPWORDS = set("""
a an the and or but so then of to in on at by for from with into upon over as
is are was were be been am will would shall should may might can could do does did
has have had not no nor that this these those which who whom whose what
i me my we us our you your he him his she her it its they them their
indeed surely verily when if o
""".split())

_INSERTION = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def strip_insertions(gloss):
    """Remove words the translator marked as added, e.g. 'In (the) name' -> 'In name'."""
    return re.sub(r"\s+", " ", _INSERTION.sub(" ", gloss or "")).strip()


def _tokens(text):
    return re.sub(r"[^a-z' ]", " ", text.lower().replace("-", " ")).split()


def normalize_gloss(gloss):
    """Reduce a contextual gloss to its content words: 'And (the) hearts' -> 'hearts'."""
    toks = _tokens(strip_insertions(gloss))
    while toks and toks[0] in STOPWORDS:
        toks = toks[1:]
    while toks and toks[-1] in STOPWORDS:
        toks = toks[:-1]
    if not toks:
        toks = _tokens(strip_insertions(gloss)) or _tokens(gloss or "")
    return " ".join(toks)


def stem_en(word):
    """Very small English stemmer so 'believe', 'believed', 'believes' group together."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def sense_key(normalized):
    return " ".join(stem_en(t) for t in normalized.split())


class Lexicon:
    def __init__(self, entries):
        # entries: {"lemma|tag": {"lemma", "tag", "root", "lit", "senses": [[gloss, count], ...]}}
        self.entries = entries
        self._by_lemma = defaultdict(list)
        self._by_bare_lemma = defaultdict(list)
        self._by_root = defaultdict(list)
        for key, entry in entries.items():
            self._by_lemma[entry["lemma"]].append(key)
            self._by_bare_lemma[match_key(entry["lemma"])].append(key)
            if entry["root"]:
                self._by_root[match_key(entry["root"])].append(key)

    @staticmethod
    def key(lemma, tag):
        return f"{lemma}|{tag}"

    @classmethod
    def build(cls, observations):
        """observations: iterable of (lemma, tag, root, contextual_gloss)."""
        groups = defaultdict(lambda: defaultdict(Counter))  # key -> sense_key -> surface counts
        meta = {}
        for lemma, tag, root, gloss in observations:
            if not lemma:
                continue
            normalized = normalize_gloss(gloss)
            if not normalized:
                continue
            key = cls.key(lemma, tag)
            meta[key] = (lemma, tag, root)
            groups[key][sense_key(normalized)][normalized] += 1

        entries = {}
        for key, senses in groups.items():
            ranked = sorted(
                ((surfaces.most_common(1)[0][0], sum(surfaces.values())) for surfaces in senses.values()),
                key=lambda pair: (-pair[1], pair[0]),
            )
            lemma, tag, root = meta[key]
            entries[key] = {"lemma": lemma, "tag": tag, "root": root,
                            "lit": ranked[0][0], "senses": [list(p) for p in ranked]}
        return cls(entries)

    def save(self, path):
        write_json(path, {"entries": self.entries})

    @classmethod
    def load(cls, path):
        return cls(read_json(path)["entries"])

    def lit(self, lemma, tag):
        entry = self.entries.get(self.key(lemma, tag))
        return entry["lit"] if entry else ""

    def lookup(self, lemma, root="", limit=6, min_count=1):
        """Attested senses for a (possibly model-predicted) lemma.

        Tries the exact lemma, then the unvocalised lemma, then every lemma
        sharing the root. Returns {"level": ..., "senses": [gloss, ...]}.
        """
        for level, keys in (
            ("lemma", self._by_lemma.get(lemma or "", [])),
            ("lemma-unvocalised", self._by_bare_lemma.get(match_key(lemma), []) if lemma else []),
            ("root", self._by_root.get(match_key(root), []) if root else []),
        ):
            if not keys:
                continue
            counts = Counter()
            for key in keys:
                for gloss, count in self.entries[key]["senses"]:
                    counts[gloss] += count
            senses = [g for g, c in counts.most_common(limit) if c >= min_count]
            return {"level": level, "senses": senses}
        return {"level": None, "senses": []}
