"""Parser for the Quranic Arabic Corpus morphology file (mustafa0x Arabic-script fork).

Line format (tab separated), one morphological segment per line:

    1:1:1:2 <TAB> سْمِ <TAB> N <TAB> ROOT:سمو|LEM:اسْم|M|GEN

Column 1 is sura:aya:word:segment. Column 3 is the coarse part of speech
(N, V or P). Column 4 is a '|' separated feature list. A segment is a prefix
if it carries PREF, a suffix if it carries SUFF, otherwise a stem.
"""
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Segment:
    form: str
    pos: str                 # N, V or P
    tags: list               # feature tokens without PREF/SUFF and without key:value pairs
    kv: dict                 # ROOT, LEM, VF, MOOD, FAM
    kind: str                # "prefix", "stem" or "suffix"

    @property
    def root(self):
        return self.kv.get("ROOT", "")

    @property
    def lemma(self):
        return self.kv.get("LEM", "")


@dataclass
class MorphWord:
    sura: int
    aya: int
    idx: int                 # 1-based word position inside the verse
    segments: list = field(default_factory=list)

    @property
    def stems(self):
        return [s for s in self.segments if s.kind == "stem"]

    @property
    def primary(self):
        """The segment that carries the word's lexical meaning.

        563 words have two stems (for example مِمَّا = مِن + ما). Prefer the
        first stem that has a root, then the first stem.
        """
        stems = self.stems
        for s in stems:
            if s.root:
                return s
        return stems[0] if stems else self.segments[0]


def _parse_segment(form, pos, feature_string):
    tags, kv, kind = [], {}, "stem"
    for token in feature_string.split("|"):
        token = token.strip()
        if not token:
            continue
        if token == "PREF":
            kind = "prefix"
        elif token == "SUFF":
            kind = "suffix"
        elif ":" in token:
            key, value = token.split(":", 1)
            kv[key] = value
        else:
            tags.append(token)
    return Segment(form=form, pos=pos, tags=tags, kv=kv, kind=kind)


def parse_morphology(path):
    """Return {(sura, aya): [MorphWord, ...]} with words in verse order."""
    words = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 4:
                continue
            location, form, pos, features = parts
            try:
                sura, aya, idx, _ = (int(x) for x in location.split(":"))
            except ValueError:
                continue  # header or malformed line
            key = (sura, aya, idx)
            if key not in words:
                words[key] = MorphWord(sura=sura, aya=aya, idx=idx)
            words[key].segments.append(_parse_segment(form, pos, features))

    verses = defaultdict(list)
    for (sura, aya, _), word in sorted(words.items()):
        verses[(sura, aya)].append(word)
    return dict(verses)
