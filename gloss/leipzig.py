"""Turn Quranic Arabic Corpus features into a Leipzig-style gloss line.

Conventions used (see PROGRESS.md for the reasoning):
  * morphemes are joined with '-', in the same order as the segmentation;
  * a stem is glossed as  lexical_meaning.CATEGORY.CATEGORY...;
  * prefixes, suffixes and pronouns get grammatical labels only;
  * a multi-word lexical meaning uses '_' (Leipzig rule 4A).
"""
import re

PREFIX_LABELS = {
    "CONJ": "CONJ", "DET": "DEF", "P": "PREP", "REM": "RESUM", "EMPH": "EMPH",
    "INTG": "Q", "VOC": "VOC", "RSLT": "RES", "ATT": "ATT", "PRP": "PURP",
    "CIRC": "CIRC", "SUP": "SUPP", "FUT": "FUT", "CAUS": "CAUS", "IMPV": "IMP",
    "EQ": "EQ", "COM": "COM",
}
SUFFIX_LABELS = {"ADDR": "ADDR", "DIST": "DIST", "EMPH": "EMPH", "ATT": "ATT",
                 "VOC": "VOC", "P": "PREP"}
# Used for particle stems only when the lexicon has no English meaning for them.
PARTICLE_LABELS = {
    "P": "PREP", "ACC": "ACC.PTCL", "SUB": "SUBR", "RES": "RESTR", "PRO": "PROH",
    "RET": "RETR", "EXP": "EXCP", "INTG": "Q", "EXL": "EXPL", "AMD": "AMEND",
    "INC": "INCEP", "INT": "INTERP", "SUR": "SURP", "AVR": "AVERS",
    "INL": "INITIALS", "SUP": "SUPP",
}
# Sub-categories of nominal stems, in the order used to pick the POS tag.
NOMINAL_SUBPOS = ["PN", "PRON", "REL", "DEM", "ADJ", "T", "LOC", "INTG", "COND", "NV"]

_ASPECT = {"PERF": "PFV", "IMPF": "IPFV", "IMPV": "IMP"}
_MOOD = {"IND": "IND", "SUBJ": "SBJV", "JUS": "JUSS"}
_DERIVATION = {"ACT_PCPL": "ACT.PTCP", "PASS_PCPL": "PASS.PTCP", "VN": "VN"}
_CASE = {"NOM": "NOM", "ACC": "ACC", "GEN": "GEN"}
_VERB_FORM = {"2": "II", "3": "III", "4": "IV", "5": "V", "6": "VI", "7": "VII",
              "8": "VIII", "9": "IX", "10": "X", "11": "XI", "12": "XII"}
_NUMBER = {"S": "SG", "D": "DU", "P": "PL"}
_PGN = re.compile(r"^([123])?([MF])?([SDP])?$")


def _pgn(tags):
    """Person/gender/number from tokens such as 3MS, MP, F, 1P -> '3SG.M', 'M.PL', 'F', '1PL'."""
    for token in tags:
        m = _PGN.match(token)
        if not m or not token:
            continue
        person, gender, number = m.groups()
        number = _NUMBER.get(number, "")
        if person:
            head = person + number
            return head + ("." + gender if gender else "")
        return ".".join(x for x in (gender, number) if x)
    return ""


def stem_tag(seg):
    """Fine-grained POS tag for one segment."""
    if seg.kind != "stem":
        if "PRON" in seg.tags:
            return "PRON"
        return seg.tags[0] if seg.tags else seg.pos
    if seg.pos == "V":
        return "V"
    if seg.pos == "P":
        return seg.tags[0] if seg.tags else "P"
    for tag in NOMINAL_SUBPOS:
        if tag in seg.tags:
            return tag
    return "N"


def format_lexical(meaning):
    """'Most Gracious' -> 'most_gracious' so it cannot be confused with gloss delimiters."""
    return re.sub(r"[^a-z0-9']+", "_", (meaning or "").lower()).strip("_")


def _stem_features(seg):
    """Grammatical category labels of a nominal or verbal stem, in a fixed order."""
    labels = []
    form = _VERB_FORM.get(seg.kv.get("VF", ""))
    if form:
        labels.append(form)
    labels += [_ASPECT[t] for t in seg.tags if t in _ASPECT]
    if "PASS" in seg.tags:
        labels.append("PASS")
    mood = _MOOD.get(seg.kv.get("MOOD", ""))
    if mood:
        labels.append(mood)
    labels += [_DERIVATION[t] for t in seg.tags if t in _DERIVATION]
    pgn = _pgn(seg.tags)
    if pgn:
        labels.append(pgn)
    if "INDEF" in seg.tags:
        labels.append("INDF")
    labels += [_CASE[t] for t in seg.tags if t in _CASE]
    return labels


def segment_gloss(seg, lexical=""):
    """Gloss for one segment. `lexical` is the English core meaning of a stem's lemma."""
    first = seg.tags[0] if seg.tags else seg.pos
    if seg.kind == "prefix":
        return PREFIX_LABELS.get(first, first)
    if seg.kind == "suffix":
        if "PRON" in seg.tags:
            return _pgn(seg.tags) or "PRON"
        label = SUFFIX_LABELS.get(first, first)
        pgn = _pgn(seg.tags[1:])
        return label + ("." + pgn if pgn else "")

    lexical = format_lexical(lexical)
    if seg.pos == "P":
        # In particle stems the first tag is the particle type, not a feature.
        base = lexical or PARTICLE_LABELS.get(first, first)
        pgn = _pgn(seg.tags[1:])
        return base + ("." + pgn if pgn else "")
    if "PRON" in seg.tags:
        return _pgn(seg.tags) or "PRON"
    return ".".join([lexical or stem_tag(seg)] + _stem_features(seg))


def word_segmentation(word):
    return "-".join(s.form for s in word.segments)


def word_pos(word):
    return "-".join(stem_tag(s) for s in word.segments)


def word_gloss(word, lexical_for):
    """`lexical_for(segment)` returns the English core meaning of a stem (or '')."""
    return "-".join(
        segment_gloss(s, lexical_for(s) if s.kind == "stem" else "")
        for s in word.segments
    )
