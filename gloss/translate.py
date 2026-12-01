"""Prompts and helpers shared by the CLI translator and the web interface."""
DIRECT_SYSTEM = "You are a translator of Classical Arabic. Output only the English translation."
CONSTRAINED_SYSTEM = ("You are a translator of Classical Arabic who works strictly from an "
                      "interlinear gloss. Output only the English translation.")
CONSTRAINED_RULES = """Translate this Classical Arabic passage into English using the interlinear gloss below.
Rules:
1. Render each word with the core meaning given in the gloss. Do not replace it with a figurative, explanatory or doctrinal interpretation.
2. Where other attested senses are listed the word is ambiguous: keep the core meaning and do not settle the ambiguity by adding commentary.
3. Put every word you add for English grammar in [square brackets].
4. Follow the grammar shown in the gloss (person, number, tense, voice, case)."""


def gloss_table(words, lexicon):
    """One line per word. The contextual gloss (ctx) is deliberately left out:
    it already contains one tradition's choice of sense."""
    lines = []
    for w in words:
        lit = w.get("lit") or "?"
        others = []
        if lexicon is not None:
            others = [s for s in lexicon.lookup(w.get("lemma") or "", w.get("root") or "")["senses"]
                      if s.lower() != lit.lower()][:5]
        line = f"{w['i']}. {w['ar']} | {w.get('gloss') or '?'} | core: {lit}"
        if others:
            line += " | also attested: " + "; ".join(others)
        lines.append(line)
    return "\n".join(lines)


def direct_messages(arabic):
    return [{"role": "system", "content": DIRECT_SYSTEM},
            {"role": "user", "content": f"Translate this Classical Arabic passage into fluent English.\n\n{arabic}"}]


def constrained_messages(arabic, table):
    return [{"role": "system", "content": CONSTRAINED_SYSTEM},
            {"role": "user", "content": f"{CONSTRAINED_RULES}\n\nPassage: {arabic}\n\n"
                                        f"Gloss (word | morpheme gloss | core meaning | other senses):\n{table}"}]


def translation_budget(n_words):
    """Generous English output budget for a passage of n Arabic words."""
    return 80 + 14 * n_words
