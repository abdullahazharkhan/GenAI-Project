"""Step 6 (stage 2): translate verses two ways with the same base model.

  direct       Arabic -> English, the usual black-box way
  constrained  Arabic + interlinear gloss -> English, the model must stay inside the gloss

Both use the untuned base model, so any difference comes from the gloss layer
and not from a different translator. By default the verses are the ones in
data/contested_terms.json and the gloss is the gold one from the corpus.

    python scripts/06_translate.py
    python scripts/06_translate.py --gloss-source model        # use the fine-tuned glosser instead
    python scripts/06_translate.py --verses 4:34,20:5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss.lexicon import Lexicon  # noqa: E402
from gloss.modeling import generate_chat, load_model  # noqa: E402
from gloss.paths import ADAPTER_DIR, CONTESTED_TERMS, DEFAULT_MODEL, LEXICON, OUTPUTS, VERSES  # noqa: E402
from gloss.pipeline import gloss_passages  # noqa: E402
from gloss.utils import load_verses, read_json, write_jsonl  # noqa: E402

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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verses", default=None, help="comma separated sura:aya list; default: contested terms")
    parser.add_argument("--gloss-source", choices=["gold", "model"], default="gold")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=str(ADAPTER_DIR))
    parser.add_argument("--output", default=str(OUTPUTS / "translations.jsonl"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    verses = load_verses(VERSES)
    lexicon = Lexicon.load(LEXICON)
    if args.verses:
        keys = [tuple(int(x) for x in v.split(":")) for v in args.verses.split(",")]
    else:
        keys = sorted({(t["sura"], t["aya"]) for t in read_json(CONTESTED_TERMS)["terms"]})
    keys = [k for k in keys if k in verses]

    use_model_gloss = args.gloss_source == "model"
    model, tokenizer = load_model(args.model, args.adapter if use_model_gloss else None,
                                  load_4bit=not args.no_4bit)

    passages = [[w["uthmani"] for w in verses[k]["words"]] for k in keys]
    if use_model_gloss:
        glossed = gloss_passages(model, tokenizer, passages, batch_size=args.batch_size)
    else:
        glossed = [[dict(w, ar=w["uthmani"]) for w in verses[k]["words"]] for k in keys]

    arabic = [" ".join(p) for p in passages]
    conversations = [direct_messages(a) for a in arabic]
    conversations += [constrained_messages(a, gloss_table(g, lexicon)) for a, g in zip(arabic, glossed)]
    budgets = [80 + 14 * len(p) for p in passages] * 2

    def translate():
        return generate_chat(model, tokenizer, conversations, budgets, batch_size=args.batch_size)

    if use_model_gloss:
        with model.disable_adapter():   # translation always uses the untuned base model
            answers = translate()
    else:
        answers = translate()

    n = len(keys)
    write_jsonl(args.output, [
        {"sura": k[0], "aya": k[1], "arabic": arabic[i], "gloss_source": args.gloss_source,
         "direct": answers[i], "constrained": answers[n + i]}
        for i, k in enumerate(keys)
    ])
    for i, k in enumerate(keys):
        print(f"\n{k[0]}:{k[1]}\n  direct:      {answers[i]}\n  constrained: {answers[n + i]}")
    print(f"\nsaved to {args.output}")


if __name__ == "__main__":
    main()
