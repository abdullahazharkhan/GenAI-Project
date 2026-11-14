"""Step 7 (stage 2): audit how translations render contested words.

For every word in data/contested_terms.json and every translation (published
ones from tanzil.net plus the two LLM translations from step 6) the audit:

  1. asks the base model which English phrase renders the Arabic word and
     whether that rendering is literal, interpretive or omitted;
  2. matches the rendering against the hand-written readings of the term;
  3. measures how much bracketed text the translator inserted in the verse.

    python scripts/07_bias_audit.py
    python scripts/07_bias_audit.py --no-llm    # keyword matching on the whole verse only, no GPU

Writes outputs/audit/details.jsonl and outputs/audit/report.md.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss.arabic import match_key  # noqa: E402
from gloss.lexicon import Lexicon  # noqa: E402
from gloss.paths import CONTESTED_TERMS, DEFAULT_MODEL, LEXICON, OUTPUTS, TRANS_DIR, VERSES  # noqa: E402
from gloss.utils import load_verses, read_json, read_jsonl, write_jsonl  # noqa: E402

JUDGE_SYSTEM = "You are a careful analyst of Quran translations. Answer with a single JSON object and nothing else."
_BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def load_translations(llm_path):
    """{translator name: {(sura, aya): text}}"""
    translators = {}
    for path in sorted(TRANS_DIR.glob("*.txt")):
        verses = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("|", 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                verses[(int(parts[0]), int(parts[1]))] = parts[2].strip()
        translators[path.stem] = verses
    if llm_path.exists():
        rows = read_jsonl(llm_path)
        translators["llm_direct"] = {(r["sura"], r["aya"]): r["direct"] for r in rows}
        translators["llm_constrained"] = {(r["sura"], r["aya"]): r["constrained"] for r in rows}
    return translators


def insertion_ratio(text):
    """Share of the translation's characters that sit inside () or []."""
    inserted = sum(len(m.group(0)) for m in _BRACKETED.finditer(text))
    return inserted / max(1, len(text))


def match_readings(text, term):
    """Labels of every hand-written reading whose keyword occurs in the text."""
    text = text.lower()
    return [r["label"] for r in term["readings"] if any(k in text for k in r["keywords"])]


def judge_messages(term, word, arabic, senses, translation):
    core = [r["label"] for r in term["readings"] if r["core"]]
    user = f"""Arabic verse ({term['sura']}:{term['aya']}): {arabic}
Target Arabic word (word number {term['word']}): {word['uthmani']}
Root: {word['root']}   Lemma: {word['lemma']}
Morphological gloss: {word['gloss']}
Core lexical meaning: {'; '.join(core) or word['lit']}
Meanings this lemma receives elsewhere in the corpus: {'; '.join(senses) or 'n/a'}

English translation: "{translation}"

1. "rendering": quote the exact English word or phrase in the translation that renders the target Arabic word. Use an empty string if it is not rendered.
2. "label": "literal" if the rendering stays within the core lexical meaning; "interpretive" if it picks a figurative, narrowed or doctrinally specific sense, or explains instead of translating; "omitted" if the word is not rendered.
3. "added": any bracketed or explanatory words the translator attached to this word. Use an empty string if none.
4. "reason": at most 15 words.

Return: {{"rendering": "...", "label": "literal|interpretive|omitted", "added": "...", "reason": "..."}}"""
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_json_object(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        value = json.loads(text[start:end + 1])
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def percent(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def write_report(path, details, terms, translators, used_llm):
    by_translator = defaultdict(list)
    for d in details:
        by_translator[d["translator"]].append(d)

    lines = ["# Translation bias audit", "",
             f"Terms audited: {len(terms)}. Translations: {len(translators)}. "
             f"Rendering extraction: {'LLM judge' if used_llm else 'none (keywords matched on the whole verse)'}.", "",
             "## Per translation", "",
             "| Translation | Terms | Judged literal | Core reading (keywords) | Non-core reading (keywords) | Bracketed insertions |",
             "|---|---|---|---|---|---|"]
    for name in translators:
        rows = by_translator.get(name, [])
        if not rows:
            continue
        n = len(rows)
        literal = sum(r.get("label") == "literal" for r in rows)
        core = sum(bool(r["core_match"]) for r in rows)
        non_core = sum(bool(r["non_core_match"]) for r in rows)
        ratio = sum(r["insertion_ratio"] for r in rows) / n
        lines.append(f"| {name} | {n} | {percent(literal, n) if used_llm else 'n/a'} | "
                     f"{percent(core, n)} | {percent(non_core, n)} | {100 * ratio:.1f}% |")

    lines += ["", "## Per term", ""]
    for term in terms:
        rows = [d for d in details if d["term"] == term["id"]]
        if not rows:
            continue
        distinct = len({tuple(r["readings"]) for r in rows})
        lines += [f"### {term['id']} ({term['sura']}:{term['aya']}, {term['arabic']}, root {term['root']})", "",
                  term["issue"], "",
                  f"Gloss: `{rows[0]['gloss']}`. Corpus literal meaning: {rows[0]['lit']}. "
                  f"Distinct reading patterns across translations: {distinct}.", "",
                  "| Translation | Rendering | Judge | Readings matched |", "|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['translator']} | {r.get('rendering') or ''} | {r.get('label') or ''} | "
                         f"{', '.join(r['readings'])} |")
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--llm-translations", default=str(OUTPUTS / "translations.jsonl"))
    parser.add_argument("--output", default=str(OUTPUTS / "audit"))
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    verses = load_verses(VERSES)
    lexicon = Lexicon.load(LEXICON)
    terms = read_json(CONTESTED_TERMS)["terms"]
    translators = load_translations(Path(args.llm_translations))
    if not translators:
        sys.exit("No translations found. Run scripts/01_download_data.py and scripts/06_translate.py first.")

    details, conversations = [], []
    for term in terms:
        key = (term["sura"], term["aya"])
        verse = verses.get(key)
        if not verse or term["word"] > len(verse["words"]):
            print(f"skip {term['id']}: verse or word not in verses.jsonl")
            continue
        word = verse["words"][term["word"] - 1]
        if match_key(word["root"]) != match_key(term["root"]):
            print(f"WARNING {term['id']}: root in corpus is '{word['root']}', expected '{term['root']}'")
        arabic = " ".join(w["uthmani"] for w in verse["words"])
        senses = lexicon.lookup(word["lemma"], word["root"])["senses"]
        for name, text_by_verse in translators.items():
            translation = text_by_verse.get(key)
            if not translation:
                continue
            details.append({"term": term["id"], "translator": name, "translation": translation,
                            "gloss": word["gloss"], "lit": word["lit"],
                            "insertion_ratio": insertion_ratio(translation)})
            conversations.append(judge_messages(term, word, arabic, senses, translation))

    if not args.no_llm:
        from gloss.modeling import generate_chat, load_model
        model, tokenizer = load_model(args.model, None, load_4bit=not args.no_4bit)
        answers = generate_chat(model, tokenizer, conversations, 160, batch_size=args.batch_size)
        for detail, answer in zip(details, answers):
            verdict = parse_json_object(answer)
            detail.update({k: str(verdict.get(k, "")) for k in ("rendering", "label", "added", "reason")})

    terms_by_id = {t["id"]: t for t in terms}
    for detail in details:
        term = terms_by_id[detail["term"]]
        # With a judge we match only the extracted phrase; without one, the whole verse.
        scope = detail.get("rendering") or detail["translation"]
        if detail.get("added"):
            scope += " " + detail["added"]
        detail["readings"] = match_readings(scope, term)
        core_labels = {r["label"] for r in term["readings"] if r["core"]}
        detail["core_match"] = [r for r in detail["readings"] if r in core_labels]
        detail["non_core_match"] = [r for r in detail["readings"] if r not in core_labels]

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "details.jsonl", details)
    write_report(out / "report.md", details, terms, translators, used_llm=not args.no_llm)
    print(f"audited {len(details)} (term, translation) pairs; report at {out / 'report.md'}")


if __name__ == "__main__":
    main()
