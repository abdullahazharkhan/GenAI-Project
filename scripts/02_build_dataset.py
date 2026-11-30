"""Step 2: turn the raw corpora into instruction-tuning data. No GPU needed.

Writes to data/processed/:
  verses.jsonl      every verse with the full gold analysis of each word
  lexicon.json      sense inventory per lemma (literal meaning + alternates)
  train/dev/test.jsonl   chat-format examples, split by surah
  build_report.json      counts, skipped verses, the surah split

    python scripts/02_build_dataset.py
    python scripts/02_build_dataset.py --tokenizer Qwen/Qwen2.5-7B-Instruct   # also report token lengths
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss.arabic import strip_diacritics  # noqa: E402
from gloss.leipzig import stem_tag, word_gloss, word_pos, word_segmentation  # noqa: E402
from gloss.lexicon import Lexicon  # noqa: E402
from gloss.morphology import parse_morphology  # noqa: E402
from gloss.paths import (CHUNK_SIZE, CONTEXT_PAD, DEV, LEXICON, MORPH_FILE, PROCESSED,  # noqa: E402
                         TEST, TRAIN, VERSES, WBW_DIR)
from gloss.schema import FIELDS, build_messages, make_chunks  # noqa: E402
from gloss.utils import read_json, write_json, write_jsonl  # noqa: E402

# How the Arabic input is written. Training mixes all three so the model also
# works on unvocalised, ordinary-spelling text such as Hadith collections.
TRAIN_VARIANTS = [("uthmani", 0.4), ("imlaei", 0.3), ("bare", 0.3)]
TEST_VARIANTS = ["uthmani", "bare"]


def load_word_by_word():
    """{(sura, aya): [{"uthmani", "imlaei", "ctx"}]} from the quran.com chapter files."""
    verses = {}
    for path in sorted(WBW_DIR.glob("*.json")):
        for verse in read_json(path):
            sura, aya = (int(x) for x in verse["verse_key"].split(":"))
            verses[(sura, aya)] = [
                {"uthmani": w["text_uthmani"] or "", "imlaei": w.get("text_imlaei") or "",
                 "ctx": (w.get("translation") or "").strip()}
                for w in sorted(verse["words"], key=lambda w: w["position"])
                if w["char_type_name"] == "word"
            ]
    return verses


def align(morph, wbw):
    """Pair morphology words with word-by-word glosses. Verses whose word counts differ are skipped."""
    aligned, skipped = [], []
    for key in sorted(morph):
        if key not in wbw or len(wbw[key]) != len(morph[key]):
            skipped.append({"verse": f"{key[0]}:{key[1]}", "morphology_words": len(morph[key]),
                            "gloss_words": len(wbw.get(key, []))})
            continue
        aligned.append((key, list(zip(morph[key], wbw[key]))))
    return aligned, skipped


def build_verses(aligned):
    """Compute the gold analysis of every word and the lexicon behind `lit`."""
    lexicon = Lexicon.build(
        (m.primary.lemma, stem_tag(m.primary), m.primary.root, w["ctx"])
        for _, pairs in aligned for m, w in pairs
    )
    verses = []
    for (sura, aya), pairs in aligned:
        words = []
        for m, w in pairs:
            primary = m.primary
            words.append({
                "i": m.idx,
                "uthmani": w["uthmani"],
                "imlaei": w["imlaei"] or w["uthmani"],
                "seg": word_segmentation(m),
                "root": primary.root,
                "lemma": primary.lemma,
                "pos": word_pos(m),
                "gloss": word_gloss(m, lambda s: lexicon.lit(s.lemma, stem_tag(s))),
                "lit": lexicon.lit(primary.lemma, stem_tag(primary)),
                "ctx": w["ctx"],
            })
        verses.append({"sura": sura, "aya": aya, "words": words})
    return verses, lexicon


def split_surahs(verses, seed, test_fraction, dev_fraction):
    """Whole surahs go to one split, so no test verse has a neighbour in training."""
    sizes = {}
    for v in verses:
        sizes[v["sura"]] = sizes.get(v["sura"], 0) + len(v["words"])
    total = sum(sizes.values())
    surahs = sorted(sizes)
    random.Random(seed).shuffle(surahs)
    split, test_words, dev_words = {}, 0, 0
    for sura in surahs:
        if test_words < test_fraction * total:
            split[sura], test_words = "test", test_words + sizes[sura]
        elif dev_words < dev_fraction * total:
            split[sura], dev_words = "dev", dev_words + sizes[sura]
        else:
            split[sura] = "train"
    return split


def surface(word, variant):
    if variant == "uthmani":
        return word["uthmani"]
    if variant == "imlaei":
        return word["imlaei"]
    return strip_diacritics(word["imlaei"])


def make_examples(verse, variants, chunk_size, context_pad):
    examples = []
    words = verse["words"]
    for c, (start, end, ctx_start, ctx_end) in enumerate(make_chunks(len(words), chunk_size, context_pad)):
        gold = [dict({"i": k + 1}, **{f: w[f] for f in FIELDS}) for k, w in enumerate(words[start:end])]
        for variant in variants(verse, c):
            text = [surface(w, variant) for w in words]
            examples.append({
                "id": f"{verse['sura']}:{verse['aya']}:c{c}:{variant}",
                "sura": verse["sura"], "aya": verse["aya"],
                "start": start, "end": end, "variant": variant,
                "messages": build_messages(text[ctx_start:ctx_end], text[start:end], gold),
                "gold": gold,
            })
    return examples


def token_report(examples, tokenizer_name):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    from gloss.modeling import apply_chat_template
    lengths = sorted(
        len(apply_chat_template(tokenizer, e["messages"], tokenize=True, return_dict=False)) for e in examples
    )
    pick = lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))]
    return {"examples": len(lengths), "median": pick(0.5), "p95": pick(0.95),
            "p99": pick(0.99), "max": lengths[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--context-pad", type=int, default=CONTEXT_PAD)
    parser.add_argument("--test-fraction", type=float, default=0.08)
    parser.add_argument("--dev-fraction", type=float, default=0.04)
    parser.add_argument("--tokenizer", default=None, help="if given, report token lengths of training examples")
    args = parser.parse_args()

    morph = parse_morphology(MORPH_FILE)
    wbw = load_word_by_word()
    aligned, skipped = align(morph, wbw)
    print(f"verses in morphology: {len(morph)}, aligned: {len(aligned)}, skipped: {len(skipped)}")
    if len(skipped) > 0.05 * len(morph):
        print("WARNING: more than 5% of verses were skipped. Check that data/raw/wbw is complete.")

    verses, lexicon = build_verses(aligned)
    write_jsonl(VERSES, verses)
    lexicon.save(LEXICON)

    split = split_surahs(verses, args.seed, args.test_fraction, args.dev_fraction)
    rng = random.Random(args.seed)
    names, weights = zip(*TRAIN_VARIANTS)
    random_variant = lambda verse, chunk: [rng.choices(names, weights)[0]]
    fixed_variants = lambda verse, chunk: TEST_VARIANTS

    examples = {"train": [], "dev": [], "test": []}
    for verse in verses:
        part = split[verse["sura"]]
        chooser = fixed_variants if part == "test" else random_variant
        examples[part] += make_examples(verse, chooser, args.chunk_size, args.context_pad)
    rng.shuffle(examples["train"])
    for part, path in (("train", TRAIN), ("dev", DEV), ("test", TEST)):
        write_jsonl(path, examples[part])

    report = {
        "verses_aligned": len(verses),
        "words": sum(len(v["words"]) for v in verses),
        "lexicon_entries": len(lexicon.entries),
        "examples": {k: len(v) for k, v in examples.items()},
        "surahs": {part: sorted(s for s, p in split.items() if p == part) for part in ("train", "dev", "test")},
        "skipped_verses": skipped,
    }
    if args.tokenizer:
        report["train_token_lengths"] = token_report(examples["train"], args.tokenizer)
        print("token lengths:", report["train_token_lengths"])
    write_json(PROCESSED / "build_report.json", report)
    print({k: report[k] for k in ("verses_aligned", "words", "lexicon_entries", "examples")})
    print(f"test surahs: {report['surahs']['test']}")


if __name__ == "__main__":
    main()
