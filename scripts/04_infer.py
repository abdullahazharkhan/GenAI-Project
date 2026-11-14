"""Step 4: gloss any Classical Arabic text with the fine-tuned model.

Input is either --text, or a file with one passage per line. A line may be
plain Arabic or tab separated "id<TAB>source<TAB>text" (the format of
data/ood/classical_samples.tsv, which is the default input).

    python scripts/04_infer.py --text "إنما الأعمال بالنيات"
    python scripts/04_infer.py --input data/ood/classical_samples.tsv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss.arabic import tokenize_words  # noqa: E402
from gloss.lexicon import Lexicon  # noqa: E402
from gloss.modeling import load_model  # noqa: E402
from gloss.paths import ADAPTER_DIR, DEFAULT_MODEL, LEXICON, OOD_SAMPLES, OUTPUTS  # noqa: E402
from gloss.pipeline import gloss_passages, render_markdown  # noqa: E402
from gloss.utils import write_jsonl  # noqa: E402


def read_passages(args):
    if args.text:
        return [{"id": "text", "source": "command line", "text": args.text}]
    passages = []
    for n, line in enumerate(Path(args.input).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            passages.append({"id": parts[0], "source": parts[1], "text": parts[2]})
        else:
            passages.append({"id": f"line{n}", "source": "", "text": line})
    return passages


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", default=None)
    parser.add_argument("--input", default=str(OOD_SAMPLES))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=str(ADAPTER_DIR), help="'none' runs the untuned base model")
    parser.add_argument("--output", default=str(OUTPUTS / "inference"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    passages = read_passages(args)
    adapter = None if args.adapter.lower() == "none" else args.adapter
    model, tokenizer = load_model(args.model, adapter, load_4bit=not args.no_4bit)
    lexicon = Lexicon.load(LEXICON) if LEXICON.exists() else None

    glossed = gloss_passages(model, tokenizer, [tokenize_words(p["text"]) for p in passages],
                             batch_size=args.batch_size, lexicon=lexicon)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "glosses.jsonl", [dict(p, words=w) for p, w in zip(passages, glossed)])
    sections = [f"### {p['id']} ({p['source']})\n\n{p['text']}\n\n{render_markdown(w)}"
                for p, w in zip(passages, glossed)]
    (out / "glosses.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("\n\n".join(sections))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
