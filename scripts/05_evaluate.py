"""Step 5: score the glossing model on the held-out surahs, plus baselines.

    python scripts/05_evaluate.py --name finetuned
    python scripts/05_evaluate.py --name zeroshot --adapter none
    python scripts/05_evaluate.py --name fewshot3 --adapter none --few-shot 3
    python scripts/05_evaluate.py --name finetuned --rescore     # recompute metrics, no GPU
    python scripts/05_evaluate.py --name fewshot3 --adapter none --few-shot 3 --resume  # continue a partial run

Writes outputs/eval/<name>/predictions.jsonl and metrics.json.

Metrics (all per word, reported for each input variant and overall):
  parsed            share of gold words for which the model produced a line
  seg, root, lemma, pos, gloss, lit, ctx     exact match of that field
  seg_bare, lemma_bare   exact match ignoring vocalisation
  gloss_morpheme    position-wise morpheme accuracy of the gloss line (GlossLM)
  gloss_stem        accuracy of the lexical part of the gloss only
  ctx_chrf          chrF between predicted and gold contextual glosses
"""
import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss.arabic import strip_diacritics  # noqa: E402
from gloss.paths import ADAPTER_DIR, DEFAULT_MODEL, OUTPUTS, TEST, TRAIN  # noqa: E402
from gloss.schema import FIELDS, SYSTEM_PROMPT, max_new_tokens_for, parse_output  # noqa: E402
from gloss.utils import read_jsonl, write_json, write_jsonl  # noqa: E402


def text(value):
    return "" if value is None else str(value).strip()


def lexical_parts(gloss):
    """The lowercase (lexical) heads of a gloss line: 'CONJ-book.M.NOM' -> ['book']."""
    heads = [m.split(".")[0] for m in gloss.split("-")]
    return [h for h in heads if h and h == h.lower()]


def score(examples, predictions):
    counts, totals = defaultdict(int), defaultdict(int)
    hypotheses, references = [], []
    for example, answer in zip(examples, predictions):
        predicted = {row["i"]: row for row in parse_output(answer)}
        for gold in example["gold"]:
            row = predicted.get(gold["i"])
            totals["words"] += 1
            counts["parsed"] += row is not None
            row = row or {}
            for field in FIELDS:
                p, g = text(row.get(field)), text(gold[field])
                if field in ("lit", "ctx"):
                    p, g = p.lower(), g.lower()
                counts[field] += p == g
            for field in ("seg", "lemma"):
                counts[field + "_bare"] += (
                    strip_diacritics(text(row.get(field))) == strip_diacritics(text(gold[field])))
            gold_morphemes = text(gold["gloss"]).split("-")
            pred_morphemes = text(row.get("gloss")).split("-")
            totals["morphemes"] += len(gold_morphemes)
            counts["gloss_morpheme"] += sum(
                k < len(pred_morphemes) and pred_morphemes[k] == m for k, m in enumerate(gold_morphemes))
            gold_stems = lexical_parts(text(gold["gloss"]))
            pred_stems = lexical_parts(text(row.get("gloss")))
            totals["stems"] += len(gold_stems)
            counts["gloss_stem"] += sum(k < len(pred_stems) and pred_stems[k] == s
                                        for k, s in enumerate(gold_stems))
            hypotheses.append(text(row.get("ctx")))
            references.append(text(gold["ctx"]))

    metrics = {"words": totals["words"]}
    for name, value in counts.items():
        denominator = {"gloss_morpheme": "morphemes", "gloss_stem": "stems"}.get(name, "words")
        metrics[name] = round(100 * value / max(1, totals[denominator]), 2)
    if hypotheses:
        from sacrebleu.metrics import CHRF
        metrics["ctx_chrf"] = round(CHRF().corpus_score(hypotheses, [references]).score, 2)
    return metrics


def score_by_variant(examples, predictions):
    result = {"all": score(examples, predictions)}
    for variant in sorted({e["variant"] for e in examples}):
        keep = [k for k, e in enumerate(examples) if e["variant"] == variant]
        result[variant] = score([examples[k] for k in keep], [predictions[k] for k in keep])
    return result


def few_shot_turns(k, seed):
    """k short training examples as (user, assistant) demonstration turns."""
    pool = [e for e in read_jsonl(TRAIN) if 4 <= len(e["gold"]) <= 7]
    chosen = random.Random(seed).sample(pool, k)
    return [(e["messages"][1]["content"], e["messages"][2]["content"]) for e in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="label for this run, used as the output folder")
    parser.add_argument("--data", default=str(TEST))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=str(ADAPTER_DIR), help="'none' evaluates the untuned base model")
    parser.add_argument("--few-shot", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="evaluate a random subset of N examples")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--rescore", action="store_true", help="reuse saved predictions")
    parser.add_argument("--resume", action="store_true", help="continue from predictions.partial.jsonl")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    out = OUTPUTS / "eval" / args.name
    predictions_path = out / "predictions.jsonl"
    partial_path = out / "predictions.partial.jsonl"

    if args.rescore:
        saved = read_jsonl(predictions_path)
        examples, predictions = saved, [row["prediction"] for row in saved]
    else:
        examples = read_jsonl(args.data)
        if args.limit and args.limit < len(examples):
            examples = random.Random(args.seed).sample(examples, args.limit)
        records = [{"id": e["id"], "variant": e["variant"], "gold": e["gold"], "prediction": None}
                   for e in examples]

        if args.resume and partial_path.exists():
            by_id = {row["id"]: row["prediction"] for row in read_jsonl(partial_path)}
            for record in records:
                if record["id"] in by_id:
                    record["prediction"] = by_id[record["id"]]
            print(f"resumed {sum(r['prediction'] is not None for r in records)}/{len(records)} predictions")
        else:
            write_jsonl(partial_path, [])

        pending = [i for i, record in enumerate(records) if record["prediction"] is None]
        shots = few_shot_turns(args.few_shot, args.seed) if args.few_shot else []
        conversations = []
        for i in pending:
            e = examples[i]
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for user, assistant in shots:
                messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
            messages.append(e["messages"][1])
            conversations.append(messages)

        def checkpoint(done_local, outputs_local):
            for local_index in done_local:
                records[pending[local_index]]["prediction"] = outputs_local[local_index]
            write_jsonl(partial_path, [r for r in records if r["prediction"] is not None])

        if conversations:
            from gloss.modeling import generate_chat, load_model
            adapter = None if args.adapter.lower() == "none" else args.adapter
            model, tokenizer = load_model(args.model, adapter, load_4bit=not args.no_4bit)
            generate_chat(model, tokenizer, conversations,
                          [max_new_tokens_for(len(examples[i]["gold"])) for i in pending],
                          batch_size=args.batch_size, on_batch=checkpoint)

        predictions = [r["prediction"] for r in records]
        write_jsonl(predictions_path, records)

    metrics = score_by_variant(examples, predictions)
    write_json(out / "metrics.json", {"name": args.name, "metrics": metrics})
    for variant, values in metrics.items():
        print(f"[{variant}] " + "  ".join(f"{k}={v}" for k, v in values.items()))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
