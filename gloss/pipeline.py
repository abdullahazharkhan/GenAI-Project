"""Gloss an arbitrary Arabic passage with the fine-tuned model."""
from .modeling import generate_chat
from .paths import CHUNK_SIZE, CONTEXT_PAD
from .schema import FIELDS, build_messages, make_chunks, max_new_tokens_for, parse_output


def gloss_passages(model, tokenizer, passages, chunk_size=CHUNK_SIZE, context_pad=CONTEXT_PAD,
                   batch_size=4, lexicon=None):
    """passages: list of word lists. Returns one list of word dicts per passage.

    Each word dict has "i" (1-based position in the passage), "ar" and the
    schema fields. A field is None when the model failed to produce that word.
    With a lexicon, each word also gets "alts" (other attested senses) and
    "alts_level" (how the lemma was matched).
    """
    conversations, budgets, index = [], [], []
    for p, words in enumerate(passages):
        for start, end, ctx_start, ctx_end in make_chunks(len(words), chunk_size, context_pad):
            conversations.append(build_messages(words[ctx_start:ctx_end], words[start:end]))
            budgets.append(max_new_tokens_for(end - start))
            index.append((p, start, end))

    answers = generate_chat(model, tokenizer, conversations, budgets, batch_size=batch_size)

    results = [
        [dict({"i": i + 1, "ar": w}, **{f: None for f in FIELDS}) for i, w in enumerate(words)]
        for words in passages
    ]
    for (p, start, end), answer in zip(index, answers):
        for row in parse_output(answer):
            position = start + row["i"] - 1
            if start <= position < end:
                for f in FIELDS:
                    if f in row:
                        results[p][position][f] = row[f]

    if lexicon is not None:
        for words in results:
            for w in words:
                add_alternates(w, lexicon)
    return results


def add_alternates(word, lexicon):
    """Attach the lemma's other attested senses so no single reading is presented as the only one."""
    found = lexicon.lookup(word.get("lemma") or "", word.get("root") or "")
    lit = (word.get("lit") or "").lower()
    word["alts"] = [s for s in found["senses"] if s.lower() != lit]
    word["alts_level"] = found["level"]
    return word


def render_markdown(words):
    """A readable interlinear table for one passage."""
    header = "| # | Arabic | Segmentation | Root | Gloss | Literal | In context | Other attested senses |"
    lines = [header, "|---|---|---|---|---|---|---|---|"]
    for w in words:
        cells = [str(w["i"]), w["ar"], w.get("seg"), w.get("root"), w.get("gloss"),
                 w.get("lit"), w.get("ctx"), "; ".join(w.get("alts") or [])]
        lines.append("| " + " | ".join(str(c) if c else "" for c in cells) + " |")
    return "\n".join(lines)
