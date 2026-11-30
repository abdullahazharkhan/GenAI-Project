"""The prompt format and the model's output format. Training, evaluation and
inference all go through this module so the three can never drift apart."""
import json
import math

# Output keys, in the order the model writes them.
FIELDS = ["seg", "root", "lemma", "pos", "gloss", "lit", "ctx"]

SYSTEM_PROMPT = (
    "You are an expert in Classical Arabic morphology who writes interlinear glosses. "
    "For each numbered Arabic word, use the context to analyse it and output exactly one "
    "JSON object per line, in order, with these keys: "
    "i (the word number); "
    "seg (the word split into vocalised morphemes joined by '-'); "
    "root (Arabic root letters, empty string if none); "
    "lemma (vocalised dictionary form); "
    "pos (one part-of-speech tag per morpheme, joined by '-'); "
    "gloss (Leipzig-style gloss, one item per morpheme, joined by '-'); "
    "lit (context-free core meaning of the lemma); "
    "ctx (English meaning of the word in this context, with words added for English "
    "grammar in parentheses). Output only the JSON lines."
)


def make_chunks(n_words, chunk_size, context_pad):
    """Split a passage of n_words into balanced chunks.

    Returns [(start, end, ctx_start, ctx_end)] with end-exclusive indices.
    """
    if n_words <= 0:
        return []
    n_chunks = math.ceil(n_words / chunk_size)
    size = math.ceil(n_words / n_chunks)
    chunks = []
    for start in range(0, n_words, size):
        end = min(start + size, n_words)
        chunks.append((start, end, max(0, start - context_pad), min(n_words, end + context_pad)))
    return chunks


def build_user_prompt(context_words, target_words):
    lines = ["Context: " + " ".join(context_words), "Words:"]
    lines += [f"{i}. {w}" for i, w in enumerate(target_words, 1)]
    return "\n".join(lines)


def format_target(gold_words):
    """gold_words: [{"i": 1, "seg": ..., ...}] -> the assistant's answer text."""
    lines = []
    for w in gold_words:
        row = {"i": w["i"]}
        row.update({f: w[f] for f in FIELDS})
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines)


def build_messages(context_words, target_words, gold_words=None, shots=None):
    """Chat messages for one chunk. `shots` is an optional list of (user, assistant) texts."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, assistant in shots or []:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    messages.append({"role": "user", "content": build_user_prompt(context_words, target_words)})
    if gold_words is not None:
        messages.append({"role": "assistant", "content": format_target(gold_words)})
    return messages


import re as _re


def parse_output(text):
    """Tolerant parser for the model's answer. Returns a list of dicts that have an int 'i'."""
    # Strip chain-of-thought blocks emitted by reasoning models.
    text = _re.sub(r"<think>.*?</think>", "", text or "", flags=_re.S | _re.I)
    rows = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        start, end = line.find("{"), line.rfind("}")
        if start < 0 or end <= start:
            continue
        try:
            row = json.loads(line[start:end + 1])
            row["i"] = int(row["i"])
        except (ValueError, KeyError, TypeError):
            continue
        rows.append(row)
    return rows


def max_new_tokens_for(n_words):
    """Generous output budget: vocalised Arabic costs many tokens per word."""
    return min(2048, 60 + 130 * n_words)
