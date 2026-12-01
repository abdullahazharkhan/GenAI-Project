"""Local web interface for Arabic translation with clickable word roots.

Run after building the frontend:

    .venv\\Scripts\\python.exe web\\server.py

Then open http://127.0.0.1:5000
"""
import argparse
import logging
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gloss.arabic import tokenize_words  # noqa: E402
from gloss.lexicon import Lexicon  # noqa: E402
from gloss.modeling import generate_chat, load_model  # noqa: E402
from gloss.paths import DEFAULT_MODEL, LEXICON as LEXICON_PATH, OUTPUTS  # noqa: E402
from gloss.pipeline import gloss_passages  # noqa: E402
from gloss.translate import (  # noqa: E402
    constrained_messages,
    direct_messages,
    gloss_table,
    translation_budget,
)

DIST = Path(__file__).resolve().parent / "frontend" / "dist"
app = Flask(__name__, static_folder=None)
app.json.ensure_ascii = False

MODEL = None
TOKENIZER = None
LEXICON_DATA = None
LOCK = threading.Lock()
MAX_WORDS = 200


def load_resources(model_name, adapter, load_4bit):
    global MODEL, TOKENIZER, LEXICON_DATA
    print(f"loading model: {model_name}")
    if adapter:
        print(f"loading adapter: {adapter}")
    MODEL, TOKENIZER = load_model(model_name, adapter, load_4bit=load_4bit)
    LEXICON_DATA = Lexicon.load(LEXICON_PATH) if LEXICON_PATH.exists() else None
    print("model ready")


def analyse(text):
    words = tokenize_words(text)
    if not words:
        raise ValueError("No Arabic words found in the input.")
    if len(words) > MAX_WORDS:
        raise ValueError(f"Passage is too long ({len(words)} words); the limit is {MAX_WORDS}.")

    with LOCK:
        glossed = gloss_passages(
            MODEL, TOKENIZER, [words], batch_size=4, lexicon=LEXICON_DATA
        )[0]
        arabic = " ".join(words)
        table = gloss_table(glossed, LEXICON_DATA)
        conversations = [direct_messages(arabic), constrained_messages(arabic, table)]
        budgets = [translation_budget(len(words))] * 2

        if hasattr(MODEL, "disable_adapter"):
            with MODEL.disable_adapter():
                answers = generate_chat(
                    MODEL, TOKENIZER, conversations, budgets, batch_size=2
                )
        else:
            answers = generate_chat(
                MODEL, TOKENIZER, conversations, budgets, batch_size=2
            )

    return {
        "text": text,
        "words": glossed,
        "direct": answers[0],
        "constrained": answers[1],
    }


@app.get("/api/health")
def health():
    return jsonify({"ready": MODEL is not None, "words_limit": MAX_WORDS})


@app.post("/api/translate")
def translate():
    if MODEL is None:
        return jsonify({"error": "The model is not loaded yet."}), 503

    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Enter some Arabic text."}), 400

    try:
        return jsonify(analyse(text))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # keep the UI useful when a single request fails
        app.logger.exception("translation failed")
        return jsonify({"error": f"Translation failed: {exc}"}), 500


@app.get("/")
def index():
    if not (DIST / "index.html").exists():
        return (
            "Frontend not built. Run: cd web/frontend && npm install && npm run build",
            503,
        )
    return send_from_directory(DIST, "index.html")


@app.get("/<path:path>")
def assets_or_spa(path):
    target = DIST / path
    if target.is_file():
        return send_from_directory(DIST, path)
    return send_from_directory(DIST, "index.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=str(OUTPUTS / "adapter_fast"),
                        help="PEFT adapter for glossing; 'none' for the untuned base model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    adapter = None if args.adapter.lower() == "none" else args.adapter
    if adapter and not Path(adapter).exists():
        parser.error(f"adapter not found: {adapter}")
    if not (DIST / "index.html").exists():
        print("warning: frontend/dist is missing; build it with: cd web/frontend && npm install && npm run build")

    load_resources(args.model, adapter, not args.no_4bit)
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=False)


if __name__ == "__main__":
    main()
