"""Step 1: download the raw data. Needs internet, no GPU.

  * Quranic Arabic Corpus morphology (Arabic-script fork by mustafa0x)
  * word-by-word English glosses from the quran.com API
  * published English translations from tanzil.net (for the bias audit)

Files that already exist are skipped, so the script can be re-run safely.

    python scripts/01_download_data.py
"""
import argparse
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss.paths import MORPH_FILE, TRANS_DIR, WBW_DIR  # noqa: E402
from gloss.utils import write_json  # noqa: E402

MORPH_URL = "https://raw.githubusercontent.com/mustafa0x/quran-morphology/master/quran-morphology.txt"
WBW_URL = "https://api.quran.com/api/v4/verses/by_chapter/{chapter}"
TANZIL_URL = "https://tanzil.net/trans/{name}"
DEFAULT_TRANSLATIONS = ["en.sahih", "en.pickthall", "en.yusufali", "en.shakir", "en.arberry", "en.hilali"]
HEADERS = {"User-Agent": "gloss-research-script/1.0", "Accept": "application/json, text/plain, */*"}


def get(url, params=None, retries=5):
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=60)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  retry in {wait}s after: {error}")
            time.sleep(wait)


def download_morphology():
    if MORPH_FILE.exists():
        print(f"morphology: already present at {MORPH_FILE}")
        return
    MORPH_FILE.parent.mkdir(parents=True, exist_ok=True)
    MORPH_FILE.write_bytes(get(MORPH_URL).content)
    print(f"morphology: saved {MORPH_FILE}")


def download_chapter(chapter):
    """All verses of one chapter with their words, following pagination."""
    verses, page = [], 1
    while page:
        data = get(WBW_URL.format(chapter=chapter), params={
            "words": "true", "word_fields": "text_uthmani,text_imlaei",
            "language": "en", "per_page": 50, "page": page,
        }).json()
        for verse in data["verses"]:
            verses.append({
                "verse_key": verse["verse_key"],
                "words": [{
                    "position": w.get("position"),
                    "char_type_name": w.get("char_type_name"),
                    "text_uthmani": w.get("text_uthmani"),
                    "text_imlaei": w.get("text_imlaei"),
                    "translation": (w.get("translation") or {}).get("text"),
                } for w in verse.get("words", [])],
            })
        page = data.get("pagination", {}).get("next_page")
        time.sleep(0.3)
    return verses


def download_word_by_word():
    WBW_DIR.mkdir(parents=True, exist_ok=True)
    for chapter in range(1, 115):
        target = WBW_DIR / f"{chapter:03d}.json"
        if target.exists():
            continue
        verses = download_chapter(chapter)
        write_json(target, verses)
        print(f"word-by-word: chapter {chapter} ({len(verses)} verses)")
    print(f"word-by-word: done, files in {WBW_DIR}")


def download_translations(names):
    TRANS_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = TRANS_DIR / f"{name}.txt"
        if target.exists():
            continue
        try:
            text = get(TANZIL_URL.format(name=name)).text
        except requests.RequestException as error:
            print(f"translation {name}: FAILED ({error}); the audit will run without it")
            continue
        if "|" not in text[:200]:
            print(f"translation {name}: unexpected content, not saved")
            continue
        target.write_text(text, encoding="utf-8")
        print(f"translation {name}: saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--translations", default=",".join(DEFAULT_TRANSLATIONS),
                        help="comma separated tanzil.net translation ids")
    args = parser.parse_args()
    download_morphology()
    download_word_by_word()
    download_translations([t for t in args.translations.split(",") if t])


if __name__ == "__main__":
    main()
