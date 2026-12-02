"""Build a compact, self-contained HTML deck focused on the fine-tuned glosser.

Run:
    .venv\\Scripts\\python.exe scripts\\10_presentation_html.py

Output:
    GLOSSING_PRESENTATION.html
"""
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "GLOSSING_PRESENTATION.html"


def load_metrics():
    data = {}
    for name in ("fast", "zeroshot", "fewshot3"):
        path = ROOT / "outputs" / "eval" / name / "metrics.json"
        data[name] = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    return data


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fmt(value):
    return f"{value:.2f}"


def stat(value, label):
    return f'<div class="stat"><strong>{escape(value)}</strong><span>{escape(label)}</span></div>'


def gain_row(label, value, max_value):
    width = max(0.0, min(100.0, (value / max_value) * 100.0)) if max_value else 0.0
    return (
        '<div class="gain-row">'
        f'<div class="gain-head"><span>{escape(label)}</span><strong>+{value:.2f}</strong></div>'
        '<div class="gain-track">'
        f'<span class="gain-fill" style="width:{width:.1f}%"></span>'
        "</div>"
        "</div>"
    )


def slide(kicker, title, body, level=2, title_class=""):
    tag = f"h{level}"
    class_attr = f' class="{title_class}"' if title_class else ""
    return (
        '<section class="slide" aria-label="'
        + escape(title)
        + '">'
        '<div class="slide-inner">'
        f'<p class="kicker">{kicker}</p>'
        f"<{tag}{class_attr}>{title}</{tag}>"
        f"{body}"
        "</div>"
        "</section>"
    )


def metric_table(ft, zs, fs, rows):
    header = (
        "<tr>"
        "<th>Metric</th>"
        '<th class="num">Fine-tuned</th>'
        '<th class="num">Zero-shot</th>'
        '<th class="num">3-shot</th>'
        "</tr>"
    )
    body = []
    for key, label in rows:
        body.append(
            "<tr>"
            f"<td>{escape(label)}</td>"
            f'<td class="num ft">{fmt(ft[key])}</td>'
            f'<td class="num">{fmt(zs[key])}</td>'
            f'<td class="num">{fmt(fs[key])}</td>'
            "</tr>"
        )
    return f'<table class="metric-table">{header}{"".join(body)}</table>'


def sentence_block(label, arabic, words):
    cells = []
    for word in words:
        text = (word.get("ar") or "").strip()
        gloss = (word.get("gloss") or "").strip()
        if not text or not gloss or gloss == "PUNC":
            continue
        root = (word.get("root") or "").strip()
        root_text = f"root {root}" if root else "function word"
        cells.append(
            '<div class="gloss-word">'
            f'<div class="gloss-ar" dir="rtl" lang="ar">{escape(text)}</div>'
            f'<div class="gloss-en">{escape(gloss)}</div>'
            f'<div class="gloss-root">{escape(root_text)}</div>'
            "</div>"
        )
    return (
        '<div class="sentence">'
        f'<p class="sentence-label">{escape(label)}</p>'
        f'<p class="sentence-ar" dir="rtl" lang="ar">{escape(arabic)}</p>'
        '<div class="word-grid">'
        + "".join(cells)
        + "</div></div>"
    )


def build_slides(metrics):
    ft = metrics["fast"]["all"]
    zs = metrics["zeroshot"]["all"]
    fs = metrics["fewshot3"]["all"]
    ft_u = metrics["fast"]["uthmani"]
    ft_b = metrics["fast"]["bare"]

    quran_rows = load_jsonl(ROOT / "outputs" / "translations_model_gloss_partial.jsonl")
    quran_6842 = next(row for row in quran_rows if row.get("sura") == 68 and row.get("aya") == 42)
    bukhari_rows = load_jsonl(ROOT / "outputs" / "ood_bukhari_test.jsonl")
    bukhari_1 = next(row for row in bukhari_rows if row.get("id") == "bukhari-1")

    slides = []

    slides.append(
        slide(
            "Project 23K0703 and 23K0691",
            "Fine-Grained Arabic Glossing with QLoRA",
            '<div class="title-grid">'
            "<div>"
            '<p class="lede">A word-level glosser for Quranic Arabic, built on Qwen3.5-9B.</p>'
            "<p>Roots, lemmas, part of speech, and glosses. Translation is a downstream check, "
            "not the core model.</p>"
            '<p class="small">2 December 2026</p>'
            "</div>"
            '<div class="title-word">'
            '<p class="arabic" dir="rtl" lang="ar">خَلِيفَةً</p>'
            '<p class="gloss">successor.F.INDF.ACC</p>'
            '<p class="meta">root خلف &nbsp;|&nbsp; lemma خليفة</p>'
            "</div>"
            "</div>",
            level=1,
            title_class="title",
        )
    )

    slides.append(
        slide(
            "Why this project",
            "A translation hides the analysis.",
            '<div class="grid-2">'
            "<div>"
            '<p class="lede">A reader sees one English sentence, but not the root, the lemma, '
            "the part of speech, or the sense chosen in context.</p>"
            "<p>The fine-tuned adapter supplies the interlinear layer. The interface lets a "
            "reader check it word by word.</p>"
            "<p>The base translator stays fixed. The adapter is the part that is trained, "
            "so it is a glosser, not a separately trained translator.</p>"
            "</div>"
            '<div class="word">'
            '<p class="arabic" dir="rtl" lang="ar">سَاقٍ</p>'
            '<p class="gloss">legs.M.INDF.GEN</p>'
            '<p class="meta">68:42 &nbsp;|&nbsp; root سوق &nbsp;|&nbsp; lemma ساق</p>'
            "<p>Core reading: shin or leg. Non-core: lower leg.</p>"
            '<p class="clean">The adapter keeps a core body-part reading, though the number is plural.</p>'
            "</div>"
            "</div>",
        )
    )

    slides.append(
        slide(
            "System and data",
            "Arabic in, inspectable words out.",
            '<div class="flow">'
            '<div class="flow-step"><strong>1. Input</strong>Arabic passage, Uthmani or bare.</div>'
            '<div class="flow-step"><strong>2. Gloss</strong>The adapter returns a structured word analysis.</div>'
            '<div class="flow-step"><strong>3. Inspect</strong>Select a word to see root, lemma, POS, gloss, and senses.</div>'
            "</div>"
            '<div class="stats">'
            + stat("6,236", "aligned verses")
            + stat("77,429", "words")
            + stat("5,089", "lexicon entries")
            + stat("2,000", "training examples")
            + "</div>"
            '<div class="grid-2">'
            "<div>"
            "<h3>Data</h3>"
            "<p>9,131 train, 505 dev, 2,118 test. 2,000 examples were used for training. "
            "Evaluation subset: 300 examples, 2,001 words, 1,063 Uthmani and 938 bare.</p>"
            "</div>"
            "<div>"
            "<h3>Adapter</h3>"
            "<p>Qwen3.5-9B, 4-bit QLoRA, rank 16, alpha 32, one epoch, 79.7 minutes on an "
            "RTX 4000 Ada.</p>"
            "</div>"
            "</div>",
        )
    )

    key_rows = [
        ("root", "Root"),
        ("lemma", "Lemma"),
        ("pos", "POS"),
        ("gloss_morpheme", "Gloss morpheme"),
        ("gloss_stem", "Gloss stem"),
        ("lit", "Literal"),
        ("ctx_chrf", "Context chrF"),
        ("seg", "Exact segmentation"),
    ]
    slides.append(
        slide(
            "Evaluation and results",
            "The fine-tuned model wins on every metric.",
            '<p class="lede">300 examples, 2,001 words, 13 metrics. The fine-tuned adapter beats '
            "zero-shot and 3-shot on every one.</p>"
            '<div class="stats">'
            + stat(fmt(ft["root"]) + "%", "root")
            + stat(fmt(ft["gloss_morpheme"]) + "%", "morpheme gloss")
            + stat(fmt(ft["ctx_chrf"]), "context chrF")
            + stat("+" + fmt(ft["root"] - fs["root"]), "root gain over 3-shot")
            + "</div>"
            + metric_table(ft, zs, fs, key_rows)
            + '<p class="small">Gain over 3-shot: root +37.78, morpheme gloss +46.75. '
            "All values are percentages except chrF.</p>",
        )
    )

    gains = [
        (label, ft[key] - fs[key])
        for key, label in [
            ("gloss", "Gloss"),
            ("gloss_morpheme", "Gloss morpheme"),
            ("lemma", "Lemma"),
            ("root", "Root"),
            ("lit", "Literal"),
            ("pos", "POS"),
            ("gloss_stem", "Gloss stem"),
            ("seg", "Exact segmentation"),
            ("seg_bare", "Bare segmentation"),
            ("ctx", "Context"),
            ("ctx_chrf", "Context chrF"),
            ("lemma_bare", "Bare lemma"),
            ("parsed", "Parsed"),
        ]
    ]
    gains.sort(key=lambda item: item[1], reverse=True)
    max_gain = gains[0][1] if gains else 1.0
    slides.append(
        slide(
            "Gain over 3-shot",
            "The gloss layer changes the most.",
            '<p class="lede">All 13 metrics improve. The largest gaps are in the gloss layer.</p>'
            '<div class="gain-grid">'
            + "".join(gain_row(label, value, max_gain) for label, value in gains)
            + "</div>"
            '<p class="small">Fine-tuned minus 3-shot, in percentage points. The bars use one shared scale.</p>',
        )
    )

    variant_rows = [
        ("root", "Root"),
        ("lemma", "Lemma"),
        ("pos", "POS"),
        ("gloss_morpheme", "Gloss morpheme"),
        ("ctx_chrf", "Context chrF"),
        ("seg", "Exact segmentation"),
    ]
    variant_body = []
    for key, label in variant_rows:
        variant_body.append(
            "<tr>"
            f"<td>{escape(label)}</td>"
            f'<td class="num ft">{fmt(ft_u[key])}</td>'
            f'<td class="num">{fmt(ft_b[key])}</td>'
            "</tr>"
        )
    slides.append(
        slide(
            "Input variants",
            "Uthmani helps, but bare input holds up.",
            '<p class="lede">The biggest drop is exact vocalisation. Root and lemma stay close.</p>'
            '<table class="metric-table">'
            '<tr><th>Metric</th><th class="num">Uthmani</th><th class="num">Bare</th></tr>'
            + "".join(variant_body)
            + "</table>"
            '<p class="small">Exact segmentation falls from 65.48 to 51.60. Root only falls from '
            "97.27 to 95.52, so the glosser remains usable on undiacritised input.</p>",
        )
    )

    slides.append(
        slide(
            "Word-level examples",
            "Three words, three readings.",
            '<div class="word-grid-3">'
            '<div class="word-card">'
            '<p class="arabic" dir="rtl" lang="ar">خَلِيفَةً</p>'
            '<p class="gloss">successor.F.INDF.ACC</p>'
            '<p class="meta">2:30 &nbsp;|&nbsp; root خلف &nbsp;|&nbsp; lemma خليفة</p>'
            "<p><strong>Core:</strong> successor. <strong>Non-core:</strong> vicegerent.</p>"
            '<p class="clean">Keeps the core reading.</p>'
            "</div>"
            '<div class="word-card">'
            '<p class="arabic" dir="rtl" lang="ar">سَاقٍ</p>'
            '<p class="gloss">legs.M.INDF.GEN</p>'
            '<p class="meta">68:42 &nbsp;|&nbsp; root سوق &nbsp;|&nbsp; lemma ساق</p>'
            "<p><strong>Core:</strong> shin or leg.</p>"
            '<p class="clean">Keeps a core body-part reading, though the number is plural.</p>'
            "</div>"
            '<div class="word-card">'
            '<p class="arabic" dir="rtl" lang="ar">كُرْسِيُّهُ</p>'
            '<p class="gloss">throne.M.NOM-3SG.M</p>'
            '<p class="meta">2:255 &nbsp;|&nbsp; root كرس &nbsp;|&nbsp; lemma كرسي</p>'
            "<p><strong>Core:</strong> seat, chair, footstool. <strong>Non-core:</strong> throne.</p>"
            '<p class="error">Chooses the familiar non-core reading. Mixed result.</p>'
            "</div>"
            "</div>",
        )
    )

    slides.append(
        slide(
            "Sentence-level glossing",
            "The same analysis runs across a whole sentence.",
            '<p class="lede">Every word gets a gloss and a root, not just the sentence.</p>'
            + sentence_block("Quran 68:42, nine words", quran_6842["arabic"], quran_6842["words"])
            + sentence_block("Sahih al-Bukhari 1, eight words", bukhari_1["text"], bukhari_1["words"]),
        )
    )

    ood_rows = [
        (
            "Musnad Ahmad 21403",
            "khaliq -> creator.ACT.PTCP.M.GEN; bikhuluq -> creation; kana -> used",
            "partial: idiom and verb-form errors",
            "error",
        ),
        (
            "Musnad Ahmad 8316",
            "salaka -> placed; yaltamis -> seek.VIII; sahhala -> made_easy.II",
            "partial: literal wording, roots correct",
            "error",
        ),
        (
            "Sahih Muslim",
            "al-din -> religion.M; al-nush -> advice.M",
            "clean",
            "clean",
        ),
        (
            "Legal maxim",
            "al-yaqin -> certainty.M; la -> not; yazul -> vanish.IPFV; al-shakk -> doubt.M",
            "clean",
            "clean",
        ),
        (
            "Imru al-Qays, Muallaqa",
            "qafa -> followed; al-Liwa, al-Dukhul, Hawmal treated as common nouns",
            "failure: poetry and place names",
            "error",
        ),
    ]
    ood_body = []
    for source, gloss, verdict, verdict_class in ood_rows:
        ood_body.append(
            "<tr>"
            f"<td>{escape(source)}</td>"
            f"<td>{escape(gloss)}</td>"
            f'<td class="{verdict_class}">{escape(verdict)}</td>'
            "</tr>"
        )
    slides.append(
        slide(
            "Out-of-domain glossing",
            "Roots generalise; idioms do not.",
            '<p class="lede">The same pattern holds across hadith, legal prose, and poetry.</p>'
            '<table class="metric-table">'
            "<tr><th>Source</th><th>Key gloss</th><th>Verdict</th></tr>"
            + "".join(ood_body)
            + "</table>"
            '<p class="small">Bukhari: simple nominal sentences hold, but particles and '
            "auxiliaries still fail. The poetry line fails on the imperative qafa and the place names.</p>",
        )
    )

    slides.append(
        slide(
            "Conclusion",
            "A strong glosser for word-level analysis.",
            '<div class="stats">'
            + stat(fmt(ft["root"]) + "%", "root")
            + stat(fmt(ft["gloss_morpheme"]) + "%", "morpheme gloss")
            + stat(fmt(ft["ctx_chrf"]), "context chrF")
            + stat("13 / 13", "metrics improved")
            + "</div>"
            '<p class="lede">The fine-tuned adapter is a clear improvement over zero-shot and '
            "3-shot prompting. It is strongest on roots, POS, lemma analysis, and morpheme-level "
            "glossing.</p>"
            "<p>Use it as a transparent reading aid, not an authority. The interface shows the "
            "evidence and the errors together.</p>"
            '<p class="small">Next: full test set, more morphological data, better idiom coverage, '
            "and proper noun handling.</p>",
        )
    )

    return slides


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Fine-grained Arabic glossing with a QLoRA adapter.">
  <title>Fine-Grained Arabic Glossing with QLoRA</title>
  <style>
    :root {
      --paper: #f4efe4;
      --ink: #1f1f1f;
      --muted: #6b6b6b;
      --rule: #d8d0c0;
      --accent: #2f5d50;
      --warm: #8a3f2f;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; min-height: 100%; }
    body {
      background: var(--paper);
      color: var(--ink);
      font-family: Arial, Helvetica, sans-serif;
      font-size: 15px;
      line-height: 1.45;
    }
    .deck { min-height: 100vh; }
    .slide {
      display: none;
      min-height: 100vh;
      padding: 40px clamp(20px, 5vw, 72px) 76px;
    }
    .slide.active { display: block; }
    .slide-inner { max-width: 1040px; margin: 0 auto; }
    .kicker { margin: 0 0 8px; color: var(--muted); font-size: 12px; }
    h1, h2, h3 { color: var(--ink); }
    h1 {
      margin: 0;
      font-size: clamp(36px, 6vw, 60px);
      line-height: 1.02;
      letter-spacing: -0.035em;
      text-wrap: balance;
    }
    h1.title { max-width: 14ch; }
    h2 {
      margin: 0 0 14px;
      font-size: clamp(26px, 3.8vw, 42px);
      line-height: 1.06;
      letter-spacing: -0.025em;
      max-width: 22ch;
      text-wrap: balance;
    }
    h3 { margin: 0 0 6px; font-size: 16px; line-height: 1.25; }
    p { margin: 0 0 10px; max-width: 72ch; }
    .lede {
      font-size: clamp(16px, 1.9vw, 22px);
      line-height: 1.35;
      color: var(--muted);
      max-width: 62ch;
    }
    .small { color: var(--muted); font-size: 12px; }
    .rule { height: 1px; background: var(--rule); margin: 18px 0; }
    .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 32px; }
    .stats {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin: 20px 0;
    }
    .stat { border-top: 1px solid var(--rule); padding-top: 8px; }
    .stat strong {
      display: block;
      font-size: clamp(24px, 3vw, 36px);
      line-height: 1;
      letter-spacing: -0.025em;
      font-variant-numeric: tabular-nums;
    }
    .stat span { display: block; margin-top: 4px; color: var(--muted); font-size: 12px; }
    .metric-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 13px;
    }
    .metric-table th {
      text-align: left;
      font-weight: 700;
      padding: 6px 5px;
      border-bottom: 1px solid var(--ink);
    }
    .metric-table td { padding: 6px 5px; border-bottom: 1px solid var(--rule); }
    .metric-table .num { text-align: right; font-variant-numeric: tabular-nums; }
    .metric-table .ft { color: var(--accent); font-weight: 700; }
    .gain-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px 28px;
      margin-top: 16px;
    }
    .gain-row { display: grid; gap: 4px; }
    .gain-head {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      font-size: 12px;
    }
    .gain-head strong { color: var(--accent); font-variant-numeric: tabular-nums; }
    .gain-track { height: 10px; background: #e4ddcf; }
    .gain-fill { display: block; height: 100%; background: var(--accent); }
    .word-grid-3 {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 24px;
      margin-top: 18px;
    }
    .word-card { border-top: 1px solid var(--rule); padding-top: 10px; }
    .word-card .arabic {
      margin: 0 0 2px;
      font-family: "Traditional Arabic", "Arabic Typesetting", Arial, sans-serif;
      font-size: 34px;
      line-height: 1.15;
      direction: rtl;
    }
    .word-card .gloss { margin: 0 0 2px; font-size: 16px; font-weight: 700; }
    .word-card .meta { margin: 0 0 8px; color: var(--muted); font-size: 11px; }
    .word-card p { margin-bottom: 6px; font-size: 13px; }
    .word { border-top: 1px solid var(--rule); padding-top: 12px; margin-top: 14px; }
    .word .arabic {
      margin: 0 0 2px;
      font-family: "Traditional Arabic", "Arabic Typesetting", Arial, sans-serif;
      font-size: 34px;
      line-height: 1.15;
      direction: rtl;
    }
    .word .gloss { margin: 0 0 2px; font-size: 17px; font-weight: 700; }
    .word .meta { margin: 0; color: var(--muted); font-size: 12px; }
    .clean { color: var(--accent); }
    .error { color: var(--warm); }
    .list { margin: 0; padding-left: 18px; }
    .list li { margin: 0 0 6px; }
    .flow { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 16px; }
    .flow-step {
      border-top: 1px solid var(--rule);
      padding-top: 8px;
      min-width: 160px;
      flex: 1;
    }
    .flow-step strong {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 2px;
    }
    .sentence { border-top: 1px solid var(--rule); padding-top: 8px; margin-top: 12px; }
    .sentence-label { margin: 0 0 2px; font-size: 11px; color: var(--muted); }
    .sentence-ar {
      margin: 0 0 6px;
      font-family: "Traditional Arabic", "Arabic Typesetting", Arial, sans-serif;
      font-size: 21px;
      line-height: 1.45;
      text-align: right;
    }
    .word-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 6px 14px;
    }
    .gloss-word { border-top: 1px solid var(--rule); padding-top: 4px; min-width: 0; }
    .gloss-ar {
      font-family: "Traditional Arabic", "Arabic Typesetting", Arial, sans-serif;
      font-size: 18px;
      line-height: 1.2;
      text-align: right;
    }
    .gloss-en { font-size: 11px; line-height: 1.25; overflow-wrap: anywhere; }
    .gloss-root { font-size: 10px; color: var(--muted); }
    .title-grid {
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 40px;
      align-items: end;
      margin-top: 22px;
    }
    .title-word { border-top: 1px solid var(--rule); padding-top: 10px; text-align: right; }
    .title-word .arabic {
      margin: 0 0 2px;
      font-family: "Traditional Arabic", "Arabic Typesetting", Arial, sans-serif;
      font-size: clamp(44px, 6vw, 68px);
      line-height: 1.1;
    }
    .title-word .gloss { margin: 0 0 2px; font-size: 17px; font-weight: 700; }
    .title-word .meta { margin: 0; color: var(--muted); font-size: 11px; }
    .footer {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      background: rgba(244, 239, 228, 0.96);
      border-top: 1px solid var(--rule);
      padding: 8px clamp(20px, 5vw, 72px);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      font-size: 11px;
      color: var(--muted);
    }
    .footer .nav { display: flex; gap: 14px; }
    .footer button {
      border: 0;
      background: none;
      color: var(--ink);
      font: inherit;
      text-decoration: underline;
      text-underline-offset: 3px;
      cursor: pointer;
      padding: 0;
    }
    .footer button:disabled { color: var(--rule); cursor: default; }
    .progress {
      position: fixed;
      top: 0;
      left: 0;
      height: 2px;
      background: var(--accent);
      width: 0;
      z-index: 2;
    }
    @media (max-width: 850px) {
      .grid-2, .stats, .word-grid-3, .title-grid { grid-template-columns: 1fr; }
      .word-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .slide { padding-top: 28px; }
    }
    @media (max-width: 600px) {
      .gain-grid { grid-template-columns: 1fr; }
    }
    @media (max-height: 760px) {
      .slide { padding-top: 22px; padding-bottom: 58px; }
      .kicker { margin-bottom: 4px; font-size: 11px; }
      h1 { font-size: clamp(32px, 4.6vw, 52px); }
      h2 { font-size: clamp(22px, 2.9vw, 34px); margin-bottom: 8px; }
      .lede { font-size: 15px; line-height: 1.3; margin-bottom: 8px; }
      p { margin-bottom: 7px; }
      .stats { margin: 12px 0; gap: 12px; }
      .stat strong { font-size: clamp(21px, 2.4vw, 30px); }
      .metric-table { font-size: 11.5px; margin-top: 6px; }
      .metric-table th, .metric-table td { padding: 4px 4px; }
      .gain-grid { gap: 7px 22px; margin-top: 8px; }
      .gain-head { font-size: 10.5px; }
      .gain-track { height: 8px; }
      .word-grid-3 { gap: 18px; margin-top: 10px; }
      .word-card .arabic { font-size: 28px; }
      .word-card p { font-size: 12px; }
      .sentence { margin-top: 8px; padding-top: 6px; }
      .sentence-ar { font-size: 18px; margin-bottom: 4px; }
      .gloss-ar { font-size: 15px; }
      .gloss-en { font-size: 10px; }
      .gloss-root { font-size: 9px; }
      .title-word .arabic { font-size: 44px; }
      .footer { padding-top: 5px; padding-bottom: 5px; }
    }
    @media print {
      .footer, .progress { display: none; }
      .slide {
        display: block;
        min-height: 100vh;
        padding: 28px 36px;
        page-break-after: always;
      }
    }
  </style>
</head>
<body>
  <div class="progress" id="progress"></div>
  <main class="deck" id="deck">
    <!-- SLIDES -->
  </main>
  <footer class="footer">
    <span>Fine-grained Arabic glossing with QLoRA</span>
    <span class="nav">
      <button type="button" id="prev">Prev</button>
      <button type="button" id="next">Next</button>
      <span id="counter">01 / 01</span>
    </span>
  </footer>
  <script>
    (() => {
      const slides = Array.from(document.querySelectorAll('.slide'));
      const counter = document.getElementById('counter');
      const progress = document.getElementById('progress');
      const prev = document.getElementById('prev');
      const next = document.getElementById('next');
      let index = 0;

      function show(nextIndex) {
        index = Math.max(0, Math.min(slides.length - 1, nextIndex));
        slides.forEach((slide, i) => {
          const active = i === index;
          slide.classList.toggle('active', active);
          slide.setAttribute('aria-hidden', active ? 'false' : 'true');
        });
        counter.textContent = String(index + 1).padStart(2, '0') + ' / ' + String(slides.length).padStart(2, '0');
        prev.disabled = index === 0;
        next.disabled = index === slides.length - 1;
        progress.style.width = ((index + 1) / slides.length * 100) + '%';
        window.scrollTo(0, 0);
        history.replaceState(null, '', '#slide-' + (index + 1));
      }

      prev.addEventListener('click', () => show(index - 1));
      next.addEventListener('click', () => show(index + 1));
      document.addEventListener('keydown', (event) => {
        if (['ArrowRight', 'PageDown', ' '].includes(event.key)) {
          event.preventDefault();
          show(index + 1);
        } else if (['ArrowLeft', 'PageUp'].includes(event.key)) {
          event.preventDefault();
          show(index - 1);
        } else if (event.key === 'Home') {
          event.preventDefault();
          show(0);
        } else if (event.key === 'End') {
          event.preventDefault();
          show(slides.length - 1);
        }
      });

      const match = window.location.hash.match(/slide-(\d+)/);
      show(match ? Number(match[1]) - 1 : 0);
    })();
  </script>
</body>
</html>
"""


def main():
    metrics = load_metrics()
    slides = build_slides(metrics)
    html = HTML_TEMPLATE.replace("    <!-- SLIDES -->", "\n".join(slides))
    OUT.write_text(html, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
