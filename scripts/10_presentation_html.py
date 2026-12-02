"""Build a self-contained HTML presentation focused on the fine-tuned glosser.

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


def fmt(value):
    return f"{value:.2f}"


def stat(value, label):
    return f'<div class="stat"><strong>{escape(value)}</strong><span>{escape(label)}</span></div>'


def bar_row(label, value, max_value, suffix=""):
    width = max(0.0, min(100.0, (value / max_value) * 100.0)) if max_value else 0.0
    return (
        '<div class="bar-row">'
        f'<span class="bar-label">{escape(label)}</span>'
        '<div class="bar-track">'
        f'<span class="bar-fill" style="width:{width:.1f}%"></span>'
        "</div>"
        f'<span class="bar-value">{value:.2f}{escape(suffix)}</span>'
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
        '<th>Metric</th>'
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


def build_slides(metrics):
    ft = metrics["fast"]["all"]
    zs = metrics["zeroshot"]["all"]
    fs = metrics["fewshot3"]["all"]
    ft_u = metrics["fast"]["uthmani"]
    ft_b = metrics["fast"]["bare"]

    slides = []

    slides.append(
        slide(
            "Project 23K0703 and 23K0691",
            "Fine-Grained Arabic Glossing with QLoRA",
            '<p class="lede">A word-level glosser for Quranic Arabic, built on Qwen3.5-9B.</p>'
            '<div class="rule"></div>'
            '<p class="small">Focus: roots, lemmas, part of speech, and glosses. '
            "Translation is a downstream check, not the core model.</p>"
            '<p class="small">2 December 2026</p>',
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
            '<p>The project makes every word inspectable. The fine-tuned adapter supplies the '
            "interlinear layer; the interface lets a reader check it.</p>"
            "</div>"
            '<div class="word">'
            '<p class="arabic" dir="rtl" lang="ar">خَلِيفَةً</p>'
            '<p class="gloss">successor.F.INDF.ACC</p>'
            '<p class="meta">root خلف &nbsp;|&nbsp; lemma خليفة</p>'
            '<p>Core reading: successor. Non-core: vicegerent.</p>'
            '<p class="clean">The fine-tuned gloss keeps the core reading.</p>'
            "</div>"
            "</div>",
        )
    )

    slides.append(
        slide(
            "System",
            "Arabic in, inspectable words out.",
            '<div class="flow">'
            '<div class="flow-step"><strong>1. Input</strong>Arabic passage, Uthmani or bare.</div>'
            '<div class="flow-step"><strong>2. Gloss</strong>The adapter returns a structured word analysis.</div>'
            '<div class="flow-step"><strong>3. Inspect</strong>Select a word to see root, lemma, POS, gloss, and senses.</div>'
            "</div>"
            '<div class="rule"></div>'
            '<p>The base translator is fixed. The adapter is the part that is trained. '
            "That separation lets us test the gloss layer without retraining a translator.</p>"
            '<p class="small">Local stack: Flask API, React and Tailwind interface, Qwen3.5-9B with '
            "<strong>adapter_fast</strong>.</p>",
        )
    )

    slides.append(
        slide(
            "Data",
            "A word-aligned Quranic corpus.",
            '<div class="stats">'
            + stat("6,236", "aligned verses")
            + stat("77,429", "words")
            + stat("5,089", "lexicon entries")
            + stat("2,000", "training examples")
            + "</div>"
            '<div class="grid-2">'
            "<div>"
            "<h3>Split</h3>"
            '<p>9,131 train examples, 505 dev, 2,118 test.</p>'
            "<h3>Evaluation subset</h3>"
            '<p>300 examples and 2,001 words: 1,063 Uthmani, 938 bare.</p>'
            "</div>"
            "<div>"
            "<h3>Why two input variants</h3>"
            '<p>Uthmani input includes the full orthography. Bare input removes the vowels. '
            "The comparison shows how much the model relies on vocalisation.</p>"
            "</div>"
            "</div>",
        )
    )

    slides.append(
        slide(
            "Model",
            "QLoRA on Qwen3.5-9B.",
            '<div class="grid-2">'
            "<div>"
            "<h3>Adapter</h3>"
            '<ul class="list">'
            "<li>4-bit QLoRA, rank 16, alpha 32</li>"
            "<li>2,000 examples, one epoch</li>"
            "<li>Batch 1, gradient accumulation 8</li>"
            "<li>Learning rate 2e-4, max length 2,560</li>"
            "</ul>"
            "</div>"
            "<div>"
            "<h3>Run</h3>"
            '<ul class="list">'
            "<li>Train loss 0.1184</li>"
            "<li>Evaluation loss 0.0744</li>"
            "<li>Runtime 79.7 minutes</li>"
            "<li>NVIDIA RTX 4000 Ada, 20 GB</li>"
            "</ul>"
            "</div>"
            "</div>"
            '<div class="rule"></div>'
            '<p class="lede">The adapter learns the gloss task, not a new translator.</p>',
        )
    )

    slides.append(
        slide(
            "Evaluation",
            "Thirteen metrics, one held-out set.",
            '<p>The evaluation checks exact segmentation, root, lemma, part of speech, gloss, '
            "morpheme gloss, stem gloss, literal meaning, context, and context chrF.</p>"
            '<div class="grid-2">'
            "<div>"
            "<h3>What the main metrics mean</h3>"
            '<ul class="list">'
            "<li><strong>Root:</strong> the consonants shared by the word family.</li>"
            "<li><strong>Lemma:</strong> the dictionary form.</li>"
            "<li><strong>Morpheme gloss:</strong> the segmented gloss with clitics and inflection.</li>"
            "<li><strong>Exact segmentation:</strong> the full vocalised segmentation.</li>"
            "</ul>"
            "</div>"
            "<div>"
            "<h3>What to watch</h3>"
            '<ul class="list">'
            "<li>Exact vocalisation is harder than bare segmentation.</li>"
            "<li>Context chrF is the loosest check.</li>"
            "<li>Parsed is a format check, not a quality score.</li>"
            "</ul>"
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
            "Overall results",
            "The fine-tuned model wins on every metric.",
            '<div class="stats">'
            + stat(fmt(ft["root"]) + "%", "root")
            + stat(fmt(ft["gloss_morpheme"]) + "%", "morpheme gloss")
            + stat(fmt(ft["ctx_chrf"]), "context chrF")
            + stat(fmt(ft["seg"]) + "%", "exact segmentation")
            + "</div>"
            + metric_table(ft, zs, fs, key_rows)
            + '<p class="small">All values are percentages. The same 300-example, 2,001-word '
            "subset is used for all three models.</p>",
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
    top_gains = gains[:7]
    max_gain = top_gains[0][1] if top_gains else 1.0
    slides.append(
        slide(
            "Gain over 3-shot",
            "The gloss layer changes the most.",
            '<p class="lede">Every metric improves. These are the largest gaps over the 3-shot baseline.</p>'
            '<div class="bars">'
            + "".join(bar_row(label, value, max_gain, " pts") for label, value in top_gains)
            + "</div>"
            '<p class="small">Gloss improves by 52.72 points, morpheme gloss by 46.75, '
            "lemma by 39.93, and root by 37.78.</p>",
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
            '<div class="grid-2">'
            "<div>"
            "<h3>Fine-tuned, Uthmani</h3>"
            '<div class="stats" style="grid-template-columns:repeat(2,minmax(0,1fr));">'
            + stat(fmt(ft_u["root"]) + "%", "root")
            + stat(fmt(ft_u["gloss_morpheme"]) + "%", "morpheme gloss")
            + "</div>"
            "</div>"
            "<div>"
            "<h3>Fine-tuned, bare</h3>"
            '<div class="stats" style="grid-template-columns:repeat(2,minmax(0,1fr));">'
            + stat(fmt(ft_b["root"]) + "%", "root")
            + stat(fmt(ft_b["gloss_morpheme"]) + "%", "morpheme gloss")
            + "</div>"
            "</div>"
            "</div>"
            '<table class="metric-table">'
            "<tr><th>Metric</th><th class=\"num\">Uthmani</th><th class=\"num\">Bare</th></tr>"
            + "".join(variant_body)
            + "</table>"
            '<p class="small">The biggest drop is exact vocalisation. Root and lemma stay close, '
            "which is why the glosser remains usable on undiacritised input.</p>",
        )
    )

    slides.append(
        slide(
            "Glossing examples",
            "Three words, three readings.",
            '<div class="word">'
            '<div class="grid-2">'
            "<div>"
            '<p class="arabic" dir="rtl" lang="ar">خَلِيفَةً</p>'
            '<p class="gloss">successor.F.INDF.ACC</p>'
            '<p class="meta">2:30 &nbsp;|&nbsp; root خلف &nbsp;|&nbsp; lemma خليفة</p>'
            "</div>"
            "<div>"
            "<p><strong>Core reading:</strong> successor. <strong>Non-core:</strong> vicegerent.</p>"
            '<p class="clean">The adapter keeps the core reading.</p>'
            "</div>"
            "</div>"
            "</div>"
            '<div class="word">'
            '<div class="grid-2">'
            "<div>"
            '<p class="arabic" dir="rtl" lang="ar">سَاقٍ</p>'
            '<p class="gloss">legs.M.INDF.GEN</p>'
            '<p class="meta">68:42 &nbsp;|&nbsp; root سوق &nbsp;|&nbsp; lemma ساق</p>'
            "</div>"
            "<div>"
            "<p><strong>Core reading:</strong> shin or leg.</p>"
            '<p class="clean">The adapter keeps a core body-part reading, though the number is plural.</p>'
            "</div>"
            "</div>"
            "</div>"
            '<div class="word">'
            '<div class="grid-2">'
            "<div>"
            '<p class="arabic" dir="rtl" lang="ar">كُرْسِيُّهُ</p>'
            '<p class="gloss">throne.M.NOM-3SG.M</p>'
            '<p class="meta">2:255 &nbsp;|&nbsp; root كرس &nbsp;|&nbsp; lemma كرسي</p>'
            "</div>"
            "<div>"
            "<p><strong>Core reading:</strong> seat, chair, footstool. <strong>Non-core:</strong> throne.</p>"
            '<p class="error">The adapter chooses the familiar non-core reading. Mixed result.</p>'
            "</div>"
            "</div>"
            "</div>",
        )
    )

    slides.append(
        slide(
            "Out-of-domain glossing",
            "Roots generalise; idioms do not.",
            '<div class="grid-2">'
            "<div>"
            '<h3 class="clean">Holds</h3>'
            '<ul class="list">'
            "<li><strong>Bukhari 1:</strong> deeds.M.PL and intention.F.PL.</li>"
            "<li><strong>Sahih Muslim:</strong> religion.M and advice.M.</li>"
            "<li><strong>Legal maxim:</strong> certainty.M, la is not, vanish.IPFV, doubt.M.</li>"
            "<li><strong>Musnad Ahmad 8316:</strong> roots for path, seek, easy, and Paradise are correct.</li>"
            "</ul>"
            "</div>"
            "<div>"
            '<h3 class="error">Breaks</h3>'
            '<ul class="list">'
            "<li><strong>Bukhari 6114:</strong> la is tagged PRO and glossed and_not.</li>"
            "<li><strong>Musnad Ahmad 21403:</strong> khaliq is a noun, not the imperative treat; "
            "bikhuluq is creation, not character; kana is used.</li>"
            "<li><strong>Musnad Ahmad 8316:</strong> salaka is placed, not traveled.</li>"
            "<li><strong>Poetry:</strong> qafa is followed, not the dual imperative stop; place names "
            "are treated as common nouns.</li>"
            "</ul>"
            "</div>"
            "</div>"
            '<div class="rule"></div>'
            '<p class="lede">Simple morphology transfers. Idioms, verb forms, and proper names need '
            "more work.</p>",
        )
    )

    slides.append(
        slide(
            "Limitations",
            "What this evaluation does not prove.",
            '<ul class="list">'
            "<li>The evaluation subset is 300 examples, not the full 2,118-example test set.</li>"
            "<li>Training used 2,000 of 9,131 examples.</li>"
            "<li>Memorisation is possible because the base model has seen the Quran and published translations.</li>"
            "<li>The out-of-domain checks are qualitative: twelve passages, no gold glosses, no score.</li>"
            "<li>The bias audit is incomplete. Nineteen contested terms are a demonstration, not a statistical result.</li>"
            "<li>Exact vocalisation is the main error source, especially on bare input.</li>"
            "<li>The model is a glosser, not a full morphological parser or a religious authority.</li>"
            "</ul>",
        )
    )

    slides.append(
        slide(
            "Conclusion",
            "A strong glosser, with visible limits.",
            '<div class="stats">'
            + stat(fmt(ft["root"]) + "%", "root")
            + stat(fmt(ft["gloss_morpheme"]) + "%", "morpheme gloss")
            + stat(fmt(ft["ctx_chrf"]), "context chrF")
            + stat("13 / 13", "metrics improved")
            + "</div>"
            '<p class="lede">The fine-tuned adapter is a clear improvement over zero-shot and 3-shot '
            "prompting. It is strongest on roots, POS, lemma analysis, and morpheme-level glossing.</p>"
            '<p>Use it as a transparent reading aid, not an authority. The interface shows the evidence '
            "and the errors together.</p>"
            '<p class="small">Next: full test set, more morphological data, better idiom coverage, and '
            "proper noun handling.</p>",
        )
    )

    slides.append(
        slide(
            "Demo",
            "Try the glosser.",
            '<div class="grid-2">'
            "<div>"
            "<h3>Open</h3>"
            '<p class="lede">http://127.0.0.1:5000</p>'
            "<h3>How to use</h3>"
            '<ol class="list">'
            "<li>Choose a sample or paste Arabic.</li>"
            "<li>Click Translate.</li>"
            "<li>Select a word to inspect its root, lemma, and senses.</li>"
            "</ol>"
            "</div>"
            "<div>"
            "<h3>Samples</h3>"
            '<ul class="list">'
            "<li>2:30 successor</li>"
            "<li>68:42 leg</li>"
            "<li>55:1-2 Quran</li>"
            "<li>94:6 ease</li>"
            "<li>Hadith purity</li>"
            "</ul>"
            "</div>"
            "</div>"
            '<div class="rule"></div>'
            '<p class="small">The adapter is local. The first request may take a few seconds while '
            "the model warms up.</p>",
        )
    )

    return slides


HTML_TEMPLATE = """<!doctype html>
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
      --accent-soft: #e4ece7;
      --warm: #8a3f2f;
      --warm-soft: #f2e4df;
      --field: #fbf8f1;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; min-height: 100%; }
    body {
      background: var(--paper);
      color: var(--ink);
      font-family: Arial, Helvetica, sans-serif;
      font-size: 16px;
      line-height: 1.5;
    }
    .deck { min-height: 100vh; }
    .slide {
      display: none;
      min-height: 100vh;
      padding: 52px clamp(24px, 6vw, 96px) 92px;
    }
    .slide.active { display: block; }
    .slide-inner { max-width: 1120px; margin: 0 auto; }
    .kicker {
      margin: 0 0 12px;
      color: var(--muted);
      font-size: 13px;
    }
    h1, h2, h3 { color: var(--ink); }
    h1 {
      margin: 0;
      font-size: clamp(40px, 7vw, 72px);
      line-height: 1.03;
      letter-spacing: -0.035em;
    }
    h1.title { max-width: 12ch; }
    h2 {
      margin: 0 0 18px;
      font-size: clamp(30px, 4.4vw, 50px);
      line-height: 1.06;
      letter-spacing: -0.025em;
      max-width: 18ch;
    }
    h3 { margin: 0 0 8px; font-size: 18px; line-height: 1.25; }
    p { margin: 0 0 14px; max-width: 72ch; }
    .lede {
      font-size: clamp(18px, 2.2vw, 25px);
      line-height: 1.4;
      color: var(--muted);
      max-width: 62ch;
    }
    .small { color: var(--muted); font-size: 13px; }
    .rule { height: 1px; background: var(--rule); margin: 24px 0; }
    .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 36px; }
    .stats {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 20px;
      margin: 28px 0;
    }
    .stat { border-top: 1px solid var(--rule); padding-top: 10px; }
    .stat strong {
      display: block;
      font-size: clamp(27px, 3.4vw, 43px);
      line-height: 1;
      letter-spacing: -0.025em;
      font-variant-numeric: tabular-nums;
    }
    .stat span { display: block; margin-top: 6px; color: var(--muted); font-size: 13px; }
    .metric-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 12px;
      font-size: 14px;
    }
    .metric-table th {
      text-align: left;
      font-weight: 700;
      padding: 8px 6px;
      border-bottom: 1px solid var(--ink);
    }
    .metric-table td { padding: 8px 6px; border-bottom: 1px solid var(--rule); }
    .metric-table .num { text-align: right; font-variant-numeric: tabular-nums; }
    .metric-table .ft { color: var(--accent); font-weight: 700; }
    .bars { display: grid; gap: 10px; margin-top: 18px; }
    .bar-row {
      display: grid;
      grid-template-columns: 170px minmax(0, 1fr) 78px;
      align-items: center;
      gap: 12px;
    }
    .bar-label { font-size: 14px; }
    .bar-track { height: 12px; background: #e4ddcf; }
    .bar-fill { display: block; height: 100%; background: var(--accent); }
    .bar-value {
      text-align: right;
      font-size: 14px;
      font-variant-numeric: tabular-nums;
    }
    .word { border-top: 1px solid var(--rule); padding-top: 14px; margin-top: 18px; }
    .word .arabic {
      margin: 0 0 4px;
      font-family: "Traditional Arabic", "Arabic Typesetting", Arial, sans-serif;
      font-size: 38px;
      line-height: 1.15;
      direction: rtl;
    }
    .word .gloss { margin: 0 0 4px; font-size: 19px; font-weight: 700; }
    .word .meta { margin: 0; color: var(--muted); font-size: 13px; }
    .clean { color: var(--accent); }
    .error { color: var(--warm); }
    .list { margin: 0; padding-left: 18px; }
    .list li { margin: 0 0 8px; }
    .flow { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 24px; }
    .flow-step {
      border-top: 1px solid var(--rule);
      padding-top: 12px;
      min-width: 170px;
      flex: 1;
    }
    .flow-step strong {
      display: block;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .footer {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      background: rgba(244, 239, 228, 0.96);
      border-top: 1px solid var(--rule);
      padding: 10px clamp(24px, 6vw, 96px);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      font-size: 12px;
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
      .grid-2, .stats { grid-template-columns: 1fr; }
      .bar-row { grid-template-columns: 120px minmax(0, 1fr) 70px; }
      .slide { padding-top: 34px; }
    }
    @media print {
      .footer, .progress { display: none; }
      .slide {
        display: block;
        min-height: 100vh;
        padding: 32px 40px;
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

      const match = window.location.hash.match(/slide-(\\d+)/);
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
