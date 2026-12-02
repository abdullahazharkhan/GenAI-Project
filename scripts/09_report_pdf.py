"""Build a minimal PDF evaluation report from the project artifacts.

Requires:
    reportlab, arabic-reshaper, python-bidi, matplotlib, pillow

Run:
    .venv\\Scripts\\python.exe scripts\\09_report_pdf.py

Outputs:
    RESEARCH_REPORT.pdf
    outputs/report/fig_*.png
"""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import arabic_reshaper
import matplotlib
import numpy as np
from bidi.algorithm import get_display
from matplotlib import font_manager
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "report"
OUT.mkdir(parents=True, exist_ok=True)
PDF_PATH = ROOT / "RESEARCH_REPORT.pdf"

FONT_DIR = Path(r"C:\Windows\Fonts")
INK = colors.HexColor("#1f1f1f")
MUTED = colors.HexColor("#6b6b6b")
RULE = colors.HexColor("#d9d9d9")
ACCENT = colors.HexColor("#2f5d50")
ACCENT_HEX = "#2f5d50"
INK_HEX = "#1f1f1f"
MUTED_HEX = "#6b6b6b"
LIGHT_HEX = "#bdbdbd"
MID_HEX = "#7a7a7a"

MODEL_KEYS = ["fast", "zeroshot", "fewshot3"]
MODEL_LABELS = {
    "fast": "Fine-tuned",
    "zeroshot": "Zero-shot",
    "fewshot3": "3-shot",
}
METRICS = [
    ("parsed", "Parsed"),
    ("seg", "Seg"),
    ("seg_bare", "Seg bare"),
    ("root", "Root"),
    ("lemma", "Lemma"),
    ("lemma_bare", "Lemma bare"),
    ("pos", "POS"),
    ("gloss", "Gloss"),
    ("gloss_morpheme", "Gloss morpheme"),
    ("gloss_stem", "Gloss stem"),
    ("lit", "Literal"),
    ("ctx", "Context"),
    ("ctx_chrf", "Context chrF"),
]


def register_fonts():
    pdfmetrics.registerFont(TTFont("Arial", str(FONT_DIR / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("Arial-Bold", str(FONT_DIR / "arialbd.ttf")))
    pdfmetrics.registerFont(TTFont("Arial-Italic", str(FONT_DIR / "ariali.ttf")))
    pdfmetrics.registerFont(TTFont("Arial-BoldItalic", str(FONT_DIR / "arialbi.ttf")))
    pdfmetrics.registerFontFamily(
        "Arial",
        normal="Arial",
        bold="Arial-Bold",
        italic="Arial-Italic",
        boldItalic="Arial-BoldItalic",
    )


def setup_matplotlib():
    font_manager.fontManager.addfont(str(FONT_DIR / "arial.ttf"))
    font_manager.fontManager.addfont(str(FONT_DIR / "arialbd.ttf"))
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.edgecolor": INK_HEX,
            "axes.linewidth": 0.6,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "grid.color": "#e3e3e3",
            "grid.linewidth": 0.6,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": INK_HEX,
            "ytick.color": INK_HEX,
        }
    )


def load_metrics():
    data = {}
    for key in MODEL_KEYS:
        path = ROOT / "outputs" / "eval" / key / "metrics.json"
        data[key] = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    return data


def load_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def strip_spines(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def pct_formatter(value, _pos):
    return f"{value:.0f}%"


def build_charts(metrics):
    # Figure 1: overall comparison.
    keys = ["root", "lemma", "pos", "gloss_morpheme", "gloss_stem", "lit", "ctx_chrf"]
    labels = ["Root", "Lemma", "POS", "Gloss morpheme", "Gloss stem", "Literal", "Context chrF"]
    y = np.arange(len(keys))
    height = 0.25

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.barh(
        y - height,
        [metrics["fast"]["all"][k] for k in keys],
        height,
        color=ACCENT_HEX,
        label="Fine-tuned",
    )
    ax.barh(
        y,
        [metrics["zeroshot"]["all"][k] for k in keys],
        height,
        color=LIGHT_HEX,
        label="Zero-shot",
    )
    ax.barh(
        y + height,
        [metrics["fewshot3"]["all"][k] for k in keys],
        height,
        color=MID_HEX,
        label="3-shot",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(pct_formatter))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    strip_spines(ax)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.6,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig_overall.png", dpi=220)
    plt.close(fig)

    # Figure 2: gain over 3-shot.
    items = [
        (label, metrics["fast"]["all"][key] - metrics["fewshot3"]["all"][key])
        for key, label in METRICS
    ]
    items.sort(key=lambda item: item[1])
    gain_labels = [item[0] for item in items]
    gains = [item[1] for item in items]
    y = np.arange(len(items))

    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    ax.barh(y, gains, height=0.66, color=ACCENT_HEX)
    ax.set_yticks(y)
    ax.set_yticklabels(gain_labels)
    ax.set_xlim(0, max(gains) * 1.18)
    ax.set_xlabel("Percentage points gained over 3-shot")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: f"+{value:.0f}"))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    strip_spines(ax)
    for i, value in enumerate(gains):
        ax.text(value + 0.7, i, f"+{value:.1f}", va="center", fontsize=7.5, color=INK_HEX)
    fig.tight_layout()
    fig.savefig(OUT / "fig_gains.png", dpi=220)
    plt.close(fig)

    # Figure 3: fine-tuned by input variant.
    keys = ["root", "lemma", "pos", "gloss_morpheme", "gloss_stem", "lit", "ctx_chrf"]
    labels = ["Root", "Lemma", "POS", "Gloss morpheme", "Gloss stem", "Literal", "Context chrF"]
    y = np.arange(len(keys))

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.barh(
        y - 0.18,
        [metrics["fast"]["uthmani"][k] for k in keys],
        0.34,
        color=ACCENT_HEX,
        label="Uthmani",
    )
    ax.barh(
        y + 0.18,
        [metrics["fast"]["bare"][k] for k in keys],
        0.34,
        color=LIGHT_HEX,
        label="Bare",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(pct_formatter))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    strip_spines(ax)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.6,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig_variants.png", dpi=220)
    plt.close(fig)

    # Figure 4: training loss.
    log = json.loads(
        (ROOT / "outputs" / "adapter_fast" / "training_run.json").read_text(encoding="utf-8")
    )["log_history"]
    train = [(row["step"], row["loss"]) for row in log if "loss" in row]
    eval_loss = next(row["eval_loss"] for row in log if "eval_loss" in row)
    steps = [row[0] for row in train]
    losses = [row[1] for row in train]

    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    ax.plot(steps, losses, color=INK_HEX, linewidth=1.5)
    ax.scatter([250], [eval_loss], color=ACCENT_HEX, s=22, zorder=3)
    ax.annotate(
        f"eval {eval_loss:.3f}",
        xy=(250, eval_loss),
        xytext=(190, eval_loss + 0.065),
        fontsize=7.5,
        color=MUTED_HEX,
        arrowprops=dict(arrowstyle="-", color=MUTED_HEX, lw=0.6),
    )
    ax.set_xlim(0, 260)
    ax.set_ylim(0, max(losses) * 1.12)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    strip_spines(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_loss.png", dpi=220)
    plt.close(fig)

    return {
        "overall": OUT / "fig_overall.png",
        "gains": OUT / "fig_gains.png",
        "variants": OUT / "fig_variants.png",
        "loss": OUT / "fig_loss.png",
    }


def image_flowable(path, width_cm):
    with PILImage.open(path) as image:
        width, height = image.size
    width_pt = width_cm * cm
    return Image(str(path), width=width_pt, height=width_pt * height / width)


def make_styles():
    return {
        "Title": ParagraphStyle(
            "Title",
            fontName="Arial-Bold",
            fontSize=21,
            leading=25,
            textColor=INK,
            spaceAfter=4,
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle",
            fontName="Arial",
            fontSize=10.5,
            leading=14,
            textColor=MUTED,
            spaceAfter=2,
        ),
        "Meta": ParagraphStyle(
            "Meta",
            fontName="Arial",
            fontSize=8.5,
            leading=11,
            textColor=MUTED,
            spaceAfter=8,
        ),
        "H1": ParagraphStyle(
            "H1",
            fontName="Arial-Bold",
            fontSize=14,
            leading=18,
            textColor=INK,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "H2": ParagraphStyle(
            "H2",
            fontName="Arial-Bold",
            fontSize=10.5,
            leading=14,
            textColor=INK,
            spaceBefore=8,
            spaceAfter=2,
        ),
        "Body": ParagraphStyle(
            "Body",
            fontName="Arial",
            fontSize=9.5,
            leading=13.5,
            textColor=INK,
            spaceAfter=5,
        ),
        "Small": ParagraphStyle(
            "Small",
            fontName="Arial",
            fontSize=8,
            leading=10.5,
            textColor=MUTED,
            spaceAfter=3,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            fontName="Arial",
            fontSize=8,
            leading=10.5,
            textColor=MUTED,
            spaceBefore=2,
            spaceAfter=8,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            fontName="Arial",
            fontSize=9.5,
            leading=13.5,
            textColor=INK,
            leftIndent=10,
            bulletIndent=0,
            spaceAfter=3,
        ),
        "Arabic": ParagraphStyle(
            "Arabic",
            fontName="Arial",
            fontSize=12,
            leading=17,
            textColor=INK,
            alignment=TA_RIGHT,
            spaceAfter=2,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            fontName="Arial-Bold",
            fontSize=7.5,
            leading=9.5,
            textColor=INK,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            fontName="Arial",
            fontSize=7.5,
            leading=9.5,
            textColor=INK,
        ),
        "TableCellSmall": ParagraphStyle(
            "TableCellSmall",
            fontName="Arial",
            fontSize=7,
            leading=8.6,
            textColor=INK,
        ),
    }


def table_style(header_rows=1):
    return TableStyle(
        [
            ("FONTNAME", (0, 0), (-1, -1), "Arial"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("TEXTCOLOR", (0, 0), (-1, -1), INK),
            ("FONTNAME", (0, 0), (-1, header_rows - 1), "Arial-Bold"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("LINEBELOW", (0, 0), (-1, header_rows - 1), 0.8, INK),
            ("LINEBELOW", (0, header_rows), (-1, -2), 0.3, RULE),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ]
    )


def overall_table(metrics):
    rows = [["Metric", "Fine-tuned", "Zero-shot", "3-shot", "Gain vs 3-shot"]]
    rows.append(
        [
            "Words",
            f"{metrics['fast']['all']['words']:,}",
            f"{metrics['zeroshot']['all']['words']:,}",
            f"{metrics['fewshot3']['all']['words']:,}",
            "n/a",
        ]
    )
    for key, label in METRICS:
        values = [metrics[name]["all"][key] for name in MODEL_KEYS]
        delta = values[0] - values[2]
        rows.append(
            [
                label,
                f"{values[0]:.2f}",
                f"{values[1]:.2f}",
                f"{values[2]:.2f}",
                f"{delta:+.2f}",
            ]
        )
    table = Table(rows, colWidths=[5.1 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 3.1 * cm])
    table.setStyle(table_style())
    return table


def variant_table(metrics):
    rows = [["Metric", "All", "Uthmani", "Bare"]]
    rows.append(
        [
            "Words",
            f"{metrics['fast']['all']['words']:,}",
            f"{metrics['fast']['uthmani']['words']:,}",
            f"{metrics['fast']['bare']['words']:,}",
        ]
    )
    for key, label in METRICS:
        values = [metrics["fast"][variant][key] for variant in ("all", "uthmani", "bare")]
        rows.append([label, f"{values[0]:.2f}", f"{values[1]:.2f}", f"{values[2]:.2f}"])
    table = Table(rows, colWidths=[5.2 * cm, 3.8 * cm, 3.8 * cm, 3.8 * cm])
    table.setStyle(table_style())
    return table


def two_column_table(rows):
    table = Table(rows, colWidths=[7.2 * cm, 9.2 * cm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Arial"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("TEXTCOLOR", (0, 0), (-1, -1), INK),
                ("FONTNAME", (0, 0), (0, -1), "Arial-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.3, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return table


def arabic_line(text, styles):
    reshaped = arabic_reshaper.reshape(text)
    visual = get_display(reshaped)
    return Paragraph(escape(visual), styles["Arabic"])


def short(text, limit=95):
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def build_story(metrics, figures, styles):
    story = []
    # Page 1: title and summary.
    story.append(Paragraph("Fine-Grained Arabic Glossing with QLoRA", styles["Title"]))
    story.append(
        Paragraph(
            "Evaluation report: metrics, charts, glossing examples, and out-of-domain checks",
            styles["Subtitle"],
        )
    )
    story.append(
        Paragraph(
            "Project 23K0703 and 23K0691 &nbsp;|&nbsp; 2 December 2026 &nbsp;|&nbsp; "
            "Qwen3.5-9B with the <b>adapter_fast</b> QLoRA adapter",
            styles["Meta"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=0.8, color=INK, spaceAfter=10))
    story.append(
        Paragraph(
            "The fine-tuned adapter is a clear improvement over both untuned baselines on every "
            "reported metric. It recovers roots and glosses far more reliably, but exact vocalisation "
            "and contextual English wording remain the weak points. The adapter is a glosser, not a "
            "separately trained translator. The qualitative checks show transparency gains in some "
            "contested terms, a mixed result for Kursi, and a gloss layer that is strongest on simple "
            "morphology and weaker on idioms, verb forms, and poetry.",
            styles["Body"],
        )
    )

    story.append(Paragraph("At a glance", styles["H2"]))
    story.append(
        two_column_table(
            [
                ["Training examples", "2,000 of 9,131 available"],
                ["Evaluation set", "300 examples / 2,001 words"],
                ["Fine-tuned root accuracy", "96.45%"],
                ["Fine-tuned morpheme gloss", "82.74%"],
                ["Fine-tuned context chrF", "64.32"],
                ["Gain over 3-shot on root", "+37.78 points"],
                ["Gain over 3-shot on gloss morpheme", "+46.75 points"],
            ]
        )
    )

    story.append(Paragraph("Key findings", styles["H1"]))
    bullets = [
        "Fine-tuning wins on every reported metric against both zero-shot and 3-shot prompting.",
        "The largest gains over 3-shot are exact gloss (+52.72), morpheme gloss (+46.75), "
        "lemma (+39.93), root (+37.78), and literal meaning (+37.08).",
        "The main weakness is exact vocalisation: segmentation is 58.97% exact but 93.50% after "
        "removing vowels.",
        "The fine-tuned model handles Uthmani input better than bare input, but still reaches 95.52% "
        "root and 80.42% morpheme gloss on bare input.",
        "Translation case studies show clear transparency gains for 2:30 and 68:42, and a mixed result "
        "for 2:255, where the gloss chose the non-core reading \"throne\".",
        "The Bukhari and additional non-Quranic checks show clean simple glosses but specific errors "
        "on particles, auxiliaries, verb forms, idioms, and place names.",
    ]
    for bullet in bullets:
        story.append(Paragraph(bullet, styles["Bullet"], bulletText="•"))

    # Page 2: data and training.
    story.append(PageBreak())
    story.append(Paragraph("Data and training", styles["H1"]))
    story.append(Paragraph("Data", styles["H2"]))
    story.append(
        two_column_table(
            [
                ["Aligned verses", "6,236"],
                ["Words", "77,429"],
                ["Lexicon entries", "5,089"],
                ["Train / dev / test examples", "9,131 / 505 / 2,118"],
                ["Evaluation subset", "300 examples / 2,001 words"],
                ["Evaluation variants", "1,063 Uthmani words / 938 bare words"],
            ]
        )
    )

    story.append(Paragraph("Training", styles["H2"]))
    story.append(
        two_column_table(
            [
                ["Base model", "Qwen3.5-9B, 4-bit QLoRA"],
                ["LoRA rank / alpha", "16 / 32"],
                ["Training examples", "2,000"],
                ["Epochs", "1"],
                ["Batch / gradient accumulation", "1 / 8"],
                ["Learning rate", "2e-4"],
                ["Maximum sequence length", "2,560"],
                ["Train loss", "0.1184"],
                ["Evaluation loss", "0.0744"],
                ["Training runtime", "79.7 min"],
                ["Hardware", "NVIDIA RTX 4000 Ada, 20 GB VRAM"],
            ]
        )
    )
    story.append(Paragraph("Training loss", styles["H2"]))
    story.append(image_flowable(figures["loss"], 16.4))
    story.append(
        Paragraph(
            "Figure 1. Training loss by step. The final evaluation loss is 0.0744.",
            styles["Caption"],
        )
    )

    # Page 3: overall metrics and comparison chart.
    story.append(PageBreak())
    story.append(Paragraph("Overall metrics", styles["H1"]))
    story.append(
        Paragraph(
            "The same 300-example, 2,001-word subset is used for all three models. All values except "
            "words are percentages. <b>ctx_chrf</b> is chrF multiplied by 100.",
            styles["Body"],
        )
    )
    story.append(overall_table(metrics))
    story.append(Spacer(1, 6))
    story.append(image_flowable(figures["overall"], 16.4))
    story.append(
        Paragraph(
            "Figure 2. Fine-tuned, zero-shot, and 3-shot results on key metrics.",
            styles["Caption"],
        )
    )

    # Page 4: gain and variant charts.
    story.append(PageBreak())
    story.append(Paragraph("Where the gain comes from", styles["H1"]))
    story.append(image_flowable(figures["gains"], 16.4))
    story.append(
        Paragraph(
            "Figure 3. Absolute improvement of the fine-tuned model over 3-shot, in percentage points.",
            styles["Caption"],
        )
    )
    story.append(Paragraph("Input variants", styles["H1"]))
    story.append(image_flowable(figures["variants"], 16.4))
    story.append(
        Paragraph(
            "Figure 4. Fine-tuned results on Uthmani and bare input. The gap is largest on exact "
            "segmentation and smallest on root and lemma.",
            styles["Caption"],
        )
    )

    # Page 5: variant table and translation cases.
    story.append(PageBreak())
    story.append(Paragraph("Fine-tuned results by input variant", styles["H1"]))
    story.append(variant_table(metrics))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "The model is more accurate on Uthmani input, but the drop on bare input is modest for "
            "root and lemma. Exact vocalisation is the main source of error.",
            styles["Small"],
        )
    )

    story.append(Paragraph("Glossing case studies", styles["H1"]))
    story.append(
        Paragraph(
            "Each case starts with the fine-tuned word gloss. The constrained translation is shown only "
            "as a check on how the gloss carries through. Quotes are shortened to the relevant clause; "
            "full outputs are in the Markdown report and JSONL files.",
            styles["Body"],
        )
    )

    story.append(Paragraph("2:30: successor or vicegerent", styles["H2"]))
    story.append(arabic_line("خَلِيفَةً", styles))
    story.append(
        Paragraph(
            "<b>Base direct:</b> \"Indeed, I will place a vicegerent upon the earth.\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Fine-tuned gloss + constrained:</b> \"indeed I am making in the earth a successor\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Gold gloss + constrained:</b> \"indeed I am making in the earth a successor\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "The fine-tuned gloss is <b>successor.F.INDF.ACC</b>. The constrained output keeps the core "
            "reading \"successor\"; the direct output uses the interpretive \"vicegerent\". Clear gain.",
            styles["Small"],
        )
    )

    story.append(Paragraph("2:255: Kursi and divine fatigue, a mixed result", styles["H2"]))
    story.append(arabic_line("كُرْسِيُّهُ", styles))
    story.append(
        Paragraph(
            "<b>Base direct:</b> \"His Kursi extends over the heavens and the earth, and His preservation "
            "of both tires Him not.\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Fine-tuned gloss + constrained:</b> \"His throne encompasses the heavens and the earth, "
            "and He does not tire of guarding them.\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Gold gloss + constrained:</b> \"His seat encompasses the heavens and the earth, and He "
            "does not tire of guarding them.\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "The fine-tuned gloss is <b>throne.M.NOM-3SG.M</b>. The final clause is clearer, but "
            "\"throne\" is a non-core reading. The core reading is \"seat / chair / footstool\". Mixed result.",
            styles["Small"],
        )
    )

    # Page 6: third translation case and OOD table.
    story.append(PageBreak())
    story.append(Paragraph("68:42: leg or feet", styles["H2"]))
    story.append(arabic_line("سَاقٍ", styles))
    story.append(
        Paragraph(
            "<b>Base direct:</b> \"On the Day when their feet will be exposed, and they will be called "
            "to prostrate, but they will not be able to.\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Fine-tuned gloss + constrained:</b> \"on the day [the] removal [of] the legs and [they] "
            "are called to the prostration but [they] are not able.\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Gold gloss + constrained:</b> \"on the day [the] shins [are] removed and [they] are "
            "called to the prostrate [but] not able.\"",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "The fine-tuned gloss is <b>legs.M.INDF.GEN</b>. The direct output changes the body part to "
            "\"feet\"; the constrained output keeps \"legs\", which falls inside the core \"shin / leg\" "
            "reading. Clear gain in lexical transparency.",
            styles["Small"],
        )
    )

    story.append(Paragraph("Out-of-domain check: Sahih al-Bukhari", styles["H1"]))
    ood_rows = load_jsonl(ROOT / "outputs" / "ood_bukhari_test.jsonl")
    rows = [
        [
            Paragraph("ID", styles["TableHeader"]),
            Paragraph("Base direct", styles["TableHeader"]),
            Paragraph("Fine-tuned gloss + constrained", styles["TableHeader"]),
            Paragraph("Note", styles["TableHeader"]),
        ]
    ]
    notes = {
        "bukhari-1": "good",
        "bukhari-8": "literal",
        "bukhari-5027": "format failure",
        "bukhari-6018": "usable",
        "bukhari-6114": "gloss error: la",
        "bukhari-muslim-13": "usable",
        "bukhari-muslim-10": "plural gloss error",
    }
    for row in ood_rows:
        rows.append(
            [
                Paragraph(escape(row["id"]), styles["TableCellSmall"]),
                Paragraph(escape(short(row["direct"], 86)), styles["TableCellSmall"]),
                Paragraph(escape(short(row["constrained"], 86)), styles["TableCellSmall"]),
                Paragraph(escape(notes.get(row["id"], "")), styles["TableCellSmall"]),
            ]
        )
    ood_table = Table(rows, colWidths=[3.0 * cm, 5.6 * cm, 5.6 * cm, 2.4 * cm], repeatRows=1)
    ood_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Arial"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
                ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(
        Paragraph(
            "Seven short passages were passed through the web pipeline. The outputs are shortened for "
            "layout; full outputs are in <b>outputs/ood_bukhari_test.jsonl</b>.",
            styles["Small"],
        )
    )
    story.append(ood_table)

    # Page 7: OOD notes, limitations, conclusion.
    story.append(PageBreak())
    story.append(Paragraph("What the Bukhari check shows", styles["H2"]))
    story.append(
        Paragraph(
            "The direct translations were fluent and accurate for all seven passages. The constrained "
            "outputs were usually understandable but more literal; Bukhari 5027 failed completely and "
            "produced a pipe-separated gloss list instead of a sentence.",
            styles["Body"],
        )
    )
    for bullet in [
        "<b>la</b> (the negative particle) in Bukhari 6114 is tagged <b>PRO</b> and glossed "
        "<b>and_not</b>. It should be a negative particle meaning \"not\".",
        "<b>kana</b> (the auxiliary) in Bukhari 6018 is glossed <b>used.PFV.3SG.M</b>. In this "
        "construction it means \"was\" or \"used to\".",
        "<b>ta'allama</b> in Bukhari 5027 is glossed <b>learn.VIII.PFV.3SG.M</b>. The form is V, not VIII.",
        "<b>fa-l-yaqul</b> in Bukhari 6018 is glossed <b>said.IPFV.JUSS.3SG.M</b>. The jussive means "
        "\"let him say\", not \"said\".",
        "<b>lisanihi</b> and <b>yadihi</b> in Bukhari and Muslim 10 are glossed as plural <b>tongues</b> "
        "and <b>hands</b>. The source and context are singular.",
        "<b>khayran</b> in Bukhari 6018 is glossed <b>better.M.SG.INDF.ACC</b>; in context it means "
        "\"good\".",
    ]:
        story.append(Paragraph(bullet, styles["Bullet"], bulletText="•"))

    story.append(
        Paragraph(
            "The model handles the main religious vocabulary correctly: Allah, al-Islam, al-Qur'an, and "
            "al-Muslim all receive stable roots and glosses. The main weakness is not the root lexicon but "
            "the finer grammatical labels, idioms, and proper names.",
            styles["Body"],
        )
    )

    story.append(Paragraph("Additional non-Quranic check", styles["H1"]))
    story.append(
        Paragraph(
            "Five more passages were tested after the Bukhari run: two Musnad Ahmad hadiths, one "
            "Sahih Muslim hadith, a legal maxim, and the opening line of Imru al-Qays. The table "
            "keeps the focus on the gloss layer.",
            styles["Body"],
        )
    )
    extra_rows = load_jsonl(ROOT / "outputs" / "ood_musnad_test.jsonl")
    source_labels = {
        "ahmad-21403": "Musnad Ahmad 21403",
        "ahmad-8316": "Musnad Ahmad 8316",
        "muslim-nasiha": "Sahih Muslim",
        "maxim-yaqin": "Legal maxim",
        "poetry-imru": "Imru al-Qays, Muallaqa",
    }
    extra_notes = {
        "ahmad-21403": (
            "khaliq -> creator.ACT.PTCP.M.GEN; bikhuluq -> creation; kana -> used",
            "partial: idiom and verb-form errors",
        ),
        "ahmad-8316": (
            "salaka -> placed; yaltamis -> seek.VIII; sahhala -> made_easy.II",
            "partial: literal wording, roots correct",
        ),
        "muslim-nasiha": (
            "al-din -> religion.M; al-nush -> advice.M",
            "clean",
        ),
        "maxim-yaqin": (
            "al-yaqin -> certainty.M; la -> not; yazul -> vanish.IPFV; al-shakk -> doubt.M",
            "clean",
        ),
        "poetry-imru": (
            "qafa -> followed; al-Liwa, al-Dukhul, Hawmal treated as common nouns",
            "failure: poetry and place names",
        ),
    }
    extra_table_rows = [
        [
            Paragraph("Source", styles["TableHeader"]),
            Paragraph("Key gloss", styles["TableHeader"]),
            Paragraph("Verdict", styles["TableHeader"]),
        ]
    ]
    for row in extra_rows:
        gloss, verdict = extra_notes.get(row["id"], ("", ""))
        extra_table_rows.append(
            [
                Paragraph(escape(source_labels.get(row["id"], row["id"])), styles["TableCellSmall"]),
                Paragraph(escape(gloss), styles["TableCellSmall"]),
                Paragraph(escape(verdict), styles["TableCellSmall"]),
            ]
        )
    extra_table = Table(
        extra_table_rows,
        colWidths=[4.0 * cm, 9.6 * cm, 3.4 * cm],
        repeatRows=1,
    )
    extra_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Arial"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
                ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(extra_table)
    story.append(
        Paragraph(
            "The gloss layer generalises best on simple nominal sentences and familiar religious "
            "vocabulary. It is weaker on idioms, auxiliary verbs, verb forms, and proper names. "
            "The poetry line fails on both the imperative qafa and the place names.",
            styles["Small"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Limitations", styles["H1"]))
    for bullet in [
        "The evaluation subset is 300 examples, not the full 2,118-example test set.",
        "Training used 2,000 of 9,131 examples. More data or a longer run may change the absolute numbers.",
        "Memorisation is possible because the base model has seen the Quran and published translations.",
        "The out-of-domain checks are qualitative and small: twelve passages in total, no gold glosses, "
        "no score.",
        "The bias audit is incomplete. Nineteen contested terms are a demonstration, not a statistical result.",
        "The bracket instruction in constrained translation is unreliable, so added English words are not "
        "consistently marked.",
        "Exact vocalisation is the main error source, especially on bare input.",
    ]:
        story.append(Paragraph(bullet, styles["Bullet"], bulletText="•"))

    story.append(Paragraph("Conclusion", styles["H1"]))
    story.append(
        Paragraph(
            "The fine-tuned adapter is a clear improvement over both untuned baselines on every reported "
            "metric. The strongest results are root recovery, part-of-speech tagging, lemma analysis, and "
            "morpheme-level glossing. The model is less reliable on exact vocalisation and contextual "
            "English wording, but it produces a usable interlinear layer.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "The glossing examples show the intended value and the remaining risk. The adapter can keep "
            "the core reading of a contested term, as in 2:30 and 68:42, but it can also choose a familiar "
            "non-core reading, as in 2:255. The correct claim is transparency with visible errors, not "
            "automatic bias removal. The out-of-domain checks point in the same direction: the gloss layer "
            "is usable on simple hadith and legal prose, but idioms, verb forms, and proper names need more "
            "work.",
            styles["Body"],
        )
    )

    story.append(Paragraph("Sources", styles["H2"]))
    story.append(
        Paragraph(
            "Metrics: <b>outputs/eval/fast/metrics.json</b>, <b>outputs/eval/zeroshot/metrics.json</b>, "
            "<b>outputs/eval/fewshot3/metrics.json</b>. Training: <b>outputs/adapter_fast/training_run.json</b>. "
            "Glossing cases: <b>outputs/translations_model_gloss_partial.jsonl</b> and "
            "<b>outputs/translations.jsonl</b>. OOD checks: <b>outputs/ood_bukhari_test.jsonl</b>, "
            "<b>outputs/ood_musnad_test.jsonl</b>, <b>data/ood/bukhari_samples.tsv</b>, and "
            "<b>data/ood/musnad_ahmad_samples.tsv</b>. The full written report is <b>RESEARCH_REPORT.md</b>.",
            styles["Small"],
        )
    )
    story.append(
        Paragraph(
            "Generated by <b>scripts/09_report_pdf.py</b>. All English text uses Arial.",
            styles["Small"],
        )
    )
    return story


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(2.2 * cm, 1.45 * cm, A4[0] - 2.2 * cm, 1.45 * cm)
    canvas.setFont("Arial", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2.2 * cm, 1.05 * cm, "Fine-grained Arabic glossing evaluation")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.05 * cm, str(doc.page))
    canvas.restoreState()


def main():
    register_fonts()
    setup_matplotlib()
    metrics = load_metrics()
    figures = build_charts(metrics)
    styles = make_styles()
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=2.2 * cm,
        leftMargin=2.2 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="Fine-Grained Arabic Glossing with QLoRA",
        author="Project 23K0703 and 23K0691",
    )
    doc.build(
        build_story(metrics, figures, styles),
        onFirstPage=footer,
        onLaterPages=footer,
    )
    print(PDF_PATH)


if __name__ == "__main__":
    main()
