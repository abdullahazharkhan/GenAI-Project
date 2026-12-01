# PROGRESS

Project: Mitigating Ideological Bias in Religious Text Translation via Fine-Grained Arabic-to-English Interlinear Glossing and LLM Alignment (23K0703, 23K0691).

Last updated: 2026-12-01. Deadline in the proposal: about 2026-11-21 (passed as of this update).

## Status

| Part | State |
|---|---|
| Data download script | Done (2026-11-18): morphology + 114 word-by-word chapters + 6 translations |
| Dataset builder (ETL) | Done (2026-11-18): 6236 verses, 77429 words, 0 skipped, 5089 lexicon entries; 9131/505/2118 train/dev/test examples |
| QLoRA training script | Smoke test done (2026-11-18): 200 examples, 1 epoch, train loss 0.332, eval loss 0.215, about 12.6 min. Reduced run done (2026-11-26): 2000 examples, 1 epoch, batch 1/grad-accum 8, 80 min, train loss 0.118, eval loss 0.074, saved to `outputs/adapter_fast`. `outputs/adapter` is still the smoke adapter; the full 3-epoch run remains unnecessary unless the metrics say otherwise. |
| Inference script | Smoke-tested on one sample (`outputs/inference/glosses.jsonl`); the 12 OOD samples in `data/ood/classical_samples.tsv` are **not** glossed yet |
| Web interface | Done (2026-12-01): Flask API + React/Tailwind UI in `web/`. Takes Arabic input, returns direct and gloss-constrained translations, and shows each word's root, lemma, POS, gloss, literal meaning and alternates on click. Tested on 1:1. |
| Evaluation and baselines | Fine-tuned quick eval done (2026-11-26): `outputs/eval/fast`, 300 test examples, 2001 words, parsed 100%, root 96.5%, gloss_morpheme 82.7%, ctx_chrf 64.3. Zero-shot done (2026-11-30): `outputs/eval/zeroshot`, same subset, parsed 99.2%, root 18.8%, gloss_morpheme 9.6%, ctx_chrf 42.7. Few-shot 3-shot done (2026-12-01): `outputs/eval/fewshot3`, parsed 99.7%, root 58.7%, gloss_morpheme 36.0%, ctx_chrf 45.3. Fine-tuning beats both baselines on every metric. |
| Stage 2: constrained translation | Done (2026-12-01): 18 contested verses translated both ways with the gold gloss, 18 rows in `outputs/translations.jsonl`. Constrained outputs are more literal but bracket use is inconsistent: 8 bracketed spans across the 18 constrained verses versus 3 in the direct ones. |
| Stage 2: bias audit | Keyword-only run done (2026-11-18, `--no-llm`): `outputs/audit/report.md`, 114 term × translation pairs. Rendering extraction and the LLM judge are `n/a`/empty; this is the skeleton, not the full audit. |
| Write-up | Not started |

The pure-Python code and the data pipeline have been executed. Model-side stages have moved past smoke tests: there is a 2000-example adapter, held-out quick metrics for the fine-tuned, zero-shot and 3-shot models, one test gloss and a keyword-only audit, but no OOD results, no LLM translations and no bias claim to report yet. Ordinary first-run bugs are still likely in the unrun stages.

What *was* checked while writing, by looking at the live sources:

- The morphology file was downloaded once and inspected: 130,030 segment lines, 77,429 words, the exact tag inventory, and the fact that 563 words contain two stems. The parser and the gloss rules were written against that real inventory.
- The quran.com API response shape (field names, the `end` marker word, pagination) was read from a live response for chapter 1.
- The tanzil.net translation format (`sura|aya|text`) was read from the live `en.sahih` file. The other five translation ids are well-known but were not individually fetched.
- All 19 contested-term locations and roots were looked up in the morphology file and match.

First-run checklist results (2026-11-18): `skipped_verses` is empty and `train_token_lengths` are median 672, p95 888, p99 964, max 1367 tokens, so no examples were dropped at `--max-length 1536`. Note that these lengths were measured with the Qwen2.5 tokenizer named in the build command, while training uses Qwen3.5; recheck if the dataset is rebuilt.

## The idea in one paragraph

A fluent translation hides its choices. When an Arabic word has several meanings, the translator picks one and the reader never sees the others. This project puts a transparent layer between the Arabic and the English: for every word, the model writes out its morphemes, root, grammar, its plain dictionary meaning, and its meaning in this context. The context-dependent choice is still made (the "river bank versus money bank" problem), but it is shown next to the literal meaning and the other attested senses instead of replacing them.

## Design decisions

### 1. Layered output per word

Picking a meaning from context is itself interpretation, which seems to conflict with the proposal's goal of avoiding "interpretive flattening". The resolution is to output layers and keep them all visible:

| Field | Meaning | Objective? |
|---|---|---|
| `seg` | word split into vocalised morphemes, joined by `-` | yes |
| `root` | Arabic root letters | yes |
| `lemma` | dictionary form | yes |
| `pos` | one tag per morpheme | yes |
| `gloss` | Leipzig-style gloss line, aligned with `seg` | yes |
| `lit` | context-free core meaning of the lemma | corpus-derived |
| `ctx` | meaning in this context | the model's interpretive choice |
| `alts` | other senses the lemma has elsewhere in the corpus | added after generation from the lexicon |

Example of one training target line (word 1 of verse 1:1):

```json
{"i":1,"seg":"بِ-سْمِ","root":"سمو","lemma":"اسْم","pos":"P-N","gloss":"PREP-name.M.GEN","lit":"name","ctx":"In (the) name"}
```

The model generates the first seven fields. `alts` is looked up afterwards in `lexicon.json` rather than generated, which keeps the output short and makes the alternates traceable to corpus evidence.

### 2. Where `lit` and the alternates come from

There is no ready-made English sense dictionary keyed to this corpus, so it is derived from the data. For each lemma, all of its contextual glosses across the Quran are collected, translator insertions in parentheses are removed, function words from clitics are stripped ("and their hearts" becomes "hearts"), and inflected forms are grouped with a small stemmer. The most frequent group is `lit`; the rest are the alternates. See `gloss/lexicon.py`.

This is a heuristic. Irregular English forms ("say" and "said") are not merged, and `lit` means "most frequent meaning in the Quran", which is not always the etymological core.

### 3. Input variants

The Quran is fully vocalised in Uthmani spelling. Hadith and legal texts are usually unvocalised and use ordinary spelling. A model trained only on Uthmani text would fail on them. Each training example is therefore written in one of three ways, chosen at random: Uthmani (40%), ordinary spelling with vowels (30%), ordinary spelling without vowels (30%). The target is always the fully vocalised analysis, so on bare input the model also has to restore the vowels. The test set contains every chunk twice (Uthmani and bare) so both conditions are measured.

### 4. Context and chunking

The model glosses at most 10 words per request and sees up to 15 words of context on each side. Words are given as a numbered list and the answer refers to them by number, because some single Quranic words are written as two words in ordinary spelling. Both numbers are constants in `gloss/paths.py`.

### 5. Split by surah

Random verse splits leak: neighbouring verses share phrases. Whole surahs are assigned to train, dev (about 4% of words) or test (about 8%) with a fixed seed. The surah lists are saved in `build_report.json`.

### 6. Gloss conventions

Leipzig Glossing Rules, with two simplifications: every morpheme boundary is written `-` (clitic boundaries are not marked with `=`), and multi-word lexical meanings use `_`. Stems are glossed `meaning.CATEGORIES`; prefixes, suffixes and pronouns get labels only. Category labels: `PFV IPFV IMP PASS IND SBJV JUSS ACT.PTCP PASS.PTCP VN INDF NOM ACC GEN`, person/number/gender as `3PL.M`, verb forms II to XII as roman numerals (form I is unmarked). Prefix labels: `CONJ DEF PREP RESUM EMPH Q VOC RES PURP CIRC FUT CAUS` and a few rarer ones. The full mapping is in `gloss/leipzig.py`.

### 7. Model

`Qwen/Qwen3.5-9B`, LoRA rank 16 on all attention and MLP projections, 4-bit base (QLoRA), loss on the answer only. Substituted for the originally planned Qwen2.5-7B because the machine's available model is Qwen3.5-9B (via Hugging Face). Training code adapted for transformers 5.x (warmup_steps, no group_by_length) and for Qwen3.x thinking mode (enable_thinking=False). Any chat model on Hugging Face can still be substituted with `--model`.

## Data sources

| Source | Used for | Notes |
|---|---|---|
| Quranic Arabic Corpus morphology v0.4, Arabic-script fork (`mustafa0x/quran-morphology` on GitHub) | segmentation, roots, lemmas, POS, features | Derived from the Leeds corpus (Kais Dukes). The original is distributed under the GNU GPL with attribution terms. The fork's repository page shows no licence file. Cite both. |
| quran.com API v4, word-by-word English | `ctx` gloss, Uthmani and ordinary-spelling word text | Public endpoint, no key needed at the time of writing. |
| tanzil.net English translations (Sahih International, Pickthall, Yusuf Ali, Shakir, Arberry, Hilali-Khan) | bias audit only | Tanzil's terms allow non-commercial use with attribution. |

**MASAQ is not used.** The proposal names it, but it is only available as a manual download from Mendeley Data, its 20-column layout could not be confirmed without the files, and the Quranic Arabic Corpus already supplies every field the gloss needs. If you want it in the project, the natural addition is its syntactic-role column as one more output field. Say so in the report rather than claiming it was used.

Check the licence terms of all three sources before publishing the dataset or the adapter.

## Files

```
requirements.txt
gloss/
  paths.py        file locations, default model, chunk sizes
  utils.py        JSON and JSONL helpers
  arabic.py       diacritic stripping, loose matching keys, word tokeniser
  morphology.py   parser for the morphology file
  leipzig.py      corpus features to gloss line and POS tags
  lexicon.py      sense inventory: literal meaning and alternates per lemma
  schema.py       system prompt, user prompt, target format, output parser, chunking
  modeling.py     model loading and batched greedy generation
  pipeline.py     gloss any passage, attach alternates, render a table
  translate.py    shared direct/constrained translation prompts
web/
  server.py       Flask API and static file server
  frontend/       React + Tailwind UI (Vite)
scripts/
  01_download_data.py    fetch morphology, word-by-word glosses, translations
  02_build_dataset.py    build verses.jsonl, lexicon.json, train/dev/test.jsonl
  03_train.py            QLoRA fine-tuning
  04_infer.py            gloss arbitrary Arabic text
  05_evaluate.py         metrics on held-out surahs, zero-shot and few-shot baselines
  06_translate.py        direct versus gloss-constrained translation
  07_bias_audit.py       audit contested terms across translations
data/
  contested_terms.json        19 hand-written contested words with their readings
  ood/classical_samples.tsv   Hadith, legal maxims, a poetry line, three polysemy tests
```

`schema.py` is the single definition of the prompt and the answer format. Training, evaluation and inference all import it.

## How to run (on the GPU machine)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/01_download_data.py                 # internet, about 200 small API calls
python scripts/02_build_dataset.py --tokenizer Qwen/Qwen2.5-7B-Instruct

python scripts/03_train.py --limit 200 --epochs 1  # smoke test first
python scripts/03_train.py                         # full run

python scripts/05_evaluate.py --name finetuned
python scripts/05_evaluate.py --name zeroshot --adapter none
python scripts/05_evaluate.py --name fewshot3 --adapter none --few-shot 3

python scripts/04_infer.py                         # glosses the non-Quranic samples

python scripts/06_translate.py
python scripts/07_bias_audit.py

# web interface (Flask API + React/Tailwind)
cd web/frontend && npm install && npm run build && cd ../..
python web/server.py
```

Then open <http://127.0.0.1:5000>.

Steps 1 and 2 need no GPU and can be run on any machine. `07_bias_audit.py --no-llm` also runs without one.

As of 2026-11-30, steps 1 and 2 have been run, `outputs/adapter` holds the 200-example smoke adapter, and `outputs/adapter_fast` holds the 2000-example reduced run. For a time-bounded run instead of the full 3 epochs:

```bash
python scripts/03_train.py --limit 2000 --epochs 1 --dev-limit 200 --output outputs/adapter_fast
python scripts/05_evaluate.py --name fast --adapter outputs/adapter_fast --limit 300
```

If the numbers are close but you want more, continue on the next 2000 examples without repeating the first stage:

```bash
python scripts/03_train.py --offset 2000 --limit 2000 --epochs 1 \
    --resume-from outputs/adapter_fast --lr 1e-4 --dev-limit 200 \
    --output outputs/adapter_fast
```

Re-running `03_train.py` without `--limit` still does the full run and overwrites `outputs/adapter`.

### First-run checklist

1. After step 2, open `data/processed/build_report.json`. `skipped_verses` lists verses where the morphology file and quran.com disagree on the word count; these are left out. A handful is expected. Hundreds means something is wrong.
2. Check `train_token_lengths` in the same report. Measured values are median 672, p95 888, p99 964, max 1367 tokens, so the smoke run with `--max-length 1536` dropped nothing; the script default is 2560. These lengths were measured with the Qwen2.5 tokenizer named in the build command, so recheck them if the dataset is rebuilt with Qwen3.5.
3. Read ten lines of `train.jsonl` by eye. Check that `gloss` and `seg` have the same number of `-` separated parts and that `lit` looks sensible.
4. If training runs out of memory: `--batch-size 2 --grad-accum 8`.

Training time scales almost linearly with example-passes: the smoke test was about 12.6 min for 200 examples end to end (roughly 2.8 s/example). Approximate costs on this card: 1000 examples/1 epoch ~1 h, 2000/1 ~1.7 h, 3000/1 ~2.4 h, full 9131/3 ~20–30 h. `--max-length 1536` dropped no examples in the smoke run; lowering `--dev-limit` to 200 saves about 1–2 min per evaluation.

## Evaluation

`05_evaluate.py` reports, per input variant and overall:

- `parsed`: share of words for which the model produced a line at all
- exact match for each field: `seg`, `root`, `lemma`, `pos`, `gloss`, `lit`, `ctx`
- `seg_bare`, `lemma_bare`: the same, ignoring vowels
- `gloss_morpheme`: position-wise morpheme accuracy of the gloss line, the main GlossLM metric
- `gloss_stem`: accuracy on the lexical part of the gloss only
- `ctx_chrf`: chrF between predicted and gold contextual glosses

Baselines are the same base model with no adapter, zero-shot and with three in-context examples. The gap between them and the fine-tuned model is the measured contribution of fine-tuning.

Results, all overall on the same 300-example / 2001-word subset:

| Metric | Fine-tuned (`fast`) | Zero-shot | 3-shot (`fewshot3`) |
|---|---:|---:|---:|
| parsed | 100.0% | 99.2% | 99.7% |
| seg | 58.97% | 10.39% | 29.24% |
| seg_bare | 93.50% | 34.48% | 64.57% |
| root | 96.45% | 18.79% | 58.67% |
| lemma | 79.61% | 13.34% | 39.68% |
| lemma_bare | 93.40% | 55.42% | 75.51% |
| pos | 91.15% | 1.00% | 55.32% |
| gloss | 72.81% | 10.19% | 20.09% |
| gloss_morpheme | 82.74% | 9.57% | 35.99% |
| gloss_stem | 82.07% | 34.37% | 46.30% |
| lit | 82.86% | 25.19% | 45.78% |
| ctx | 55.32% | 27.14% | 32.98% |
| ctx_chrf | 64.32 | 42.71 | 45.28 |

Fine-tuning beats both baselines on every field. Against 3-shot, the largest gaps are morpheme-level glossing (+46.8 pts), root (+37.8), POS (+35.8) and `ctx_chrf` (+19.0). Vowel restoration is still the weak point: exact `seg` is 59.0% but `seg_bare` is 93.5%. All three models do better on Uthmani input than on bare input.

## Stage 2: bias audit

**`06_translate.py`** translates each contested verse twice with the untuned base model: once directly, once from the gloss with instructions to keep core meanings, not to resolve ambiguity with commentary, and to bracket added words. The gloss handed to the translator leaves out `ctx` on purpose, because `ctx` already contains one tradition's choice. By default the gloss is the gold one from the corpus; `--gloss-source model` uses the fine-tuned glosser's output instead.

The first full run is done (2026-12-01): 18 rows in `outputs/translations.jsonl`, using the gold gloss and the untuned base translator. The direct outputs are fluent and close to published-style translations; the constrained outputs track the gloss more closely and are often more literal or ungrammatical. The bracket rule is not followed reliably: the 18 constrained verses contain only 8 bracketed spans in total (the direct ones contain 3), so the audit must measure actual bracket use rather than assume the instruction worked.

**`07_bias_audit.py`** then treats the two LLM outputs and the six published translations alike. For each of the 19 contested words in each translation:

1. The base model, acting as judge, quotes the English phrase that renders the word and labels it literal, interpretive or omitted.
2. The quoted phrase is matched against the hand-written readings in `contested_terms.json` (for example for istawā: rose, settled, established, took control).
3. The share of bracketed text in the verse is measured, as a cheap count of translator insertions.

The report (`outputs/audit/report.md`) has one table per translation (how often it is literal, how often it takes a core or non-core reading, how much it inserts) and one table per term showing every translator's rendering side by side. The claim the project can test is whether `llm_constrained` is literal more often than `llm_direct`.

One word worth showing by hand: in 5:6 the corpus tags أَرْجُلَكُمْ ("your feet") as accusative. That case ending is what decides washing versus wiping the feet, a real Sunni and Shia difference, and it is visible in the gloss and invisible in any fluent translation. It is not in the term list because the difference is syntactic and no keyword can detect it.

## Known limitations

- **Memorisation.** The base model has seen the Quran and its translations in pretraining. Scores on held-out surahs overstate how well it glosses text it has never seen. The surah split reduces but does not remove this.
- **No gold data outside the Quran.** The Hadith, maxim and poetry samples can only be inspected by eye. To report a number, hand-annotate some of them in the same JSON format; `05_evaluate.py --data <file>` will score any file whose rows have `messages`, `gold` and `variant`.
- **The `ctx` gold comes from one word-by-word translation**, so it carries that translator's choices. The model learns that tradition's contextual reading. This is why the audit works from `lit` and the alternates and not from `ctx`.
- **The judge is the same base model** that produced the LLM translations, and it has its own leanings. The keyword matching is a second, independent check but it is crude. Report both and read a sample by hand.
- **The contested-term readings were written by hand for this project** and have not been reviewed by a specialist. Treat them as a starting list.
- **19 terms is a demonstration**, not a statistical result. State it that way.
- **Words with two stems** (563, such as مِمَّا) take their root, lemma and `lit` from the first stem that has a root.
- **Reading tradition.** The corpus follows the Hafs reading. Other canonical readings differ in some vowels and therefore in some glosses.

## Remaining work (time-boxed, revised 2026-11-26)

The original week-long plan assumed a 2026-11-21 deadline, which has passed. The full 3-epoch run is optional; the reduced path below targets about 4–6 hours of GPU time instead of a day or more. "Similar results" is a hypothesis until the quick evaluation in step 2 is run — the numbers must decide whether more training is worth it.

| Priority | Work | Rough effort |
|---|---|---|
| 1 | **Done (2026-11-26).** Trained on 2000 examples for 1 epoch with batch 1/grad-accum 8 in 80 min; train loss 0.118, eval loss 0.074. Saved to `outputs/adapter_fast`. This needed `triton-windows` + `flash-linear-attention` in the venv; without them Qwen3.5 silently falls back to very slow reference kernels. | done |
| 2 | Fine-tuned quick eval on 300 examples **done**: parsed 100%, root 96.5%, gloss_morpheme 82.7%, ctx_chrf 64.3; `seg_bare` 93.5% versus `seg` 59.0%. Zero-shot done (2026-11-30): parsed 99.2%, root 18.8%, gloss_morpheme 9.6%, ctx_chrf 42.7. 3-shot done (2026-12-01): parsed 99.7%, root 58.7%, gloss_morpheme 36.0%, ctx_chrf 45.3. Fine-tuning clearly beats both baselines. | done |
| 3 | Only if step 2 says it is worth it: continue with `--offset 2000 --resume-from outputs/adapter_fast --lr 1e-4 --limit 2000 --epochs 1` on fresh examples, then re-evaluate. Cheaper than restarting a 3-epoch run. | 0–1.7 h GPU |
| 4 | Full test-set metrics once the stopping point is chosen. | ~0.5 h |
| 5 | `04_infer.py` on all 12 OOD samples, inspect by eye, optionally hand-annotate a few so there is a number outside the Quran. | 0.5 day |
| 6 | `06_translate.py` **done** (2026-12-01): 18 contested verses in `outputs/translations.jsonl`. Next, run `07_bias_audit.py` **without** `--no-llm` so the LLM translations and judge are included; read a sample of judgements by hand. | translation done; audit pending |
| 7 | Write-up: results, limitations, licensing/attribution, and the explicit statement that 19 terms is a demonstration, not a statistical result. | 1 day |

## Change log

- 2026-11-14: Initial implementation of both stages written. Nothing executed.
- 2026-11-18: Ran steps 1 and 2 locally. All 6236 verses aligned with zero skips; build_report.json written. Pure-Python stages (gloss/, schema/, bias audit) exercise-tested.
- 2026-11-26: Status updated against the files on disk. Data pipeline and pure-Python stages are done; only the 200-example training smoke test, one inference sample and a keyword-only (`--no-llm`) audit exist. Full training, evaluation, OOD glossing, LLM translation/audit and write-up remain.
- 2026-11-26: Added `--offset` and `--resume-from` to `scripts/03_train.py` for staged, time-boxed training. Revised the plan around a 2000-example/1-epoch first stage with evaluation-based stopping instead of the full 3-epoch run.
- 2026-11-26: Set up `.venv` with CUDA torch 2.9.0+cu126, transformers 5.24.1, peft 0.22.0, triton-windows and flash-linear-attention. Ran the 2000-example/1-epoch stage in 80 min (train loss 0.118, eval loss 0.074) and saved `outputs/adapter_fast`.
- 2026-11-26: Quick fine-tuned evaluation on 300 test examples done (`outputs/eval/fast`): parsed 100%, root 96.5%, gloss_morpheme 82.7%, ctx_chrf 64.3. Baselines on the same subset started.
- 2026-11-30: Zero-shot baseline finished (`outputs/eval/zeroshot`): parsed 99.2%, root 18.8%, gloss_morpheme 9.6%, ctx_chrf 42.7. Fine-tuning beats it on every metric.
- 2026-11-30: The 3-shot baseline died at 68/75 batches when its background shell was torn down. Relaunched as a detached process writing to `outputs/eval/fewshot3_restart.err.log`; results were still pending at that point.
- 2026-12-01: Died again at 74/75 after a harness server restart. Added per-batch checkpointing and `--resume` to `scripts/05_evaluate.py` (via `on_batch` in `gloss/modeling.py`) and relaunched under a Windows scheduled task so restarts no longer lose progress.
- 2026-12-01: 3-shot baseline finished (`outputs/eval/fewshot3`): parsed 99.7%, root 58.7%, gloss_morpheme 36.0%, ctx_chrf 45.3. Fine-tuning beats zero-shot and 3-shot on every metric; the baseline comparison step is complete.
- 2026-12-01: Ran Stage 2 translation on the 18 contested verses with the gold gloss (`outputs/translations.jsonl`). Direct and constrained outputs differ substantially, but constrained bracket use is sparse (8 bracketed spans total), so the audit must measure actual bracket use rather than assume the instruction was followed.
- 2026-12-01: Added the local web interface (`web/server.py`, React + Tailwind frontend). It glosses with `outputs/adapter_fast`, translates with the adapter disabled, and exposes clickable word roots and senses. Tested end to end on 1:1.
- 2026-12-01: Redesigned the web UI after a deslop audit. Removed the dark glass panels, gradient and grid backgrounds, glowing status dot, all-caps tracked labels, pill controls and nested rounded cards. The interface is now a flat paper reading surface with structural rules, sentence-case labels and one accent used for the primary action and the selected word.
