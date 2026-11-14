# PROGRESS

Project: Mitigating Ideological Bias in Religious Text Translation via Fine-Grained Arabic-to-English Interlinear Glossing and LLM Alignment (23K0703, 23K0691).

Last updated: 2026-11-14. Deadline: about 2026-11-21.

## Status

| Part | State |
|---|---|
| Data download script | Written, not run |
| Dataset builder (ETL) | Written, not run |
| QLoRA training script | Written, not run |
| Inference script | Written, not run |
| Evaluation and baselines | Written, not run |
| Stage 2: constrained translation | Written, not run |
| Stage 2: bias audit | Written, not run |

**None of the project code has been executed.** It was written on a machine that cannot run the models, on the instruction to write only. Expect ordinary first-run bugs (a wrong argument name, a library version difference). Nothing here has produced a result yet, so there are no numbers to report.

What *was* checked while writing, by looking at the live sources:

- The morphology file was downloaded once and inspected: 130,030 segment lines, 77,429 words, the exact tag inventory, and the fact that 563 words contain two stems. The parser and the gloss rules were written against that real inventory.
- The quran.com API response shape (field names, the `end` marker word, pagination) was read from a live response for chapter 1.
- The tanzil.net translation format (`sura|aya|text`) was read from the live `en.sahih` file. The other five translation ids are well-known but were not individually fetched.
- All 19 contested-term locations and roots were looked up in the morphology file and match.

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

`Qwen/Qwen2.5-7B-Instruct`, LoRA rank 16 on all attention and MLP projections, 4-bit base (QLoRA), loss on the answer only. Chosen because it fits a 24 GB card with room for long sequences. `--no-4bit` loads the base in bf16 instead, which should also fit but leaves less headroom. Any chat model on Hugging Face can be substituted with `--model`.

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
```

Steps 1 and 2 need no GPU and can be run on any machine. `07_bias_audit.py --no-llm` also runs without one.

### First-run checklist

1. After step 2, open `data/processed/build_report.json`. `skipped_verses` lists verses where the morphology file and quran.com disagree on the word count; these are left out. A handful is expected. Hundreds means something is wrong.
2. Check `train_token_lengths` in the same report. `03_train.py` drops any example longer than `--max-length` (default 2560 tokens) and prints how many. If `p99` is above 2560, lower `CHUNK_SIZE` or `CONTEXT_PAD` in `gloss/paths.py` and rebuild. The 2560 default is an estimate; vocalised Arabic tokenises badly and the real lengths are unknown until this step runs.
3. Read ten lines of `train.jsonl` by eye. Check that `gloss` and `seg` have the same number of `-` separated parts and that `lit` looks sensible.
4. If training runs out of memory: `--batch-size 2 --grad-accum 8`.

Training time is not known. A rough guess for about 10,000 examples and 3 epochs on a 24 GB card is several hours. Run the 200-example smoke test and extrapolate from its speed before committing to the full run.

## Evaluation

`05_evaluate.py` reports, per input variant and overall:

- `parsed`: share of words for which the model produced a line at all
- exact match for each field: `seg`, `root`, `lemma`, `pos`, `gloss`, `lit`, `ctx`
- `seg_bare`, `lemma_bare`: the same, ignoring vowels
- `gloss_morpheme`: position-wise morpheme accuracy of the gloss line, the main GlossLM metric
- `gloss_stem`: accuracy on the lexical part of the gloss only
- `ctx_chrf`: chrF between predicted and gold contextual glosses

Baselines are the same base model with no adapter, zero-shot and with three in-context examples. The gap between them and the fine-tuned model is the measured contribution of fine-tuning.

## Stage 2: bias audit

**`06_translate.py`** translates each contested verse twice with the untuned base model: once directly, once from the gloss with instructions to keep core meanings, not to resolve ambiguity with commentary, and to bracket added words. The gloss handed to the translator leaves out `ctx` on purpose, because `ctx` already contains one tradition's choice. By default the gloss is the gold one from the corpus; `--gloss-source model` uses the fine-tuned glosser's output instead.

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

## Suggested plan for the week

| Day | Work |
|---|---|
| 1 | Install, run steps 1 and 2, go through the first-run checklist, fix what breaks |
| 2 | Smoke-test training, then start the full run |
| 3 | Evaluate the fine-tuned model and both baselines |
| 4 | Gloss the non-Quranic samples, hand-check them, optionally annotate a few as gold |
| 5 | Run translation and audit, read the report critically |
| 6 | Write up results and limitations |
| 7 | Buffer |

## Change log

- 2026-11-14: Initial implementation of both stages written. Nothing executed.
