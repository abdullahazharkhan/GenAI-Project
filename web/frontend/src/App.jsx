import { useRef, useState } from "react";

const SAMPLES = [
  {
    label: "Basmala",
    text: "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ",
  },
  {
    label: "2:30 successor",
    text: "إِنِّي جَاعِلٌ فِي الْأَرْضِ خَلِيفَةً",
  },
  {
    label: "68:42 leg",
    text: "يَوْمَ يُكْشَفُ عَن سَاقٍ",
  },
  {
    label: "55:1-2 Quran",
    text: "الرَّحْمَٰنُ عَلَّمَ الْقُرْآنَ",
  },
  {
    label: "94:6 ease",
    text: "إِنَّ مَعَ الْعُسْرِ يُسْرًا",
  },
  {
    label: "Hadith purity",
    text: "الطُّهُورُ شَطْرُ الْإِيمَانِ",
  },
];

function Spinner() {
  return (
    <svg className="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="2" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
    </svg>
  );
}

function DetailField({ label, children, mono = false }) {
  return (
    <div className="grid grid-cols-[5.5rem_1fr] gap-3 border-b border-rule py-2.5 last:border-b-0">
      <dt className="text-xs font-medium text-muted">{label}</dt>
      <dd className={`min-w-0 text-sm leading-6 text-ink ${mono ? "font-mono text-[12px]" : ""}`}>
        {children || <span className="text-muted">Not listed</span>}
      </dd>
    </div>
  );
}

function WordDetail({ word }) {
  if (!word) {
    return (
      <aside className="border-t border-rule py-6 lg:border-l lg:border-t-0 lg:pl-8">
        <h2 className="text-sm font-semibold text-ink">Word detail</h2>
        <p className="mt-3 text-sm leading-6 text-muted">
          Select a word from the passage to see its root, lemma, and attested senses.
        </p>
      </aside>
    );
  }

  const matchLabels = { lemma: "Matched by lemma", root: "Matched by root" };

  return (
    <aside className="border-t border-rule py-6 lg:sticky lg:top-6 lg:self-start lg:border-l lg:border-t-0 lg:pl-8">
      <div className="flex items-baseline justify-between gap-4">
        <h2 className="text-sm font-semibold text-ink">Word detail</h2>
        <span className="text-xs text-muted">Word {word.i}</span>
      </div>

      <p className="font-arabic mt-4 text-4xl leading-tight text-ink" dir="rtl" lang="ar">
        {word.ar}
      </p>

      <div className="mt-5 border-t border-rule pt-4">
        <p className="text-xs font-medium text-muted">Root</p>
        <p className="font-arabic mt-1 text-3xl leading-tight text-ink" dir="rtl" lang="ar">
          {word.root || "Not listed"}
        </p>
      </div>

      <dl className="mt-4 border-t border-rule">
        <DetailField label="Lemma">
          <span className="font-arabic text-lg" dir="rtl" lang="ar">
            {word.lemma || "Not listed"}
          </span>
        </DetailField>
        <DetailField label="Part of speech" mono>
          {word.pos}
        </DetailField>
        <DetailField label="Gloss" mono>
          {word.gloss}
        </DetailField>
        <DetailField label="Literal">{word.lit}</DetailField>
        <DetailField label="In context">{word.ctx}</DetailField>
      </dl>

      <div className="mt-4 border-t border-rule pt-4">
        <p className="text-xs font-medium text-muted">Other senses</p>
        {word.alts?.length ? (
          <ul className="mt-2 space-y-1 text-sm leading-6 text-ink">
            {word.alts.map((sense) => (
              <li key={sense}>{sense}</li>
            ))}
          </ul>
        ) : (
          <p className="mt-2 text-sm text-muted">None listed.</p>
        )}
      </div>

      {word.alts_level && (
        <p className="mt-4 text-xs text-muted">
          {matchLabels[word.alts_level] || `Sense match: ${word.alts_level}`}
        </p>
      )}
    </aside>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const textareaRef = useRef(null);

  async function translate() {
    const value = text.trim();
    if (!value || loading) return;

    setLoading(true);
    setError("");

    try {
      const response = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: value }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.error || `Request failed (${response.status})`);
      }
      setResult(payload);
      setSelected(payload.words?.[0] ?? null);
    } catch (err) {
      setResult(null);
      setSelected(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  function clearAll() {
    setText("");
    setResult(null);
    setSelected(null);
    setError("");
    textareaRef.current?.focus();
  }

  function loadSample(sample) {
    setText(sample.text);
    setResult(null);
    setSelected(null);
    setError("");
    textareaRef.current?.focus();
  }

  function handleKeyDown(event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      translate();
    }
  }

  return (
    <div className="min-h-screen bg-paper text-ink">
      <main className="mx-auto max-w-5xl px-5 py-8 sm:px-8 lg:py-12">
        <header className="border-b border-rule pb-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h1 className="font-serif text-3xl tracking-tight text-ink sm:text-4xl">
                Arabic interlinear
              </h1>
              <p className="mt-2 max-w-2xl text-sm leading-6 text-muted">
                Enter a passage to read a fluent translation, a gloss-constrained translation,
                and the root of every word.
              </p>
            </div>
            <p className="text-xs leading-5 text-muted sm:text-right">
              Gloss model
              <br />
              Qwen3.5-9B + adapter_fast
            </p>
          </div>
        </header>

        <section className="py-6" aria-labelledby="passage-heading" aria-busy={loading}>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              translate();
            }}
          >
            <div className="flex items-baseline justify-between gap-4">
              <h2 id="passage-heading" className="text-sm font-semibold text-ink">
                Passage
              </h2>
              <span className="text-xs text-muted">Ctrl + Enter</span>
            </div>

            <textarea
              id="arabic"
              ref={textareaRef}
              value={text}
              onChange={(event) => setText(event.target.value)}
              onKeyDown={handleKeyDown}
              dir="rtl"
              lang="ar"
              rows={5}
              required
              spellCheck={false}
              aria-describedby="passage-note"
              placeholder="اكتب أو الصق نصًا عربيًا هنا…"
              className="font-arabic mt-3 min-h-36 w-full resize-y rounded-sm border border-rule bg-field px-4 py-3 text-2xl leading-loose text-ink outline-none transition-colors placeholder:text-muted/60 focus:border-accent focus:ring-1 focus:ring-accent"
            />

            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2">
              <button
                type="submit"
                disabled={loading || !text.trim()}
                className="inline-flex items-center gap-2 rounded-sm bg-accent px-4 py-2 text-sm font-medium text-paper transition-colors hover:bg-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading && <Spinner />}
                {loading ? "Analysing passage" : "Translate"}
              </button>

              <button
                type="button"
                onClick={clearAll}
                className="text-sm text-muted underline decoration-rule underline-offset-4 transition-colors hover:text-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
              >
                Clear
              </button>

              <span role="status" aria-live="polite" className="sr-only">
                {loading ? "Analysing passage." : ""}
              </span>
            </div>
          </form>

          <p id="passage-note" className="mt-3 text-xs leading-5 text-muted">
            The model loads once at startup. Longer passages take longer.
          </p>

          <div className="mt-4 border-t border-rule pt-3">
            <div className="flex flex-wrap items-baseline gap-x-4 gap-y-2">
              <span className="text-xs font-medium text-muted">Samples</span>
              {SAMPLES.map((sample) => (
                <button
                  key={sample.label}
                  type="button"
                  onClick={() => loadSample(sample)}
                  className="text-sm text-muted underline decoration-rule underline-offset-4 transition-colors hover:text-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </div>
        </section>

        {error && (
          <div
            role="alert"
            className="mb-6 border border-warm/30 bg-warm/5 px-4 py-3 text-sm leading-6 text-warm"
          >
            {error}
          </div>
        )}

        {result && (
          <div className="grid gap-0 border-t border-rule lg:grid-cols-[minmax(0,1fr)_19rem]">
            <div className="py-6 lg:pr-8">
              <div className="grid gap-6 md:grid-cols-2">
                <article>
                  <h2 className="text-sm font-semibold text-ink">Direct translation</h2>
                  <p className="mt-1 text-xs text-muted">Arabic only.</p>
                  <p className="mt-3 font-serif text-lg leading-8 text-ink">
                    {result.direct || "No output."}
                  </p>
                </article>

                <article>
                  <h2 className="text-sm font-semibold text-ink">
                    Gloss-constrained translation
                  </h2>
                  <p className="mt-1 text-xs text-muted">Arabic plus the interlinear gloss.</p>
                  <p className="mt-3 font-serif text-lg leading-8 text-ink">
                    {result.constrained || "No output."}
                  </p>
                </article>
              </div>

              <div className="mt-8 border-t border-rule pt-6">
                <div className="flex items-baseline justify-between gap-4">
                  <h2 className="text-sm font-semibold text-ink">Words</h2>
                  <span className="text-xs text-muted">{result.words.length} words</span>
                </div>
                <p className="mt-1 text-sm text-muted">
                  Select a word to inspect its root and senses.
                </p>

                <div className="mt-4 flex flex-wrap gap-x-3 gap-y-2">
                  {result.words.map((word) => {
                    const active = selected?.i === word.i;
                    return (
                      <button
                        key={word.i}
                        type="button"
                        onClick={() => setSelected(word)}
                        aria-pressed={active}
                        aria-label={`Word ${word.i}: ${word.ar}`}
                        className={`border-b-2 px-1 pb-1 text-left transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                          active
                            ? "border-accent bg-accent-soft text-ink"
                            : "border-transparent text-ink/80 hover:border-rule hover:text-ink"
                        }`}
                      >
                        <span className="font-arabic text-2xl leading-none" dir="rtl" lang="ar">
                          {word.ar}
                        </span>
                        <span className="ml-1.5 align-super text-[10px] text-muted">
                          {word.i}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <WordDetail word={selected} />
          </div>
        )}

        <footer className="border-t border-rule py-5 text-xs leading-5 text-muted">
          Model output is a reading aid. Verify the root and attested senses before relying on it.
        </footer>
      </main>
    </div>
  );
}
