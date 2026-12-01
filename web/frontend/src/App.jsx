import { useRef, useState } from "react";

const SAMPLE = "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ";

function Spinner() {
  return (
    <svg className="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-90" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
    </svg>
  );
}

function TranslationCard({ label, text, tone }) {
  const tones = {
    sky: {
      box: "border-sky-300/15 bg-sky-300/[0.04]",
      dot: "bg-sky-300",
      label: "text-sky-200/80",
    },
    amber: {
      box: "border-amber-300/20 bg-amber-300/[0.05]",
      dot: "bg-amber-300",
      label: "text-amber-200/80",
    },
  };
  const t = tones[tone];

  return (
    <article className={`rounded-3xl border p-5 shadow-xl shadow-black/10 ${t.box}`}>
      <div className="flex items-center justify-between gap-3">
        <h2 className={`text-[11px] font-semibold uppercase tracking-[0.22em] ${t.label}`}>
          {label}
        </h2>
        <span className={`h-1.5 w-1.5 rounded-full ${t.dot}`} />
      </div>
      <p className="mt-3 text-[15px] leading-7 text-slate-200">
        {text || <span className="text-slate-500">No output.</span>}
      </p>
    </article>
  );
}

function DetailField({ label, children, mono = false }) {
  return (
    <div className="grid grid-cols-[6.5rem_1fr] gap-3 border-t border-white/5 pt-3 first:border-0 first:pt-0">
      <dt className="text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-500">
        {label}
      </dt>
      <dd className={`min-w-0 text-sm text-slate-200 ${mono ? "font-mono text-[12px]" : ""}`}>
        {children || <span className="text-slate-600">—</span>}
      </dd>
    </div>
  );
}

function WordDetail({ word }) {
  if (!word) {
    return (
      <aside className="rounded-3xl border border-dashed border-white/10 bg-white/[0.02] p-6 text-sm text-slate-500 lg:sticky lg:top-6">
        Click a word to see its root, lemma and gloss.
      </aside>
    );
  }

  return (
    <aside className="rounded-3xl border border-white/10 bg-white/[0.04] p-5 shadow-2xl shadow-black/20 lg:sticky lg:top-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.22em] text-slate-500">
            Selected word
          </p>
          <p className="arabic mt-1 text-4xl text-slate-50" dir="rtl" lang="ar">
            {word.ar}
          </p>
        </div>
        <span className="rounded-full border border-white/10 px-2.5 py-1 text-[11px] text-slate-400">
          #{word.i}
        </span>
      </div>

      <div className="mt-5 rounded-2xl border border-amber-300/20 bg-amber-300/[0.06] p-4">
        <p className="text-[10px] font-semibold uppercase tracking-[0.24em] text-amber-300/70">
          Root
        </p>
        <p className="arabic mt-1 text-3xl text-amber-200" dir="rtl" lang="ar">
          {word.root || "—"}
        </p>
      </div>

      <dl className="mt-5 space-y-3">
        <DetailField label="Lemma">
          <span className="arabic text-lg" dir="rtl" lang="ar">
            {word.lemma || "—"}
          </span>
        </DetailField>
        <DetailField label="POS" mono>
          {word.pos || "—"}
        </DetailField>
        <DetailField label="Gloss" mono>
          {word.gloss || "—"}
        </DetailField>
        <DetailField label="Literal">{word.lit || "—"}</DetailField>
        <DetailField label="In context">{word.ctx || "—"}</DetailField>
        <DetailField label="Other senses">
          {word.alts?.length ? (
            <span className="flex flex-wrap gap-1.5">
              {word.alts.map((sense) => (
                <span
                  key={sense}
                  className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[11px] text-slate-300"
                >
                  {sense}
                </span>
              ))}
            </span>
          ) : (
            "—"
          )}
        </DetailField>
      </dl>

      {word.alts_level && (
        <p className="mt-4 border-t border-white/5 pt-3 text-[10px] uppercase tracking-[0.16em] text-slate-600">
          sense match: {word.alts_level}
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

  function handleKeyDown(event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      translate();
    }
  }

  return (
    <div className="min-h-screen overflow-hidden bg-[#070b16] text-slate-100">
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(circle_at_20%_0%,rgba(56,189,248,0.12),transparent_32%),radial-gradient(circle_at_80%_10%,rgba(251,191,36,0.10),transparent_30%)]" />
      <div className="pointer-events-none fixed inset-0 opacity-[0.18] [background-image:linear-gradient(rgba(255,255,255,0.04)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.04)_1px,transparent_1px)] [background-size:48px_48px]" />

      <main className="relative mx-auto max-w-6xl px-4 py-10 sm:px-6 lg:py-14">
        <header className="max-w-3xl">
          <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.04] px-3 py-1.5 text-[11px] font-medium tracking-wide text-slate-300">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_12px_rgba(52,211,153,0.8)]" />
            Qwen3.5-9B · interlinear gloss
          </div>
          <h1 className="mt-5 text-4xl font-semibold tracking-[-0.04em] text-slate-50 sm:text-5xl">
            Arabic, word by word.
          </h1>
          <p className="mt-4 max-w-2xl text-[15px] leading-7 text-slate-400">
            Paste a passage to get a fluent translation and a gloss-constrained one. Every word is
            analysed; click it to see its root, lemma, grammar and attested senses.
          </p>
        </header>

        <section className="mt-8 rounded-3xl border border-white/10 bg-white/[0.04] p-4 shadow-2xl shadow-black/20 backdrop-blur sm:p-5">
          <div className="flex items-center justify-between gap-3">
            <label htmlFor="arabic" className="text-[11px] font-semibold uppercase tracking-[0.22em] text-slate-400">
              Arabic passage
            </label>
            <span className="text-[11px] text-slate-600">Ctrl + Enter to translate</span>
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
            spellCheck={false}
            placeholder="اكتب أو الصق نصًا عربيًا هنا…"
            className="arabic mt-3 w-full resize-y rounded-2xl border border-white/10 bg-[#050814]/80 p-4 text-2xl leading-loose text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-amber-300/40 focus:ring-2 focus:ring-amber-300/10"
          />

          <div className="mt-4 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={translate}
              disabled={loading || !text.trim()}
              className="inline-flex items-center gap-2 rounded-xl bg-amber-300 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-amber-200 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {loading ? <Spinner /> : (
                <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path d="M5 12h14M13 6l6 6-6 6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              )}
              {loading ? "Analysing…" : "Translate"}
            </button>

            <button
              type="button"
              onClick={() => setText(SAMPLE)}
              className="rounded-xl border border-white/10 px-3.5 py-2.5 text-sm text-slate-300 transition hover:border-white/20 hover:bg-white/[0.04]"
            >
              Try a sample
            </button>

            <button
              type="button"
              onClick={clearAll}
              className="rounded-xl px-3.5 py-2.5 text-sm text-slate-500 transition hover:text-slate-300"
            >
              Clear
            </button>

            {loading && (
              <span className="ml-auto text-[11px] text-slate-500">
                First run loads the model; later requests are faster.
              </span>
            )}
          </div>
        </section>

        {error && (
          <div className="mt-4 rounded-2xl border border-rose-400/25 bg-rose-400/[0.08] px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        {result && (
          <section className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
            <div className="space-y-6">
              <div className="grid gap-4 md:grid-cols-2">
                <TranslationCard label="Direct translation" text={result.direct} tone="sky" />
                <TranslationCard label="Gloss-constrained" text={result.constrained} tone="amber" />
              </div>

              <div className="rounded-3xl border border-white/10 bg-white/[0.04] p-5 shadow-xl shadow-black/10">
                <div className="flex items-baseline justify-between gap-3">
                  <h2 className="text-[11px] font-semibold uppercase tracking-[0.22em] text-slate-400">
                    Word analysis
                  </h2>
                  <span className="text-[11px] text-slate-600">{result.words.length} words</span>
                </div>
                <p className="mt-2 text-sm text-slate-500">
                  Click any word to inspect its root and senses.
                </p>

                <div className="mt-4 flex flex-wrap gap-2">
                  {result.words.map((word) => {
                    const active = selected?.i === word.i;
                    return (
                      <button
                        key={word.i}
                        type="button"
                        onClick={() => setSelected(word)}
                        dir="rtl"
                        lang="ar"
                        className={`group inline-flex items-center gap-2 rounded-2xl border px-3 py-2 transition ${
                          active
                            ? "border-amber-300/50 bg-amber-300/10 text-amber-100"
                            : "border-white/10 bg-[#050814]/60 text-slate-200 hover:border-white/20 hover:bg-white/[0.04]"
                        }`}
                      >
                        <span className="arabic text-xl leading-none">{word.ar}</span>
                        <span className={`text-[10px] ${active ? "text-amber-300/70" : "text-slate-600"}`}>
                          {word.i}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <WordDetail word={selected} />
          </section>
        )}

        <footer className="mt-10 border-t border-white/5 pt-5 text-[11px] leading-5 text-slate-600">
          Glosses and translations are model-generated. Check the root, literal meaning and
          alternates before relying on a reading.
        </footer>
      </main>
    </div>
  );
}
