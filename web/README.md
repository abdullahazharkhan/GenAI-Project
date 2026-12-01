# Web interface

Flask API plus a React + Tailwind frontend for Arabic translation with clickable word roots.

## Build the frontend

```powershell
cd web\frontend
npm install
npm run build
```

## Run

```powershell
.venv\Scripts\python.exe web\server.py
```

Open <http://127.0.0.1:5000>.

The server loads `models/qwen3.5-9b` and the `outputs/adapter_fast` adapter at startup. The adapter is used for glossing; translation runs with the adapter disabled so it stays the untuned base translator.

## Development

Run the API:

```powershell
.venv\Scripts\python.exe web\server.py
```

Run Vite with a proxy to the API:

```powershell
cd web\frontend
npm run dev
```

Open <http://127.0.0.1:5173>.

## API

`POST /api/translate`

```json
{"text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ"}
```

Returns `direct`, `constrained`, and one `words` object per input word with `ar`, `root`, `lemma`, `pos`, `gloss`, `lit`, `ctx`, `alts`, and `alts_level`.
