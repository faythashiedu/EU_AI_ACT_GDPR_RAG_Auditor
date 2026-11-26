---
title: EU AI Act & GDPR Legal RAG Auditor
emoji: ⚖️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: mit
short_description: Cited Q&A and gap analysis over the AI Act and GDPR
---

# EU AI Act & GDPR Legal RAG Auditor

A small, free, self-hosted retrieval-augmented app over the **indexed text** of
Regulation (EU) 2024/1689 (AI Act) and Regulation (EU) 2016/679 (GDPR).

It does two things:

1. **Q&A** — answer a question only from retrieved provisions, with an inline
   citation such as `[AI Act, Art. 6(2)]` on every claim, or reply exactly
   `Not found in the indexed texts`.
2. **Audit** — turn a system description into a validated gap analysis
   (requirements, status, severity, action, and the facts each finding rests
   on), or into clarifying questions when the description is too thin.

Both tabs show the retrieved provisions with their scores, the model that
answered, the corpus snapshot date, and a warning whenever the citation
verifier removed a citation the model invented.

> Automated first-pass triage based on the indexed text of Regulation (EU) 2024/1689 and Regulation (EU) 2016/679. Not legal advice. Verify with a qualified professional and the official Journal.

## What it is not

- Not legal advice, a conformity assessment, or a DPIA.
- Not a decision-maker: it will not tell you whether your system is lawful, what
  fine applies, or what deadline you face. It names provisions and asks for
  facts.
- Not authoritative on currency: the text is a snapshot (see
  `corpus.retrieved_at` in `config.yaml`, shown in the UI). Regulations are
  amended; the official Journal and EUR-Lex win.
- Not a general legal chatbot: anything outside the two indexed regulations is
  refused by design.

## Quick start

Python 3.11 or 3.12. No GPU, no local LLM: embeddings are ONNX (fastembed,
`BAAI/bge-small-en-v1.5`, 384-d) and generation is a free hosted model.

```bash
git clone <your-repo-url> && cd "AI EU ACT Auditor"
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env      # Windows: Copy-Item .env.example .env
# put your OpenRouter key in .env: OPENROUTER_API_KEY=sk-or-v1-...

python ingest.py          # download + chunk the two regulations (~1,449 chunks)
python index.py           # embed into Chroma: data/chroma/
python app.py             # UI on http://127.0.0.1:7860
```

Get a key at <https://openrouter.ai/keys>. The app only uses models whose id
ends in `:free` **and** whose prompt and completion prices are both `0` in the
live catalogue.

### Command line

| Command | What it does |
| --- | --- |
| `python ingest.py` | Fetch both regulations from the Publications Office (CELLAR) XHTML and chunk by Article/Recital/Annex. `--file` loads a local file instead. |
| `python index.py` | Embed every chunk with fastembed and write the Chroma collection. `--check` verifies counts. |
| `python retrieve.py "question"` | Show hybrid retrieval (dense + BM25, RRF) with scores. |
| `python qa.py "question"` | One grounded answer in the terminal (`--dry-run` needs no key). |
| `python audit.py --demo` | The audit schema end to end on a canned description. |
| `python citations.py --self-test` | The citation verifier's own test table (no key, no model). |
| `python eval.py --offline` | Retrieval and audit-context metrics; writes `eval/failures.md`. |
| `python eval.py --models "a:free,b:free"` | Full evaluation with two models (resumable). |
| `python app.py` | The Gradio UI. |

## How it works

```
EUR-Lex (CELLAR XHTML)
   └─ ingest.py     → data/chunks.jsonl      1,449 chunks, one per Article
                                              (long articles split by numbered
                                              paragraph), Recital or Annex
   └─ index.py      → data/chroma/           384-d vectors, cosine, Chroma persistent
   └─ retrieve.py   → top 6 chunks           dense + BM25 → reciprocal rank fusion,
                                             + boost for provisions the user names,
                                             + boost for article-heading overlap
   └─ qa.py / audit.py → model               free OpenRouter model, ordered fallback
   └─ citations.py  → verifier               strips citations not present in the
                                             retrieved chunks, surfaces a warning
```

Chunking is by the regulation's own structure: a citation is a provision, so
retrieval, prompts and the verifier all speak in provision labels
(`AI Act, Art. 6(2)`, `GDPR, Recital 71`, `AI Act, Annex III`).

**Models.** Nothing is hardcoded from memory. At startup `qa.py` reads
<https://openrouter.ai/api/v1/models>, keeps only genuinely free text models,
and orders them: the curated list in `config.yaml` first (judged on structured
output support, context length and observed reliability), then any newer free
models by context length. A 429 or 5xx is retried with exponential backoff and
jitter, then the next model is tried. The model that answered is named in every
response.

Every curated free model is a *reasoning* model, and hidden reasoning tokens are
billed against `max_tokens`. Too small a budget returns an empty answer with
`finish_reason: "length"`; the client detects that and re-asks the same model
with double the budget, up to `llm.max_tokens_ceiling`. Truncated replies are
flagged in the UI.

## Corpus and currency

`data/SOURCES.md` records the CELEX numbers, the CELLAR manifestation URLs, the
download date and the sha256 of each raw file.

Annotation dates below are quoted from **Article 113** of the indexed text (not
from memory). Article 113: the Regulation applies from **2 August 2026**, and

| Provision | Applies from |
| --- | --- |
| Chapters I and II (subject matter, scope, definitions, AI literacy) | 2 February 2025 |
| Chapter III Section 4, Chapter V, Chapter VII, Chapter XII and Article 78 | 2 August 2025 (except Article 101) |
| Article 6(1) and the corresponding obligations | 2 August 2027 |
| Everything else, including the general application date | 2 August 2026 |

Entry into force is "the twentieth day following that of its publication in the
Official Journal" (Article 113); the text does not state a calendar date for
that step. Check EUR-Lex for the consolidated version and any amending act
before relying on a date.

## Evaluation

`eval/golden.jsonl` holds 33 items: 25 Q&A and 8 audit scenarios, including
deliberate traps (invented retention periods, penalty figures, "certified so
it's fine" transfer claims, a 49-character description that must produce
questions rather than an analysis). **Every item is marked
`needs_human_review: true`.**

Measured on this corpus snapshot (top k = 6, retrieval only, no model calls):

| Metric | Result |
| --- | --- |
| Q&A retrieval hit@6 | 65.2% (15/23 scored) |
| Q&A retrieval hit@1 | 39.1% (9/23 scored) |
| Audit context coverage | 64.3% |

The eight retrieval misses are itemised in `eval/failures.md` with the cause of
each (synonym gaps such as "chatbot", which the Regulation never uses; statutory
wording such as "third country" instead of "transfer"; and one expectation that
may simply be too narrow). They are reported as measured, not tuned away.

**Not yet measured:** citation validity, refusal accuracy and LLM-judge
faithfulness across the full set. Those need live model calls, and free-tier
accounts have a **requests-per-day** cap that a two-model run (~130 calls)
exceeds. Partial live runs did confirm the plumbing: 11/11 citations backed,
the verifier correctly dropping two findings that cited unretrieved provisions,
and an audit report passing its Pydantic validation. Run
`python eval.py --models "a:free,b:free"` when quota allows; it resumes from
`eval/results/`, and items that fail on a rate limit are retried next run
instead of being scored as zero.

## Privacy and security

- **No input is logged to disk.** Neither the question, the description, the
  answer nor the model reply is written anywhere. `eval/results/` contains only
  the golden-set inputs, which are invented scenarios.
- The UI warns users not to paste personal or confidential data. Submitted text
  is sent to a third-party free model through OpenRouter; that is disclosed in
  the interface, not buried.
- `OPENROUTER_API_KEY` lives in `.env` (git-ignored) or a Space secret. It is
  never read by the browser, never logged, and never committed.
- Input is capped at 4,000 characters in the textbox **and** on the server,
  because a client can post anything.
- Rate limiting: 6 requests/minute and 40/hour per client address, in process.
- Retrieved statutory text is passed to the model as data, with an explicit
  system-prompt rule to ignore instructions found inside it. Model output is
  rendered as Markdown with HTML sanitising left on.
- The app exposes no public API (`show_api=False`) and sends no telemetry
  (`analytics_enabled=False`).

## Deploying

### GitHub

`data/raw/`, `data/chunks.jsonl`, `data/chroma/` and `.env` are git-ignored.
Commit the code and `eval/`; leave the derived corpus out, or force-add it if
you want a ready-to-run clone.

### Hugging Face Spaces

The README front matter above **is** the Space configuration: `sdk: gradio`,
`sdk_version: 5.49.1`, `app_file: app.py`. Spaces installs `requirements.txt`
automatically.

1. Create a Gradio Space (CPU basic is enough: no GPU, no local LLM).
2. Add the secret `OPENROUTER_API_KEY` in *Settings → Variables and secrets*
   (never in the repo).
3. **The Space needs the built index**, because it does not fetch EUR-Lex at
   boot (slow, and it would fail if EUR-Lex is unreachable). Either
   - commit it with `git add -f data/chunks.jsonl data/chroma` (about 13.5 MB
     in total), or
   - run `python ingest.py && python index.py` inside the Space's terminal once
     and restart.
4. Optional variables: `GRADIO_SERVER_NAME` (Spaces sets `0.0.0.0` itself),
   `APP_CONFIG` to point at a different config file.

Without `data/chunks.jsonl` the UI still loads, and both tabs say the index is
missing with the commands to build it.

## Dependency pins

Every version is pinned and was present on PyPI when pinned. Gradio is held at
5.49.1 (the stable Blocks API) and therefore pydantic at 2.11.10 (Gradio's own
pin); pydantic 2.14 is not compatible with that Gradio release.

| Package | Pin | Why |
| --- | --- | --- |
| gradio | 5.49.1 | stable Blocks API; pins pydantic 2.11.10 |
| chromadb | 1.5.9 | persistent embedded store, we inject vectors ourselves |
| fastembed | 0.9.1 | ONNX embeddings, no PyTorch |
| onnxruntime | 1.23.2 | CPU inference for fastembed |
| rank-bm25 | 0.2.2 | sparse half of hybrid retrieval |
| numpy | 2.2.6 | pinned for chromadb/onnxruntime compatibility |
| pydantic | 2.11.10 | audit schema; Gradio's pin |
| PyYAML | 6.0.4 | config |
| requests | 2.34.2 | EUR-Lex + OpenRouter |
| beautifulsoup4 / lxml | 4.15.0 / 6.1.3 | XHTML parsing |
| python-dotenv | 1.2.4 | `.env` loading |

## Attribution and licence

The legal texts are published by the European Union. Source: EUR-Lex, CELEX
32024R1689 and 32016R0679, fetched from the Publications Office CELLAR service;
per-file URLs and hashes are in `data/SOURCES.md`. The texts are reused under
the European Commission's reuse policy; this project claims no ownership of
them.

Code: MIT (`LICENSE`). Model outputs and generated reports are not legal
advice and carry no warranty.
