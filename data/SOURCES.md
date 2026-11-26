# Corpus sources and attribution

Everything the auditor quotes comes from these two documents. They are fetched
by `ingest.py`, stored unmodified in `data/raw/` (gitignored), and chunked into
`data/chunks.jsonl` (also gitignored, rebuildable).

## What is indexed

| | Regulation (EU) 2024/1689 — AI Act | Regulation (EU) 2016/679 — GDPR |
|---|---|---|
| CELEX | `32024R1689` | `32016R0679` |
| OJ reference | OJ L, 2024/1689, 12.7.2024 | OJ L 119, 4.5.2016, p. 1–88 |
| EUR-Lex (human-readable, cited in the UI) | https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng | https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng |
| Fetched manifestation (XHTML) | `http://publications.europa.eu/resource/cellar/dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03/DOC_1` | `http://publications.europa.eu/resource/cellar/3e485e15-11bd-11e6-ba9a-01aa75ed71a1.0006.03/DOC_1` |
| Local file | `data/raw/ai_act.xhtml` | `data/raw/gdpr.xhtml` |
| Size (bytes) | 1,262,391 | 806,864 |
| SHA-256 | `8f0b656302f9864cc87e040c371f209a9d65ae1a6cecc25ca5eb737e872d721a` | `962539af03738bf552319ff4ce42d69e5f95a576307c4dfed7bf87e81b646b9d` |
| Retrieved | 2026-11-25 | 2026-11-25 |
| Language | English | English |

Structure actually parsed (counts verified on 2026-11-25):

| Document | Articles | Recitals | Annexes | Chunks written |
|---|---|---|---|---|
| AI Act | 113 | 180 | 13 (I–XIII) | 884 (581 article, 255 recital, 48 annex) |
| GDPR | 99 | 173 | 0 | 565 (358 article, 207 recital) |

Chunk counts change if you re-ingest after an upstream correction; the article,
recital and annex counts above are the structural check (`ingest.py` fails loudly
if an article number is missing).

## Licence and attribution

The legal texts are **© European Union**, reused from EUR-Lex / the Publications
Office under **Commission Decision 2011/833/EU of 12 December 2011 on the reuse
of Commission documents** (CC BY 4.0). They are *not* covered by this
repository's MIT licence, which applies to the code only.

Required attribution, reproduced in the app footer and `README.md`:

> Source: EUR-Lex (https://eur-lex.europa.eu), © European Union, reused under
> Commission Decision 2011/833/EU (CC BY 4.0).

### Changes made to the source text

CC BY 4.0 requires that modifications be indicated. The texts are otherwise
reproduced verbatim; the only changes are:

1. **Whitespace normalisation** — non-breaking spaces (`U+00A0`), soft hyphens
   and layout line breaks collapsed to single spaces/newlines. No words are
   added, removed or reordered.
2. **Structural chunking** — text is cut at article / numbered paragraph /
   recital / annex boundaries into records of at most 1,400 characters
   (`retrieval.chunk_max_chars` in `config.yaml`). A long paragraph is split on
   sentence ends, so a chunk is a *fragment* of the official provision, not a
   complete one.
3. **Heading typo** — the AI Act's Article 1 heading ships in the official
   XHTML as ``Subject matter` `` (one stray backtick). Only that title string is
   trimmed; the Article 1 body is untouched.

## What this corpus is not

- **Not the consolidated version.** These are the texts as originally published.
  Later amendments, corrigenda, implementing and delegated acts, and Commission
  guidelines are **not** indexed. If a provision has been amended, the app quotes
  the original wording.
- **Not the whole legal picture.** National implementing law, EDPB/EDPS guidance,
  Court judgments and the GDPR's recital-only nuances are out of scope. Recitals
  are indexed separately and are not binding obligations.
- **Not multilingual.** English only; the other 23 language versions are ignored.
- **Not legal advice.** First-pass triage only — see the notice in the UI.

The official, authoritative versions are the ones published in the Official
Journal and on EUR-Lex.

## Why CELLAR and not the EUR-Lex HTML page

`https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689`
answers scripted clients with **HTTP 202 and an empty body** (tested 2026-11-21
and again 2026-11-25, with and without a browser User-Agent). Rather than switch
to a non-official mirror, `ingest.py` fetches the *same* CELEX document from the
Publications Office's CELLAR repository, which serves the identical XHTML
manifestation of the OJ text. The CELEX identifier and the ELI link shown to
users are unchanged, so every citation still resolves to EUR-Lex.

## Manual download (the `--file` fallback)

If the CELLAR URLs stop working, download the two documents by hand and ingest
them from disk — no code change needed:

1. Open the EUR-Lex link above and choose **HTML**, or fetch the manifestation
   directly (any HTTP client that sends `Accept: application/xhtml+xml`):

   ```bash
   curl -L -H "Accept: application/xhtml+xml" \
     -o data/raw/ai_act.xhtml \
     "http://publications.europa.eu/resource/cellar/dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03/DOC_1"

   curl -L -H "Accept: application/xhtml+xml" \
     -o data/raw/gdpr.xhtml \
     "http://publications.europa.eu/resource/cellar/3e485e15-11bd-11e6-ba9a-01aa75ed71a1.0006.03/DOC_1"
   ```

2. Run ingestion against the saved files:

   ```bash
   python ingest.py --file AI_ACT=data/raw/ai_act.xhtml --file GDPR=data/raw/gdpr.xhtml
   ```

3. Check the summary: it must print `113 articles parsed` (AI Act) and
   `99 articles parsed` (GDPR), and `no structural problems detected`. If the
   article counts are wrong, the file is not the official XHTML manifestation —
   the parser keys on the ELI markup (`div.eli-subdivision id="art_N"`,
   `rct_N`, `anx_III`).

`--file` needs the same ELI markup as the CELLAR manifestation. The EUR-Lex
"HTML" view of these two regulations is the same document; a PDF or a
copy-pasted text file will not work.

## Refreshing

```bash
python ingest.py --refresh          # re-download both texts, rebuild chunks
python index.py                     # Phase 2: rebuild the vector index
```

Then update `corpus.retrieved_at` in `config.yaml` (it is displayed in the UI as
the currency warning) and commit the new SHA-256 values in this file if they
changed.

Verify the hashes yourself (macOS/Linux/Git Bash):

```bash
sha256sum data/raw/ai_act.xhtml data/raw/gdpr.xhtml
```
