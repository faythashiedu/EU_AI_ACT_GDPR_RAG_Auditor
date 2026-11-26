# Model and system card

This project is a **retrieval system with a language model attached**, not a
fine-tuned legal model. This card covers every learned component, what was
measured, and where it fails.

Version: MVP, corpus snapshot 2026-11-25. Last updated 2026-11-26.

## Components

| Component | What it is | Runs where |
| --- | --- | --- |
| Embeddings | `BAAI/bge-small-en-v1.5`, 384-d, ONNX via fastembed | Local CPU (no PyTorch, no GPU) |
| Sparse retrieval | BM25 over the same chunks (rank-bm25) | Local CPU |
| Fusion | Reciprocal rank fusion (k=60) + named-provision and title-overlap boosts | Local |
| Generation | A free OpenRouter chat model, chosen at startup from the live catalogue | Third-party, free tier |
| Audit schema | Pydantic v2 models, one repair attempt, then honest failure | Local |
| Citation verifier | Rule-based: every bracket citation must match a retrieved chunk | Local |
| Judge | A *different* free model, only in `eval.py` | Third-party, free tier |

No model is trained or fine-tuned here. There are no embeddings of user data
kept anywhere.

## Generation model selection

Nothing is hardcoded from memory. At startup the app fetches
`https://openrouter.ai/api/v1/models` and keeps a model only if

- its id ends in `:free`, **and**
- `pricing.prompt == 0` and `pricing.completion == 0` in the payload, **and**
- its output modality is text.

Those survivors are ordered: the curated list in `config.yaml` first (chosen on
structured-output support, context length and observed behaviour), then any
newer free models by context length. On a 429/5xx the client backs off with
exponential backoff and jitter, then falls through to the next model. On 401 it
stops and says the key is wrong. The model that actually answered is named in
every response, and the whole attempt list is recorded.

Free model lists churn weekly. If the live catalogue is unreachable the app
falls back to the curated list and **says so in the response**, because it could
not re-verify that those models are still free.

### Observed behaviour of the curated models (measured 2026-11-26)

Probed with a short grounded-claim prompt and again inside the eval harness:

| Model | Observation |
| --- | --- |
| `baidu/ernie-5.5-flash-preview:free` | Answered correctly with an inline citation |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Answered correctly; used as an eval answer model |
| `inclusionai/ling-3.2-flash:free` | Answered correctly; second-choice judge |
| `recursive/flint-v1.0:free` | Answered correctly; first-choice judge |
| `nvidia/nemotron-3.5-lightning:free` | Answered correctly but spent **~550 reasoning tokens** on a one-line reply, then returned empty/truncated judge JSON — excluded as a judge |
| `google/gemma-4-31b-it:free` | Upstream `429` on every attempt that day — excluded as a judge |
| `liquid/lfm-3-1.7b:free` | Answered, smallest context; last resort |

**Every one of these is a reasoning model**, and hidden reasoning tokens are
billed against `max_tokens`. With `max_tokens: 700` a full six-chunk prompt
returned an *empty* reply with `finish_reason: "length"`. The client now treats
any `finish_reason: "length"` as truncation, re-asks the same model with double
the budget up to `llm.max_tokens_ceiling` (4,000), and flags a reply that is
still truncated. This is a behaviour of the provider's free tier, not of the
task; it is documented because it changes the numbers.

## Intended use

- First-pass triage: "which provisions probably apply, and what do they
  require?"
- Teaching and orientation over the AI Act and GDPR.
- A worked example of grounded RAG with citation verification and honest refusal.

## Out of scope

- Legal advice, conformity assessment, DPIA, or a decision about lawfulness.
- Any regulation other than the two indexed ones, and any language other than
  English.
- Case law, guidance documents, national law, or the state of the texts after
  the corpus snapshot.
- Personal data: the interface warns against pasting it; the app logs no input,
  but submitted text does reach a third-party model.

## Measured quality

Retrieval and audit-context metrics are measured offline, on the 33-item golden
set, against this corpus snapshot.

| Metric | Result | Notes |
| --- | --- | --- |
| Q&A retrieval hit@6 | 65.2% (15/23) | Was the right provision in the top 6? |
| Q&A retrieval hit@1 | 39.1% (9/23) | |
| Audit context coverage | 64.3% | Share of required provisions reaching the audit context |

**Not measured:** citation validity, refusal accuracy and LLM-judge
faithfulness over the full set. These need live model calls; free-tier accounts
have a requests-per-day cap that a two-model run (~130 calls) exceeds. Partial
live runs measured 11/11 citations backed and correct refusal behaviour on a
small sample, and confirmed the audit schema path end to end — that is
plumbing evidence, not a quality estimate.

`eval/failures.md` itemises every retrieval miss with its cause. Eight misses
against 23 scored questions: synonym gaps ("chatbot" never appears in the
Regulation), statutory wording ("third country" instead of "transfer"),
definitions outranking the operative prohibition, recitals outranking articles,
and one expectation that may be too narrow. They are recorded as measured; no
expectation was widened to match what retrieval returned.

## Known failure modes

1. **Retrieval recall.** About a third of golden questions miss the intended
   provision at k=6. When retrieval misses, the answer is either a refusal or a
   correct answer to a neighbouring provision — never an invented citation,
   because the verifier stops that.
2. **Overgeneralisation from a correct citation.** Live example: a model read
   Art. 6(3) and asserted that *any* Annex III system doing profiling is always
   high-risk. The provision's carve-out is narrower (Annex III point 1). The
   citation was backed; the sentence was not a fair reading. Citation checking
   proves provenance only, and the UI says so.
3. **Invented citations.** Caught and removed by `citations.py`; the removal is
   shown as a warning, and an answer left with no citation is marked
   `unverified` and labelled unusable.
4. **Truncated JSON in audit mode.** Handled by the token-budget escalation and
   one repair attempt; if it still fails, the app shows the validation reason
   instead of an unvalidated guess.
5. **Rate limits.** Free models are rate-limited per minute *and* per day. The
   app reports this plainly rather than pretending the answer failed on merit.

## Fairness and bias

The corpus is two EU regulations in English, so the system inherits their scope
and their language. It has no knowledge of national implementations, and it will
be least reliable for systems that sit near a definitional boundary, where the
Regulation's own text is the hard part. The design biases towards **refusal and
questions** rather than confident answers, because a plausible wrong citation is
worse than "not found in the indexed texts" in a compliance context.

## Environmental and cost notes

No GPU, no local LLM inference, no training. Embedding 1,449 chunks on a laptop
CPU takes seconds; per-question embedding is a single 384-d forward pass. The
expensive part is the hosted free-tier generation call, which is rate-limited and
zero-priced.

## Maintenance

- Refresh the model list by doing nothing (it is read at startup) — but re-check
  `config.yaml`'s curated order when free models disappear.
- Refresh the corpus with `python ingest.py --force` and re-run `python index.py`;
  update `corpus.retrieved_at` so the currency warning stays truthful.
- Re-run `python eval.py --offline` after any retrieval change: the golden set
  is the only guard against silently worse retrieval.
- Re-run the full evaluation when API quota allows, and replace the "not
  measured" row with real numbers — including bad ones.
