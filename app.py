#!/usr/bin/env python3
"""Phase 6 - Gradio Blocks UI for the EU AI Act & GDPR Legal RAG Auditor.

Two tabs over the same retrieval and model stack:

  Q&A     one question -> a cited answer, the retrieved provisions with their
          fusion scores, the model that answered, and a visible warning when
          the citation verifier stripped a citation the model invented.

  Audit   a system description -> a Pydantic-validated gap analysis, or
          clarifying questions when the description is too thin to assess.

Every user-facing response ends with the required disclaimer line, and the
corpus snapshot date is shown with it: the statutes may have been amended
since the snapshot was downloaded.

What this file deliberately does not do:

  * it logs nothing - no question, description, answer or model reply is
    written to disk, so the rate-limit window keeps timestamps only;
  * it enforces the 4,000-character cap on the server as well as in the
    textbox, because a client can post whatever it likes;
  * it treats model output as untrusted text: the Markdown components keep
    their default HTML sanitising.

Run locally (loopback only by default):

    python app.py

On Hugging Face Spaces the platform sets GRADIO_SERVER_NAME=0.0.0.0, supplies
OPENROUTER_API_KEY as a secret, and runs ``app.py`` from the repository root.
The built corpus index must be present in the repository - see README.md
("Deploying") for the two files to commit.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any

import gradio as gr

from audit import audit_description
from citations import DISCLAIMER, REFUSAL
from qa import LLMUnavailable, OpenRouterClient, answer_question, load_config, load_env
from retrieve import Retriever

CONFIG_PATH = os.environ.get("APP_CONFIG", "config.yaml")

PRIVACY_NOTICE = (
    "**Do not paste personal data, confidential documents, trade secrets or anything you "
    "would not be willing to publish.** This app writes no log of what you type, but the "
    "text you submit is sent to a third-party free model through OpenRouter in order to "
    "be answered."
)

SKIP_GENERATION = (
    "Audit mode sends your description to a free model, so it needs an API key. "
    "Q&A works the same way. Set `OPENROUTER_API_KEY` and reload."
)


# --- process-wide state -----------------------------------------------------


class AppState:
    """Lazily built singletons: config, retriever, model client.

    Built on first use rather than at import, so the Space starts and shows its
    interface even while the ONNX embedding model is still being loaded, and a
    missing key or missing index becomes a readable message instead of a crash
    on boot.
    """

    def __init__(self, config_path: str) -> None:
        self.config_path = config_path
        self._cfg: dict[str, Any] | None = None
        self._retriever: Retriever | None = None
        self._client: OpenRouterClient | None = None
        self._lock = threading.Lock()

    def cfg(self) -> dict[str, Any]:
        if self._cfg is None:
            self._cfg = load_config(self.config_path)
        return self._cfg

    def retriever(self) -> Retriever:
        with self._lock:
            if self._retriever is None:
                chunks = str(self.cfg()["paths"]["chunks"])
                if not os.path.exists(chunks):
                    raise FileNotFoundError(chunks)
                self._retriever = Retriever(self.config_path)
            return self._retriever

    def client(self) -> OpenRouterClient:
        with self._lock:
            if self._client is None:
                self._client = OpenRouterClient(self.cfg())
            return self._client


class RateLimiter:
    """In-process sliding window, per client address.

    The free models are shared: one visitor must not spend the whole account's
    daily quota for everybody. Two ceilings are enforced (per minute and per
    hour), from ``config.yaml``.

    The window stores monotonic timestamps keyed by client address and nothing
    else - no question text, no answer, no identifier beyond the address the
    request arrived from. It is per process: a multi-worker deployment would
    need a shared store, which this MVP does not have.
    """

    def __init__(self, per_minute: int, per_hour: int) -> None:
        self.per_minute = max(1, per_minute)
        self.per_hour = max(1, per_hour)
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, str]:
        now = time.monotonic()
        with self._lock:
            stamps = self._hits.setdefault(key, deque())
            while stamps and now - stamps[0] >= 3600:
                stamps.popleft()

            if sum(1 for stamp in stamps if now - stamp < 60) >= self.per_minute:
                return False, (
                    "**Rate limit reached.** This app allows "
                    f"{self.per_minute} requests a minute per visitor so the shared free-model "
                    "quota lasts. Wait a minute and try again."
                )
            if len(stamps) >= self.per_hour:
                return False, (
                    "**Hourly limit reached.** This app allows "
                    f"{self.per_hour} requests an hour per visitor. Try again later."
                )
            stamps.append(now)

            if len(self._hits) > 1000:
                for empty in [key_ for key_, value in self._hits.items() if not value]:
                    del self._hits[empty]
            return True, ""


def client_key(request: gr.Request | None) -> str:
    """Address of the caller, for the rate limit only. Never displayed or stored."""
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    return str(host or "anonymous")


# --- rendering helpers ------------------------------------------------------


def footer(disclaimer: str, retrieved_at: str = "") -> str:
    """Closing lines: corpus currency warning, then the required disclaimer last."""
    parts: list[str] = []
    if retrieved_at:
        parts.append(
            f"*Corpus snapshot: {retrieved_at}. Provisions may have been amended or "
            "supplemented since this snapshot; check EUR-Lex for the current consolidated "
            "text.*"
        )
    parts.append(f"**{disclaimer}**")
    return "\n\n".join(parts)


def blocked(message: str, cfg: dict[str, Any]) -> tuple[str, str, str, str]:
    """A refusal or error with the disclaimer last and the other panes cleared."""
    disclaimer = str(cfg["app"].get("disclaimer", DISCLAIMER))
    return "", "", "", f"{message}\n\n---\n\n{footer(disclaimer)}"


def cell(value: Any, limit: int = 300) -> str:
    """One Markdown table cell: no raw pipes, no newlines, bounded length."""
    text = " ".join(str(value).split())
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text.replace("|", "\\|")


def sources_table(result: Any) -> str:
    rows = result.sources()
    if not rows:
        return ""
    lines = [
        "#### Retrieved provisions",
        "*Hybrid retrieval: dense (bge-small-en-v1.5) + BM25, fused with reciprocal rank "
        "fusion. Score is the fused relevance, not a confidence in the answer.*",
        "",
        "| # | Provision | Score | Text |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank']} | {cell(row['label'], 60)} | {row['score']:.3f} | "
            f"[EUR-Lex]({cell(row['url'], 200)}) |"
        )
    return "\n".join(lines)


def metadata(
    cfg: dict[str, Any],
    *,
    model: str | None,
    status: str,
    latency_s: float = 0.0,
    retrieved_at: str = "",
    extra: str = "",
) -> str:
    bits = [f"status: `{status}`"]
    bits.append(f"model: `{model}`" if model else "model: `none`")
    if latency_s:
        bits.append(f"{latency_s:.1f}s")
    if extra:
        bits.append(extra)
    disclaimer = str(cfg["app"].get("disclaimer", DISCLAIMER))
    return "\n\n".join(
        [" · ".join(bits), "", "---", "", footer(disclaimer, retrieved_at)]
    )


def citation_warning(result: Any) -> str:
    """Visible warning about what the verifier removed, plus any other caveat."""
    lines: list[str] = []
    verification = getattr(result, "verification", None)
    if verification is not None:
        unbacked = verification.unbacked
        ambiguous = verification.ambiguous
        if unbacked:
            cited = ", ".join(
                cell(check.citation.describe(), 80) for check in unbacked
            )
            lines.append(
                f"> ⚠️ **Citation check failed for {len(unbacked)} citation(s).** "
                f"The verifier removed {cited} because no retrieved passage carries it. "
                "The sentences that relied on it are not supported by the indexed text."
            )
        if ambiguous:
            cited = ", ".join(
                cell(check.citation.describe(), 80) for check in ambiguous
            )
            lines.append(
                f"> ⚠️ **Ambiguous citation(s): {cited}.** These exist in both regulations; "
                "the answer did not say which one it meant."
            )
        if verification.ok and not unbacked and not ambiguous:
            lines.append(
                f"> ✅ **Citation check passed.** All {len(verification.backed)} citation(s) "
                "match a retrieved passage."
            )
        elif verification.backed:
            lines.append(
                f"> {len(verification.backed)} citation(s) matched a retrieved passage. "
                "Provenance only: a matched citation does not prove the sentence reads the "
                "provision correctly."
            )

    for warning in getattr(result, "warnings", []) or []:
        lines.append(f"> ⚠️ {cell(warning, 400)}")

    return "\n\n".join(lines)


def render_qa(result: Any, cfg: dict[str, Any]) -> tuple[str, str, str, str]:
    answer = str(result.answer or "").strip()
    if result.status == "refused" or answer == REFUSAL:
        answer = (
            f"### {REFUSAL}\n\n"
            "None of the indexed provisions answer this question as asked. Try rephrasing "
            "it, naming a provision (\"Article 6\"), or use **Audit** for a structured "
            "gap analysis of a system description."
        )
    elif result.status == "unverified":
        answer = (
            "### Unverified answer\n\n"
            "Every citation was removed by the verifier, so nothing below is supported by "
            "the retrieved text. Do not rely on it.\n\n"
            f"{answer}"
        )

    verification = getattr(result, "verification", None)
    extra = ""
    if verification is not None:
        extra = (
            f"citations {len(verification.backed)} backed"
            f"/{len(verification.unbacked)} removed"
        )
    return (
        answer,
        citation_warning(result),
        sources_table(result),
        metadata(
            cfg,
            model=result.model,
            status=result.status,
            latency_s=float(getattr(result, "latency_s", 0.0) or 0.0),
            retrieved_at=str(getattr(result, "retrieved_at", "") or ""),
            extra=extra,
        ),
    )


def render_audit(result: Any, cfg: dict[str, Any]) -> tuple[str, str, str, str]:
    report = result.report
    lines: list[str] = []

    if report is None:
        lines.append("### No structured analysis was produced")
        lines.append(
            "The model's reply did not pass validation after "
            f"{result.attempts or 1} attempt(s), so nothing is shown rather than an "
            "unvalidated guess."
        )
        if result.error:
            lines.append(f"\n`{cell(result.error, 600)}`")
        lines.append(
            "\nThis is usually a free-model limitation rather than a problem with your "
            "description. Try again, or shorten the description."
        )
        return (
            "\n\n".join(lines),
            citation_block(result),
            sources_table(result),
            metadata(cfg, model=result.model, status="failed"),
        )

    badge = (
        "needs_information"
        if report.status == "needs_information"
        else "complete"
    )
    lines.append(f"### Gap analysis: `{badge}`")
    lines.append(report.summary)
    if report.scope:
        lines.append(f"**Regulations in scope:** {', '.join(report.scope)}")

    if report.findings:
        lines.append("\n#### Findings")
        lines.append("| # | Requirement | Status | Severity | Basis | Citations | Action |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for finding in report.findings:
            lines.append(
                f"| {cell(finding.id, 6)} | {cell(finding.requirement)} | "
                f"`{cell(finding.status, 20)}` | `{cell(finding.severity, 10)}` | "
                f"{cell(', '.join(finding.applies_because), 40)} | "
                f"{cell('; '.join(finding.citations), 90)} | {cell(finding.action)} |"
            )

    if report.facts:
        lines.append("\n#### Facts used (and where each came from)")
        lines.append("| # | Fact | Source | Evidence |")
        lines.append("| --- | --- | --- | --- |")
        for fact in report.facts:
            lines.append(
                f"| {cell(fact.id, 6)} | {cell(fact.statement)} | "
                f"`{cell(fact.source, 12)}` | {cell(fact.evidence)} |"
            )

    if report.clarifying_questions:
        lines.append("\n#### Clarifying questions")
        for question in report.clarifying_questions:
            marker = " **(blocking)**" if question.blocking else ""
            lines.append(
                f"- `{cell(question.id, 6)}` {cell(question.question, 400)}{marker}  \n"
                f"  Why it matters: {cell(question.why_it_matters, 300)}  \n"
                f"  Affects: {cell(', '.join(question.affects), 60) or '—'}"
            )

    if report.limitations:
        lines.append("\n#### Limits of this analysis")
        for limitation in report.limitations:
            lines.append(f"- {cell(limitation, 400)}")

    return (
        "\n\n".join(lines),
        citation_block(result),
        sources_table(result),
        metadata(
            cfg,
            model=result.model,
            status=result.status,
            retrieved_at=str(getattr(result, "retrieved_at", "") or ""),
            extra=f"attempts {result.attempts}",
        ),
    )


def citation_block(result: Any) -> str:
    warnings = list(getattr(result, "warnings", []) or [])
    if not warnings:
        return ""
    quoted = "\n".join(f"> ⚠️ {cell(warning, 400)}" for warning in warnings)
    return (
        "These findings keep only citations that match a retrieved passage; findings whose "
        "citations could not be matched were dropped.\n\n" + quoted
    )


# --- handlers ---------------------------------------------------------------


def make_handlers(state: AppState, limiter: RateLimiter) -> tuple[Any, Any]:
    def on_ask(question: str, request: gr.Request) -> tuple[str, str, str, str]:
        cfg = state.cfg()
        allowed, why = limiter.check(client_key(request))
        if not allowed:
            return blocked(why, cfg)

        question = (question or "").strip()
        cap = int(cfg["app"]["max_input_chars"])
        if not question:
            return blocked("Type a question first.", cfg)
        if len(question) > cap:
            return blocked(
                f"That question is {len(question):,} characters; the limit is {cap:,}. "
                "Shorten it and try again.",
                cfg,
            )

        try:
            retriever = state.retriever()
            client = state.client()
        except FileNotFoundError:
            return blocked(
                "**The corpus index is missing.** Run `python ingest.py` then "
                "`python index.py` before starting the app (on a Space, commit "
                "`data/chunks.jsonl` and `data/chroma/` - see README, \"Deploying\").",
                cfg,
            )
        except LLMUnavailable as exc:
            return blocked(str(exc), cfg)

        try:
            result = answer_question(question, retriever, client, cfg=cfg)
        except LLMUnavailable as exc:
            return blocked(
                "**No free model could answer just now.** "
                f"{cell(str(exc), 500)}\n\n"
                "Free models are rate-limited per day and per minute; wait a little and "
                "try again.",
                cfg,
            )
        except ValueError as exc:
            return blocked(cell(str(exc), 400), cfg)
        except Exception as exc:  # noqa: BLE001 - keep the UI alive, say little
            return blocked(
                f"Something went wrong while answering (`{type(exc).__name__}`). "
                "Nothing about your question was written to disk.",
                cfg,
            )

        return render_qa(result, cfg)

    def on_audit(description: str, request: gr.Request) -> tuple[str, str, str, str]:
        cfg = state.cfg()
        allowed, why = limiter.check(client_key(request))
        if not allowed:
            return blocked(why, cfg)

        description = (description or "").strip()
        cap = int(cfg["app"]["max_input_chars"])
        if not description:
            return blocked("Describe the system first.", cfg)
        if len(description) > cap:
            return blocked(
                f"That description is {len(description):,} characters; the limit is "
                f"{cap:,}. Shorten it and try again.",
                cfg,
            )

        try:
            retriever = state.retriever()
            client = state.client()
        except FileNotFoundError:
            return blocked(
                "**The corpus index is missing.** Run `python ingest.py` then "
                "`python index.py` before starting the app.",
                cfg,
            )
        except LLMUnavailable as exc:
            return blocked(str(exc), cfg)

        try:
            result = audit_description(description, retriever, client, cfg=cfg)
        except LLMUnavailable as exc:
            return blocked(
                "**No free model could run the analysis just now.** "
                f"{cell(str(exc), 500)}\n\n"
                "Free models are rate-limited per day and per minute; wait a little and "
                "try again.",
                cfg,
            )
        except ValueError as exc:
            return blocked(cell(str(exc), 400), cfg)
        except Exception as exc:  # noqa: BLE001 - keep the UI alive, say little
            return blocked(
                f"Something went wrong during the analysis (`{type(exc).__name__}`). "
                "Nothing about your description was written to disk.",
                cfg,
            )

        return render_audit(result, cfg)

    return on_ask, on_audit


# --- interface --------------------------------------------------------------


def build_demo(config_path: str = CONFIG_PATH) -> gr.Blocks:
    load_env()
    state = AppState(config_path)
    cfg = state.cfg()
    cap = int(cfg["app"]["max_input_chars"])
    limiter = RateLimiter(
        int(cfg["app"]["rate_limit_per_minute"]),
        int(cfg["app"]["rate_limit_per_hour"]),
    )
    on_ask, on_audit = make_handlers(state, limiter)
    deadline = f"Corpus snapshot: {cfg['corpus']['retrieved_at']}."

    with gr.Blocks(
        title=str(cfg["app"]["name"]),
        analytics_enabled=False,  # no telemetry from this app
    ) as demo:
        gr.Markdown(
            f"# {cfg['app']['name']}\n"
            "Grounded Q&A and a first-pass gap analysis over the **indexed text** of "
            "Regulation (EU) 2024/1689 (AI Act) and Regulation (EU) 2016/679 (GDPR). "
            "Every answer must cite the provisions it used; citations that were not "
            "actually retrieved are removed and flagged.\n\n"
            f"{PRIVACY_NOTICE}"
        )

        with gr.Tab("Q&A"):
            gr.Markdown(
                "### Ask one question\n"
                "Answers come only from the retrieved provisions. If they do not answer "
                "the question, the app says so instead of guessing."
            )
            with gr.Row():
                question = gr.Textbox(
                    label="Your question",
                    lines=4,
                    max_lines=10,
                    max_length=cap,
                    placeholder="e.g. When is an AI system referred to in Annex III high-risk?",
                    scale=4,
                )
                ask = gr.Button("Ask", variant="primary", scale=1)
            # sanitize_html stays on: model output is untrusted text.
            q_answer = gr.Markdown(value="", sanitize_html=True)
            q_warning = gr.Markdown(value="", sanitize_html=True)
            q_sources = gr.Markdown(value="", sanitize_html=True)
            q_meta = gr.Markdown(
                value=f"*{deadline}*  \n\n" + footer(str(cfg["app"].get("disclaimer", DISCLAIMER))),
                sanitize_html=True,
            )

            ask.click(
                fn=on_ask,
                inputs=[question],
                outputs=[q_answer, q_warning, q_sources, q_meta],
                show_progress="full",
            )
            question.submit(
                fn=on_ask,
                inputs=[question],
                outputs=[q_answer, q_warning, q_sources, q_meta],
                show_progress="full",
            )

        with gr.Tab("Audit"):
            gr.Markdown(
                "### Describe the system\n"
                "Describe the **facts**: what the system does, who it affects, where it is "
                "deployed, what data it processes, who supplies it, and what oversight "
                "exists. The more specific the description, the less the app has to ask "
                "you. A thin description is answered with clarifying questions rather "
                "than assumptions."
            )
            description = gr.Textbox(
                label="System description",
                lines=10,
                max_lines=18,
                max_length=cap,
                placeholder=(
                    "e.g. We are a recruitment agency in Germany. We use a vendor's "
                    "US-hosted tool to score CVs... "
                ),
            )
            audit_button = gr.Button("Run gap analysis", variant="primary")
            a_report = gr.Markdown(value="", sanitize_html=True)
            a_warning = gr.Markdown(value="", sanitize_html=True)
            a_sources = gr.Markdown(value="", sanitize_html=True)
            a_meta = gr.Markdown(
                value=f"*{deadline}*  \n\n" + footer(str(cfg["app"].get("disclaimer", DISCLAIMER))),
                sanitize_html=True,
            )

            audit_button.click(
                fn=on_audit,
                inputs=[description],
                outputs=[a_report, a_warning, a_sources, a_meta],
                show_progress="full",
            )

        with gr.Accordion("What this tool is and is not", open=False):
            gr.Markdown(
                "- It is a **retrieval and triage** tool over two regulations as they stood "
                f"at the {cfg['corpus']['retrieved_at']} snapshot.\n"
                "- It is **not** legal advice, a conformity assessment, or a substitute for "
                "the official Journal text.\n"
                "- It does **not** decide your legal position, predict penalties or dates, "
                "or fill gaps in the facts with assumptions.\n"
                "- Retrieval can miss the right provision, and a model can misread one it "
                "was given. Citation checking proves provenance, not correct reading.\n"
                "- Your input is sent to a free third-party model; nothing is logged here, "
                "but do not paste personal or confidential data."
            )

    return demo.queue(default_concurrency_limit=2)


def main() -> int:
    demo = build_demo()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        show_api=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
