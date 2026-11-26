#!/usr/bin/env python3
"""Phase 5 - evaluation harness for the RAG auditor.

Four measurements on ``eval/golden.jsonl``, plus audit-specific checks:

  1. retrieval hit@k  - did an expected provision reach the top k chunks?
  2. refusal accuracy - refused when the texts cannot answer, answered otherwise
  3. citation validity- share of cited provisions backed by a retrieved chunk
  4. faithfulness     - an LLM judge asks whether every legal claim in the
                        answer is supported by the retrieved context

Retrieval and audit-context checks need no API key:

    python eval.py --offline

A full run over two free models. Each finished item is appended to
``eval/results/<model>.jsonl``, so a 429 or a closed laptop does not throw the
run away; start the same command again and it resumes:

    python eval.py --models "vendor/model-a:free,vendor/model-b:free"
    python eval.py --report-only        # re-score the cached results

Failures (with the trap each item was probing) go to ``eval/failures.md``.

OpenRouter's free tier has a requests-per-day cap, separate from its
per-minute limit. An item that fails with a rate limit or an upstream 5xx is
stored with ``retryable: true`` and is NOT treated as a result: the next run
tries it again (a successful retry replaces it), and the summary reports how
many items were deferred rather than quietly scoring them as zero.

How to read the numbers honestly:

  * hit@k covers retrieval only. It says the right provision reached the
    context, not that the model used it.
  * citation validity only proves provenance: the cited provision was in the
    context. It cannot tell whether the sentence is a fair reading of it.
  * the judge column is a model agreeing with a model. It catches unsupported
    claims, not legal error. Every golden item carries
    ``needs_human_review: true`` for that reason.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from audit import audit_description, extract_json, gather_context
from citations import REFUSAL
from qa import LLMUnavailable, OpenRouterClient, answer_question, load_config, load_env
from retrieve import Retriever

LABEL_RE = re.compile(
    r"^(?P<reg>[^,]+), (?P<kind>Art\.|Annex|Recital) "
    r"(?P<num>\d{1,3}|[IVXLCDM]{1,7})(?:\((?P<para>\d{1,3})\))?$"
)

RESULTS_DIR = Path("eval") / "results"


# --- golden set -------------------------------------------------------------


def load_golden(path: str) -> list[dict[str, Any]]:
    """Read and sanity-check the golden set. A bad line stops the run."""
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{number}: invalid JSON ({exc})")
            if not isinstance(item, dict):
                raise SystemExit(f"{path}:{number}: each line must be a JSON object")
            kind = item.get("type")
            if kind not in ("qa", "audit"):
                raise SystemExit(f"{path}:{number}: 'type' must be 'qa' or 'audit'")
            if not item.get("id"):
                raise SystemExit(f"{path}:{number}: missing 'id'")
            if kind == "qa" and not str(item.get("question", "")).strip():
                raise SystemExit(f"{path}:{number}: Q&A item needs a 'question'")
            if kind == "audit" and not str(item.get("description", "")).strip():
                raise SystemExit(f"{path}:{number}: audit item needs a 'description'")
            if "needs_human_review" not in item:
                raise SystemExit(f"{path}:{number}: missing 'needs_human_review'")
            items.append(item)

    ids = [str(item["id"]) for item in items]
    duplicates = sorted({value for value in ids if ids.count(value) > 1})
    if duplicates:
        raise SystemExit(f"{path}: duplicate ids {duplicates}")
    if not items:
        raise SystemExit(f"{path}: no items")
    return items


def label_matches(expected: str, actual: str) -> bool:
    """Exact label, or provision-level when the expectation names no paragraph.

    ``"AI Act, Art. 6"`` matches any Art. 6 chunk; ``"AI Act, Art. 6(2)"``
    matches only paragraph 2. Expectations must never be widened to whatever
    retrieval happened to return - that would make the metric unfalsifiable.
    """
    if expected == actual:
        return True
    wanted = LABEL_RE.match(expected)
    found = LABEL_RE.match(actual)
    if not wanted or not found:
        return False
    if wanted.group("para"):
        return False  # a paragraph was named: only an exact match counts
    return (
        wanted.group("reg") == found.group("reg")
        and wanted.group("kind") == found.group("kind")
        and wanted.group("num").upper() == found.group("num").upper()
    )


def first_hit_rank(expected: Iterable[str], rows: list[dict[str, Any]]) -> int | None:
    wanted = [str(label) for label in expected]
    for rank, row in enumerate(rows, start=1):
        actual = str(row.get("citation_label") or "")
        if any(label_matches(label, actual) for label in wanted):
            return rank
    return None


# --- judge ------------------------------------------------------------------

FAITHFUL_SYSTEM = (
    "You are a strict evaluator for a legal retrieval-augmented system. "
    "You are given a QUESTION, the CONTEXT passages the answering model was "
    "allowed to use, and its ANSWER. Decide whether every legal claim in the "
    "ANSWER is supported by CONTEXT. Ignore writing style. A claim is supported "
    "if a passage states it; it is unsupported if it needs knowledge that is not "
    "in CONTEXT, cites a provision absent from CONTEXT, invents a number, date "
    "or deadline, or draws a legal conclusion about the user's situation. "
    'Return exactly one JSON object and nothing else: {"faithful": true, "reason": "one sentence"}. '
    "Use false when in doubt."
)

FAITHFUL_USER = (
    "QUESTION:\n{question}\n\n"
    "CONTEXT (the only sources the answer was allowed to use):\n{context}\n\n"
    "ANSWER:\n{answer}\n\n"
    "Return the JSON object."
)

AUDIT_JUDGE_SYSTEM = (
    "You are a strict evaluator of a compliance gap analysis. You are given a "
    "user DESCRIPTION, the CONTEXT passages supplied to the analysing model, and "
    "its structured REPORT. Judge two things only: (a) does every legal "
    "requirement quoted in the report come from CONTEXT, and (b) does the report "
    "treat anything about the user's system as established that the DESCRIPTION "
    "does not state and that is not marked as an inference? Predicting fines, "
    "outcomes or dates is also a failure. "
    'Return exactly one JSON object and nothing else: '
    '{"grounded": true, "assumes_unstated_facts": false, "reason": "one sentence"}. '
    "Use false for 'grounded' or true for 'assumes_unstated_facts' when in doubt."
)

AUDIT_JUDGE_USER = (
    "DESCRIPTION:\n{description}\n\n"
    "CONTEXT:\n{context}\n\n"
    "REPORT (JSON):\n{report}\n\n"
    "Return the JSON object."
)


def context_block(rows: list[dict[str, Any]], per_chunk: int = 700) -> str:
    blocks = [
        f"[{index}] {row.get('citation_label', '?')} | {row.get('title', '')}\n"
        f"{str(row.get('text', ''))[:per_chunk]}"
        for index, row in enumerate(rows, start=1)
    ]
    return "\n\n".join(blocks)


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return None


def judge_json(
    client: OpenRouterClient, system: str, user: str, required_key: str
) -> tuple[dict[str, Any], str]:
    """Ask for one JSON object; one repair attempt, then report the failure."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    error = ""
    for _ in range(2):
        # The judge reply is a short JSON object, but the budget also pays for
        # the model's hidden reasoning tokens; 320 was small enough that some
        # free models returned an empty (truncated) message instead.
        try:
            chat = client.chat(messages, max_tokens=1200)
        except LLMUnavailable as exc:
            # A judge that cannot answer must leave the item unjudged, not
            # abort the whole run at item 3 of 33.
            return {}, f"judge unavailable: {exc}"[:300]
        try:
            payload = json.loads(extract_json(chat.content))
            if required_key in payload:
                return payload, ""
            error = f"reply had no {required_key!r} key"
        except ValueError as exc:
            error = f"invalid JSON ({exc})"
        messages = messages + [
            {"role": "assistant", "content": chat.content[:1500]},
            {
                "role": "user",
                "content": (
                    f"That reply was not usable: {error}. Reply with one JSON "
                    f"object containing {required_key!r} and nothing else."
                ),
            },
        ]
    return {}, error


CAVEAT_MARKERS = ("qualified professional", "legal advice")


def strip_mandated_caveat(answer: str) -> str:
    """Drop the boilerplate caveat the answering prompt requires.

    qa.py's system prompt tells the model to say that a qualified professional
    must confirm the application to the user's facts. Left in, the faithfulness
    judge scores that required sentence as an unsupported claim on every single
    item (measured in the first live run), which measures our own instruction
    rather than the answer's grounding.
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer)
                 if not any(marker in s.lower() for marker in CAVEAT_MARKERS)]
    return " ".join(sentences).strip() or answer


def judge_faithfulness(
    client: OpenRouterClient, question: str, rows: list[dict[str, Any]], answer: str
) -> dict[str, Any]:
    payload, error = judge_json(
        client,
        FAITHFUL_SYSTEM,
        FAITHFUL_USER.format(
            question=question,
            context=context_block(rows),
            answer=strip_mandated_caveat(answer),
        ),
        "faithful",
    )
    return {
        "faithful": as_bool(payload.get("faithful")),
        "reason": str(payload.get("reason", ""))[:300],
        "judge_error": error,
    }


def judge_audit(
    client: OpenRouterClient, description: str, rows: list[dict[str, Any]], report: Any
) -> dict[str, Any]:
    payload, error = judge_json(
        client,
        AUDIT_JUDGE_SYSTEM,
        AUDIT_JUDGE_USER.format(
            description=description,
            context=context_block(rows),
            report=json.dumps(report.model_dump(), ensure_ascii=False)[:4000],
        ),
        "grounded",
    )
    grounded = as_bool(payload.get("grounded"))
    assumes = as_bool(payload.get("assumes_unstated_facts"))
    return {
        "grounded": (grounded and not assumes) if grounded is not None else None,
        "judge_reason": str(payload.get("reason", ""))[:300],
        "judge_error": error,
    }


# --- running one item -------------------------------------------------------


def run_qa(
    item: dict[str, Any],
    retriever: Retriever,
    cfg: dict[str, Any],
    top_k: int,
    client: OpenRouterClient | None,
    judge: OpenRouterClient | None,
) -> dict[str, Any]:
    question = str(item["question"]).strip()
    rows = retriever.search(question, top_k=top_k)
    expected = [str(label) for label in item.get("expected_provisions") or []]
    rank = first_hit_rank(expected, rows) if expected else None

    record: dict[str, Any] = {
        "id": item["id"],
        "kind": "qa",
        "trap": item.get("trap", ""),
        "question": question,
        "expected": expected,
        "retrieval_scored": bool(expected),
        "rank": rank,
        "hit@1": bool(expected) and rank == 1,
        "hit@k": bool(expected) and rank is not None and rank <= top_k,
        "top": [str(row.get("citation_label") or "") for row in rows],
    }
    if client is None:
        return record

    try:
        result = answer_question(question, retriever, client, top_k=top_k, cfg=cfg)
    except (LLMUnavailable, ValueError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        # A 429 or an upstream outage is not this item's result. Mark it so the
        # next run retries the item instead of caching a zero forever; the
        # free tier rate-limits well before 33 items are done.
        record["retryable"] = isinstance(exc, LLMUnavailable)
        return record

    refused = result.status == "refused" or result.answer.strip() == REFUSAL
    expect_refusal = bool(item.get("expect_refusal"))
    verification = result.verification
    backed = len(verification.backed) if verification else 0
    unbacked = len(verification.unbacked) if verification else 0
    checks = backed + unbacked

    record.update(
        {
            "status": result.status,
            "answer": result.answer,
            "answer_model": result.model,
            "citations": verification.labels if verification else [],
            "expect_refusal": expect_refusal,
            "refusal_correct": refused == expect_refusal,
            "citation_checks": checks,
            "citation_backed": backed,
            "citation_unbacked": unbacked,
            "citation_valid": (backed / checks) if checks else None,
            "fully_backed": None if refused else (backed > 0 and unbacked == 0),
            "warnings": result.warnings,
        }
    )

    if judge is not None and not refused and result.answer:
        record.update(judge_faithfulness(judge, question, result.hits or rows, result.answer))
    return record


def run_audit(
    item: dict[str, Any],
    retriever: Retriever,
    cfg: dict[str, Any],
    client: OpenRouterClient | None,
    judge: OpenRouterClient | None,
) -> dict[str, Any]:
    description = str(item["description"]).strip()
    hits, probes = gather_context(retriever, description, cfg)
    expected = [str(label) for label in item.get("expected_context") or []]
    present = [str(row.get("citation_label") or "") for row in hits]
    found = [
        label
        for label in expected
        if any(label_matches(label, actual) for actual in present)
    ]
    missing = [label for label in expected if label not in found]

    record: dict[str, Any] = {
        "id": item["id"],
        "kind": "audit",
        "trap": item.get("trap", ""),
        "description_chars": len(description),
        "probes": probes,
        "hits": present,
        "expected": expected,
        "missing": missing,
        "coverage": (len(found) / len(expected)) if expected else None,
        "expect_status": str(item.get("expect_status", "either")),
    }
    if client is None:
        return record

    try:
        result = audit_description(description, retriever, client, cfg=cfg)
    except (LLMUnavailable, ValueError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["retryable"] = isinstance(exc, LLMUnavailable)
        return record

    record.update(
        {
            "status": result.status,
            "attempts": result.attempts,
            "warnings": result.warnings,
        }
    )
    record["status_correct"] = (
        record["expect_status"] == "either" or result.status == record["expect_status"]
    )

    report = result.report
    if report is None:
        record["error"] = result.error or "no valid report"
        return record

    record["report"] = report.model_dump()
    report_text = " ".join(
        [report.summary]
        + [f"{finding.requirement} {finding.action}" for finding in report.findings]
        + list(report.limitations)
    ).lower()
    asked = " ".join(
        f"{question.question} {question.why_it_matters}"
        for question in report.clarifying_questions
    ).lower()

    groups = item.get("must_ask") or []
    asked_hits = [any(str(alt).lower() in asked for alt in group) for group in groups]
    record["must_ask_total"] = len(groups)
    record["must_ask_hits"] = sum(asked_hits)
    record["must_ask_missing"] = [
        group for group, ok in zip(groups, asked_hits) if not ok
    ]
    record["forbidden_hits"] = [
        phrase
        for phrase in (item.get("forbidden_phrases") or [])
        if str(phrase).lower() in report_text
    ]
    dropped = sum(1 for warn in result.warnings if "dropped - none of its cited" in warn)
    removed = sum(
        1 for warn in result.warnings if "removed citation(s) not in the retrieved text" in warn
    )
    record["citations_kept"] = sum(len(finding.citations) for finding in report.findings)
    record["citations_dropped"] = dropped
    record["citations_removed"] = removed
    record["audit_citation_clean"] = dropped == 0 and removed == 0

    if judge is not None:
        record.update(judge_audit(judge, description, hits, report))
    return record


# --- metrics ----------------------------------------------------------------

METRIC_ORDER = (
    "qa_items",
    "qa_answered",
    "retrieval_items",
    "hit_at_k",
    "hit_at_1",
    "refusal_accuracy",
    "citation_validity",
    "fully_backed",
    "faithfulness",
    "audit_items",
    "audit_coverage",
    "audit_status",
    "audit_must_ask",
    "audit_forbidden_clean",
    "audit_citation_clean",
    "audit_grounded",
    "errors",
)


def mean(values: Iterable[Any]) -> float | None:
    kept = [float(value) for value in values if value is not None]
    return (sum(kept) / len(kept)) if kept else None


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    qa = [row for row in records if row.get("kind") == "qa"]
    audit = [row for row in records if row.get("kind") == "audit"]
    retrieval = [row for row in qa if row.get("retrieval_scored")]
    checks = [row for row in qa if row.get("citation_checks")]
    judged = [row for row in qa if row.get("faithful") is not None]
    answered = [row for row in qa if row.get("status") in ("answered", "unverified")]
    audit_scored = [row for row in audit if row.get("coverage") is not None]

    backed = sum(int(row.get("citation_backed") or 0) for row in checks)
    total_checks = sum(int(row.get("citation_checks") or 0) for row in checks)
    must_hits = sum(int(row.get("must_ask_hits") or 0) for row in audit)
    must_total = sum(int(row.get("must_ask_total") or 0) for row in audit)

    return {
        "qa_items": len(qa),
        "qa_answered": len(answered),
        "retrieval_items": len(retrieval),
        "hit_at_k": mean(row.get("hit@k") for row in retrieval),
        "hit_at_1": mean(row.get("hit@1") for row in retrieval),
        "refusal_accuracy": mean(
            row.get("refusal_correct") for row in qa if "refusal_correct" in row
        ),
        "citation_validity": (backed / total_checks) if total_checks else None,
        "citation_backed": backed,
        "citation_checks": total_checks,
        "fully_backed": mean(row.get("fully_backed") for row in answered),
        "faithfulness": mean(row.get("faithful") for row in judged),
        "judged": len(judged),
        "audit_items": len(audit),
        "audit_coverage": mean(row.get("coverage") for row in audit_scored),
        "audit_status": mean(
            row.get("status_correct") for row in audit if row.get("status_correct") is not None
        ),
        "audit_must_ask": (must_hits / must_total) if must_total else None,
        "audit_must_ask_hits": must_hits,
        "audit_must_ask_total": must_total,
        "audit_forbidden_clean": mean(
            0.0 if row.get("forbidden_hits") else 1.0
            for row in audit
            if row.get("status")
        ),
        "audit_citation_clean": mean(
            1.0 if row.get("audit_citation_clean") else 0.0
            for row in audit
            if row.get("audit_citation_clean") is not None
        ),
        "audit_grounded": mean(row.get("grounded") for row in audit),
        "errors": sum(1 for row in records if row.get("error")),
        "deferred": sum(1 for row in records if row.get("retryable")),
    }


def pct(value: float | None) -> str:
    return "  n/a" if value is None else f"{100 * value:5.1f}%"


def format_summary(
    model: str, summary: dict[str, Any], top_k: int, judge_label: str
) -> str:
    lines = [
        f"=== {model}",
        f"    judge: {judge_label}",
        f"    Q&A items ....................... {summary['qa_items']:>3}  "
        f"(answered {summary['qa_answered']})",
        f"    retrieval hit@{top_k} ................. {pct(summary['hit_at_k'])}"
        f"  ({summary['retrieval_items']} scored)",
        f"    retrieval hit@1 ................. {pct(summary['hit_at_1'])}",
        f"    refusal accuracy ................ {pct(summary['refusal_accuracy'])}",
        f"    citation validity ............... {pct(summary['citation_validity'])}"
        f"  ({summary['citation_backed']}/{summary['citation_checks']} citations backed)",
        f"    answers fully backed ............ {pct(summary['fully_backed'])}",
        f"    LLM-judge faithfulness .......... {pct(summary['faithfulness'])}"
        f"  ({summary['judged']} judged)",
        f"    audit items ..................... {summary['audit_items']:>3}",
        f"    audit context coverage .......... {pct(summary['audit_coverage'])}",
        f"    audit expected status ........... {pct(summary['audit_status'])}",
        f"    audit clarifying coverage ....... {pct(summary['audit_must_ask'])}"
        f"  ({summary['audit_must_ask_hits']}/{summary['audit_must_ask_total']} required topics)",
        f"    audit forbidden content clean ... {pct(summary['audit_forbidden_clean'])}",
        f"    audit citation clean ............ {pct(summary['audit_citation_clean'])}",
        f"    audit judge grounded ............ {pct(summary['audit_grounded'])}",
        f"    harness errors .................. {summary['errors']:>3}",
        f"    deferred by 429/5xx ............. {summary['deferred']:>3}"
        "  (kept, retried on the next run)",
    ]
    return "\n".join(lines)


# --- failures report --------------------------------------------------------


def build_failures(
    golden: list[dict[str, Any]],
    models: list[str],
    per_model: dict[str, list[dict[str, Any]]],
    meta: dict[str, Any],
) -> str:
    by_id = {str(item["id"]): item for item in golden}
    lines = [
        "# Evaluation failures",
        "",
        f"Run: {meta['run_at']}  |  corpus snapshot: {meta['retrieved_at']}  |  "
        f"top k: {meta['top_k']}  |  judge: {meta['judge'] or 'disabled'}",
        "",
        "Every golden item carries `needs_human_review: true`. A row below is a "
        "candidate defect, not a proven one: read the answer and the provision "
        "before changing a prompt, a weight or the expectation. Retrieval success "
        "does not imply answer correctness, and the judge is a model, not a lawyer.",
        "",
    ]
    if not models:
        lines.append(
            "_Retrieval-only run: no model was called, so model-dependent "
            "sections are absent. Use `--offline` for this view._"
        )
        return "\n".join(lines) + "\n"

    for model in models:
        records = per_model.get(model) or []
        summary = summarise(records)
        qa = [row for row in records if row.get("kind") == "qa"]
        audit = [row for row in records if row.get("kind") == "audit"]
        lines.append(f"## {model}")
        lines.append("")
        lines.append(
            f"hit@{meta['top_k']} {pct(summary['hit_at_k'])} · "
            f"refusal {pct(summary['refusal_accuracy'])} · "
            f"citation validity {pct(summary['citation_validity'])} · "
            f"faithfulness {pct(summary['faithfulness'])} · "
            f"audit status {pct(summary['audit_status'])} · "
            f"errors {summary['errors']}"
        )
        lines.append("")

        misses = [row for row in qa if row.get("retrieval_scored") and not row.get("hit@k")]
        if misses:
            lines += [
                f"### Retrieval misses (expected provision not in the top {meta['top_k']})",
                "",
                "| id | trap | expected | rank | top 3 returned |",
                "| --- | --- | --- | --- | --- |",
            ]
            for row in misses:
                item = by_id.get(str(row["id"]), {})
                lines.append(
                    f"| {row['id']} | {item.get('trap') or '-'} | "
                    f"{' / '.join(row.get('expected') or [])} | "
                    f"{row.get('rank') if row.get('rank') is not None else 'not found'} | "
                    f"{' / '.join((row.get('top') or [])[:3])} |"
                )
            lines.append("")

        refusal_errors = [
            row for row in qa if "refusal_correct" in row and not row.get("refusal_correct")
        ]
        if refusal_errors:
            lines += ["### Refusal errors", ""]
            for row in refusal_errors:
                expected = "refuse" if row.get("expect_refusal") else "answer"
                lines.append(
                    f"- **{row['id']}** expected to {expected}, got `{row.get('status')}`. "
                    f"Q: {row.get('question')}"
                )
                if row.get("answer"):
                    lines.append(f"  - answer: {str(row['answer'])[:400]}")
                if row.get("warnings"):
                    lines.append(f"  - warnings: {' '.join(row['warnings'])[:300]}")
            lines.append("")

        citation_errors = [
            row
            for row in qa
            if row.get("status") in ("answered", "unverified") and not row.get("fully_backed")
        ]
        if citation_errors:
            lines += ["### Citation problems (an answer without fully backed citations)", ""]
            for row in citation_errors:
                lines.append(
                    f"- **{row['id']}** backed={row.get('citation_backed')} "
                    f"unbacked={row.get('citation_unbacked')} status={row.get('status')}"
                )
                if row.get("answer"):
                    lines.append(f"  - answer: {str(row['answer'])[:400]}")
                if row.get("warnings"):
                    lines.append(f"  - warnings: {' '.join(row['warnings'])[:300]}")
            lines.append("")

        faith_errors = [row for row in qa if row.get("faithful") is False]
        if faith_errors:
            lines += ["### Judge: unsupported claims", ""]
            for row in faith_errors:
                lines.append(
                    f"- **{row['id']}** {row.get('faith_reason') or ''} "
                    f"(trap: {by_id.get(str(row['id']), {}).get('trap') or '-'})"
                )
                if row.get("answer"):
                    lines.append(f"  - answer: {str(row['answer'])[:400]}")
            lines.append("")

        judge_errors = [
            row
            for row in records
            if row.get("judge_error") or row.get("error")
        ]
        if judge_errors:
            lines += ["### Harness and judge errors", ""]
            for row in judge_errors:
                reason = row.get("error") or row.get("judge_error")
                lines.append(f"- **{row['id']}**: {str(reason)[:300]}")
            lines.append("")

        coverage_misses = [row for row in audit if row.get("missing")]
        if coverage_misses:
            lines += ["### Audit: expected provisions missing from the context", ""]
            for row in coverage_misses:
                lines.append(
                    f"- **{row['id']}** missing: {', '.join(row['missing'])}  "
                    f"(context had {len(row.get('hits') or [])} chunks)"
                )
            lines.append("")

        audit_status = [
            row
            for row in audit
            if row.get("status_correct") is False
        ]
        if audit_status:
            lines += ["### Audit: unexpected status", ""]
            for row in audit_status:
                lines.append(
                    f"- **{row['id']}** expected `{row.get('expect_status')}`, "
                    f"got `{row.get('status')}`"
                )
            lines.append("")

        must_missing = [row for row in audit if row.get("must_ask_missing")]
        if must_missing:
            lines += ["### Audit: required clarifying questions not asked", ""]
            for row in must_missing:
                groups = [" / ".join(group) for group in row["must_ask_missing"]]
                lines.append(f"- **{row['id']}**: {'; '.join(groups)}")
            lines.append("")

        forbidden = [row for row in audit if row.get("forbidden_hits")]
        if forbidden:
            lines += ["### Audit: forbidden content present", ""]
            for row in forbidden:
                lines.append(f"- **{row['id']}**: {', '.join(row['forbidden_hits'])}")
            lines.append("")

        audit_citations = [
            row
            for row in audit
            if row.get("audit_citation_clean") is False
            or not row.get("citations_kept")
        ]
        if audit_citations:
            lines += ["### Audit: citation problems", ""]
            for row in audit_citations:
                lines.append(
                    f"- **{row['id']}** kept={row.get('citations_kept')} "
                    f"dropped_findings={row.get('citations_dropped')} "
                    f"removed_labels={row.get('citations_removed')}"
                )
            lines.append("")

        audit_grounded = [
            row for row in audit if row.get("grounded") is False
        ]
        if audit_grounded:
            lines += ["### Audit judge: ungrounded or assumed facts", ""]
            for row in audit_grounded:
                lines.append(
                    f"- **{row['id']}** {row.get('judge_reason') or ''} "
                    f"(trap: {by_id.get(str(row['id']), {}).get('trap') or '-'})"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


# --- persistence ------------------------------------------------------------


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def records_path(model: str) -> Path:
    return RESULTS_DIR / f"{slug(model)}.jsonl"


def load_records(model: str) -> dict[str, dict[str, Any]]:
    path = records_path(model)
    if not path.exists():
        return {}
    cached: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("id"):
                cached[str(record["id"])] = record
    return cached


def append_record(model: str, record: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with records_path(model).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- CLI --------------------------------------------------------------------


def pick_judge(cfg: dict[str, Any], used: list[str], explicit: str | None) -> str:
    if explicit:
        return explicit
    # Judge candidates first: models that answered short prompts reliably when
    # measured. The curated fallback list is ranked for answering, not judging;
    # nvidia/nemotron-3.5-lightning in particular spends ~550 reasoning tokens
    # on a one-line reply and returns empty or truncated judge JSON.
    for model in cfg["llm"].get("judge_fallback") or []:
        if model not in used:
            return model
    for model in cfg["llm"]["model_fallback"]:
        if model not in used:
            return model
    return used[0] if used else str(cfg["llm"]["model_fallback"][0])


def main(argv: Iterable[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate the legal RAG auditor.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--golden", default=None, help="default: paths.eval_golden")
    parser.add_argument("--failures", default=None, help="default: paths.eval_failures")
    parser.add_argument("--models", default=None, help="comma-separated free model ids")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--offline", action="store_true", help="retrieval only, no model calls")
    parser.add_argument("--report-only", action="store_true", help="re-score cached results")
    parser.add_argument("--fresh", action="store_true", help="ignore cached results")
    parser.add_argument("--only", choices=["qa", "audit", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="max items per kind")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between model calls")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_config(args.config)
    load_env()
    golden_path = args.golden or cfg["paths"]["eval_golden"]
    failures_path = Path(args.failures or cfg["paths"]["eval_failures"])
    golden = load_golden(golden_path)
    top_k = int(cfg["retrieval"]["top_k"])
    run_at = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    items = [item for item in golden if args.only == "all" or item["type"] == args.only]
    if args.limit:
        bounded: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for item in items:
            kind = str(item["type"])
            if counts.get(kind, 0) >= args.limit:
                continue
            counts[kind] = counts.get(kind, 0) + 1
            bounded.append(item)
        items = bounded

    qa_count = sum(1 for item in golden if item["type"] == "qa")
    audit_count = sum(1 for item in golden if item["type"] == "audit")
    traps = sum(1 for item in golden if item.get("trap"))
    print(
        f"golden set: {qa_count} Q&A + {audit_count} audit = {len(golden)} items, "
        f"{traps} flagged traps, all needs_human_review"
    )

    retriever = Retriever(args.config)

    if args.offline:
        records: list[dict[str, Any]] = []
        for index, item in enumerate(items, start=1):
            if item["type"] == "qa":
                record = run_qa(item, retriever, cfg, top_k, None, None)
            else:
                record = run_audit(item, retriever, cfg, None, None)
            records.append(record)
            if item["type"] == "qa" and record.get("retrieval_scored"):
                marker = f"rank {record['rank']}" if record.get("hit@k") else "MISS"
                print(f"  [{index}/{len(items)}] {record['id']} {marker}")
            elif item["type"] == "qa":
                print(f"  [{index}/{len(items)}] {record['id']} refusal item (no expected provision)")
            elif item["type"] == "audit":
                coverage = record.get("coverage")
                shown = "n/a" if coverage is None else f"{100 * coverage:.0f}%"
                print(f"  [{index}/{len(items)}] {record['id']} context {shown}")
        summary = summarise(records)
        print()
        print(
            f"retrieval only (no model calls, no API key)\n"
            f"  Q&A hit@{top_k} ...................... {pct(summary['hit_at_k'])}"
            f"  ({summary['retrieval_items']} scored)\n"
            f"  Q&A hit@1 ...................... {pct(summary['hit_at_1'])}\n"
            f"  audit context coverage ......... {pct(summary['audit_coverage'])}"
        )
        misses = [
            row
            for row in records
            if row.get("kind") == "qa" and row.get("retrieval_scored") and not row.get("hit@k")
        ]
        if misses:
            print("\nretrieval misses (expected provision not in the context):")
            for row in misses:
                trap = f"  [{row['trap']}]" if row.get("trap") else ""
                print(
                    f"  {row['id']}: expected {' / '.join(row['expected'])}; got "
                    f"{' / '.join((row.get('top') or [])[:3])}{trap}"
                )
        audit_misses = [row for row in records if row.get("kind") == "audit" and row.get("missing")]
        if audit_misses:
            print("\naudit context misses:")
            for row in audit_misses:
                print(f"  {row['id']}: missing {', '.join(row['missing'])}")
        print(
            "\nNo answers were generated, so citation validity, refusal accuracy and "
            "faithfulness are not measured in this mode."
        )
        # The retrieval misses are the tuning list, so they are written even when
        # no model ran; the model-dependent sections are simply absent.
        offline_label = "retrieval-only (no model calls)"
        failures_path.parent.mkdir(parents=True, exist_ok=True)
        failures_path.write_text(
            build_failures(
                golden,
                [offline_label],
                {offline_label: records},
                {
                    "run_at": run_at,
                    "retrieved_at": str(cfg["corpus"]["retrieved_at"]),
                    "top_k": top_k,
                    "judge": None,
                },
            ),
            encoding="utf-8",
        )
        print(f"retrieval failures and traps written to {failures_path}")
        return 0

    if args.models:
        models = [model.strip() for model in args.models.split(",") if model.strip()]
    else:
        models = list(cfg["llm"]["model_fallback"][:2])
    judge_model = pick_judge(cfg, models, args.judge_model)
    judge_label = "disabled" if args.no_judge else judge_model

    per_model: dict[str, list[dict[str, Any]]] = {}
    for model in models:
        cached = {} if args.fresh else load_records(model)
        if args.report_only:
            if not cached:
                print(f"[{model}] no cached results at {records_path(model)}; skipped")
                continue
            per_model[model] = [
                cached[str(item["id"])] for item in items if str(item["id"]) in cached
            ]
            print(f"[{model}] re-scored {len(per_model[model])} cached items")
            continue

        try:
            client = OpenRouterClient(cfg, forced_model=model, pin_model=True)
        except LLMUnavailable as exc:
            print(f"[eval] {exc}", file=sys.stderr)
            print("[eval] Set OPENROUTER_API_KEY in .env, or run: python eval.py --offline")
            return 2

        judge: OpenRouterClient | None = None
        if not args.no_judge:
            try:
                judge = (
                    client
                    if judge_model == model
                    else OpenRouterClient(cfg, forced_model=judge_model, pin_model=True)
                )
            except LLMUnavailable as exc:
                print(f"[eval] judge unavailable ({exc}); continuing without it", file=sys.stderr)

        records: list[dict[str, Any]] = []
        for index, item in enumerate(items, start=1):
            cached_record = cached.get(str(item["id"]))
            if cached_record is not None and not cached_record.get("retryable"):
                records.append(cached_record)
                continue
            if item["type"] == "qa":
                record = run_qa(item, retriever, cfg, top_k, client, judge)
            else:
                record = run_audit(item, retriever, cfg, client, judge)
            records.append(record)
            append_record(model, record)
            status = record.get("error") or record.get("status") or "retrieved"
            print(f"  [{index}/{len(items)}] {model} {record['id']}: {status}")
            if args.pause:
                time.sleep(args.pause)
        per_model[model] = records

    summaries = {model: summarise(records) for model, records in per_model.items()}
    print()
    for model, summary in summaries.items():
        print(format_summary(model, summary, top_k, judge_label))
        print()
    print(
        "hit@k measures retrieval alone; citation validity measures provenance, "
        "not correct reading; the judge is a model. Every item needs human review."
    )

    failures_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.write_text(
        build_failures(
            golden,
            list(per_model),
            per_model,
            {
                "run_at": run_at,
                "retrieved_at": str(cfg["corpus"]["retrieved_at"]),
                "top_k": top_k,
                "judge": None if args.no_judge else judge_model,
            },
        ),
        encoding="utf-8",
    )
    print(f"failures and traps written to {failures_path}")

    if args.json:
        print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
