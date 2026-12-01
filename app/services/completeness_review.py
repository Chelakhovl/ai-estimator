"""Missing-work review: does the quote leave out something a competent estimator would expect?

Two layers. A built-in checklist (plain keyword rules, no model) catches the omissions that cost contractors money
most often: a bathroom without waterproofing, strip-out with no waste, new boarding with no plastering, electrics with no
certificate. When a model is configured it reads the same lines and may add findings the checklist cannot see; it is
told what the checklist already found and must not repeat it.

The review never prices anything and never changes the quote: it only points at lines and describes work that is
not there. Findings refer to lines by their position in the quote, which the service checks before returning them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from time import perf_counter

from app.config import settings
from app.schemas import (
    CompletenessFinding,
    CompletenessItem,
    CompletenessRequest,
    CompletenessResponse,
    LLMCompletenessOutput,
)
from app.services.retry import call_with_request_retries

logger = logging.getLogger(__name__)

MAX_FINDINGS = 10
MAX_RELATED = 6
MIN_LINES_FOR_GENERAL_CHECKS = 3


@dataclass(frozen=True)
class Rule:
    key: str
    severity: str
    title: str
    message: str
    suggested_work: str
    trigger: re.Pattern[str]  # lines that make the rule apply
    covered_by: re.Pattern[str]  # a line anywhere in the quote that already covers it
    needs_lines: int = (
        1  # the rule only applies to a quote with at least this many lines
    )


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


RULES: tuple[Rule, ...] = (
    Rule(
        "wet-area-waterproofing",
        "warning",
        "Wet area without waterproofing",
        "There is bathroom, shower or toilet work but no line for waterproofing (tanking). Tiling on an unsealed wet "
        "area is a common cause of leaks and call-backs.",
        "Waterproofing (tanking) to the wet-area floor and walls",
        _rx(r"bathroom|shower|\bbath\b|wet ?room|toilet|\bwc\b|vanity"),
        _rx(r"tanking|water ?proof|waterproofing|membrane"),
    ),
    Rule(
        "waste-removal",
        "warning",
        "Strip-out with no waste removal",
        "The quote removes or demolishes things but has no line for skips, waste or disposal. Waste handling is a real "
        "cost that is easy to forget until the work starts.",
        "Skip hire and waste removal",
        _rx(r"strip|remov|demoli|rip out|knock (?:down|out)"),
        _rx(r"skip|waste|dispos|rubbish|cart away|carted away|muck"),
    ),
    Rule(
        "new-boarding-finish",
        "warning",
        "New boarding with no plastering",
        "Plasterboard, stud walls or dry lining are in the quote but nothing finishes them (skim, tape and joint).",
        "Skim or tape and joint to the new boarding",
        _rx(
            r"stud wall|partition|plasterboard|p/board|board up|dot ?(?:&|and) ?dub|dry ?lining|ceiling board"
        ),
        _rx(r"plaster|skim|tape (?:&|and) joint|jointing"),
    ),
    Rule(
        "plaster-no-decoration",
        "info",
        "Plastering with no decoration",
        "Walls or ceilings are plastered but no line paints or papers them. Check the client expects them left as plaster.",
        "Preparation and painting to the plastered surfaces",
        _rx(r"plaster|skim"),
        _rx(r"paint|decorat|mist coat|lining paper|wall ?paper"),
    ),
    Rule(
        "electrical-certificate",
        "info",
        "Electrics with no testing or certificate",
        "There is electrical work but no line for testing and a certificate. Building control and insurers usually expect one.",
        "Electrical testing and certification",
        _rx(
            r"socket|switch|light|cable|fuse board|consumer unit|rewir|wiring|electric"
        ),
        _rx(r"certificat|eicr|testing|test (?:&|and)|part ?p\b|inspection"),
    ),
    Rule(
        "heating-commissioning",
        "info",
        "Heating work with no commissioning",
        "Boiler, radiator or heating work is in the quote but nothing covers flushing, pressure testing or commissioning.",
        "Heating system flush, pressure test and commissioning",
        _rx(r"boiler|radiator|central heating|cylinder|under ?floor heating|\bufh\b"),
        _rx(r"commission|certificat|pressure test|gas safe|balanc|flush|power ?wash"),
    ),
    Rule(
        "kitchen-connections",
        "info",
        "Kitchen fitted with no plumbing or electrical connections",
        "Kitchen units or worktops are fitted but no line connects the sink, appliances or hob.",
        "Plumbing and electrical connections for the kitchen",
        _rx(r"kitchen (?:unit|fitting|refit|install)|worktop"),
        _rx(r"sink|plumb|connect|dish ?washer|\bhob\b|\boven\b|appliance"),
    ),
    Rule(
        "surface-protection",
        "info",
        "No protection of finished surfaces",
        "Finishing work is in the quote but no line protects floors, stairs or furniture while it is done.",
        "Floor and furniture protection",
        _rx(r"paint|decorat|plaster|laminate|carpet|floor|tiling"),
        _rx(r"protect|dust ?sheet|cover (?:furniture|floor)"),
        needs_lines=MIN_LINES_FOR_GENERAL_CHECKS,
    ),
    Rule(
        "site-set-up",
        "info",
        "No site set-up, welfare or health & safety line",
        "A job of this size usually carries a line for site set-up, welfare and health & safety.",
        "Site set-up, welfare and health & safety",
        _rx(r".+"),
        _rx(r"site set|set up|welfare|health ?(?:&|and) ?safety|\bh&s\b|preliminar"),
        needs_lines=8,
    ),
    Rule(
        "final-clean",
        "info",
        "No cleaning allowance",
        "Nothing in the quote covers cleaning during or after the work.",
        "Daily and final clean",
        _rx(r".+"),
        _rx(r"clean"),
        needs_lines=MIN_LINES_FOR_GENERAL_CHECKS,
    ),
)


def _text(item: CompletenessItem) -> str:
    return f"{item.name} {item.group}".strip()


def _rules_review(request: CompletenessRequest) -> list[CompletenessFinding]:
    items = request.items
    texts = [(item, _text(item)) for item in items]
    findings: list[CompletenessFinding] = []
    for rule in RULES:
        if len(items) < rule.needs_lines:
            continue
        triggering = [
            item.display_index for item, text in texts if rule.trigger.search(text)
        ]
        if not triggering:
            continue
        if any(rule.covered_by.search(text) for _item, text in texts):
            continue
        findings.append(
            CompletenessFinding(
                severity=rule.severity,  # type: ignore[arg-type]
                title=rule.title,
                message=rule.message,
                related_indices=[]
                if rule.trigger.pattern == ".+"
                else triggering[:MAX_RELATED],
                suggested_work=rule.suggested_work,
            )
        )
    return findings


def _system_prompt() -> str:
    return """You review the line items of a quote from a UK interior refurbishment contractor and say what is likely MISSING.

You are given a numbered table of the quote's lines (no prices) and the checks already made by a built-in checklist.
List only further omissions or inconsistencies that a competent estimator would expect to see covered and that no line
covers. Rules:
- Be conservative. If a line plainly covers something, do not flag it. If you are unsure, leave it out.
- Never repeat a finding the checklist already made.
- Never talk about prices, margins or quantities being too high or low.
- Do not invent lines or numbers: related_indices must be "#" values from the table.
- severity is "warning" when leaving it out would probably cost money or cause a defect, otherwise "info".
- title is short (under 10 words). message is one or two plain sentences saying what is missing and why it matters.
- suggested_work is a short description of the line to add, or an empty string.
- At most 6 findings. Return an empty list when nothing else is missing."""


def _user_message(
    request: CompletenessRequest, already: list[CompletenessFinding]
) -> str:
    lines = [
        f"Project type: {request.project_type or 'not stated'}",
        "",
        "| # | Work | Section | Area | Qty | Unit |",
        "|---|---|---|---|---|---|",
    ]
    for item in request.items:
        lines.append(
            f"| {item.display_index} | {item.name} | {item.group or '-'} | {item.area or '-'} | {item.quantity or '-'} | {item.unit or '-'} |"
        )
    lines.append("")
    if already:
        lines.append(
            "Already found by the checklist (do not repeat): "
            + "; ".join(f.title for f in already)
        )
    else:
        lines.append("The checklist found nothing.")
    return "\n".join(lines)


def _clean_llm_findings(
    findings: list[CompletenessFinding],
    request: CompletenessRequest,
    already: list[CompletenessFinding],
) -> list[CompletenessFinding]:
    """Keep only findings that make sense: real line numbers, a title and a message, and nothing the checklist said."""
    valid_indices = {item.display_index for item in request.items}
    seen = {finding.title.strip().lower() for finding in already}
    cleaned: list[CompletenessFinding] = []
    for finding in findings:
        title = finding.title.strip()[:120]
        message = finding.message.strip()[:600]
        if not title or not message or title.lower() in seen:
            continue
        seen.add(title.lower())
        cleaned.append(
            CompletenessFinding(
                severity=finding.severity,
                title=title,
                message=message,
                related_indices=[
                    i for i in finding.related_indices if i in valid_indices
                ][:MAX_RELATED],
                suggested_work=finding.suggested_work.strip()[:200],
            )
        )
    return cleaned


def _llm_findings(
    request: CompletenessRequest, already: list[CompletenessFinding]
) -> list[CompletenessFinding]:
    from openai import OpenAI

    client = OpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=3,
    )
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": _user_message(request, already)},
    ]

    def _call() -> LLMCompletenessOutput | None:
        responses_api = getattr(client, "responses", None)
        if callable(getattr(responses_api, "parse", None)):
            response = client.responses.parse(
                model=settings.openai_model,
                input=messages,
                text_format=LLMCompletenessOutput,
                temperature=0,
            )
            return getattr(response, "output_parsed", None)
        response = client.beta.chat.completions.parse(
            model=settings.openai_model,
            messages=messages,
            response_format=LLMCompletenessOutput,
            temperature=0,
        )
        return response.choices[0].message.parsed if response.choices else None

    parsed = call_with_request_retries(_call, label="completeness review LLM")
    if parsed is None:
        raise ValueError("Model returned no structured output.")
    return _clean_llm_findings(parsed.findings, request, already)


def review_completeness(request: CompletenessRequest) -> CompletenessResponse:
    checked = len(request.items)
    if checked == 0:
        return CompletenessResponse(findings=[], service_mode="rules", checked_lines=0)
    findings = _rules_review(request)
    if not (settings.openai_api_key and settings.openai_model):
        return CompletenessResponse(
            findings=findings[:MAX_FINDINGS],
            service_mode="rules",
            checked_lines=checked,
        )
    started = perf_counter()
    try:
        extra = _llm_findings(request, findings)
    except Exception as exc:  # a failed model call must not hide the checklist, and must say it was the model that failed
        logger.warning("completeness review LLM failed (%s): checklist only", exc)
        return CompletenessResponse(
            findings=findings[:MAX_FINDINGS],
            service_mode="mock-fallback",
            checked_lines=checked,
        )
    logger.info(
        "completeness review: %d checklist + %d model findings in %sms",
        len(findings),
        len(extra),
        int((perf_counter() - started) * 1000),
    )
    return CompletenessResponse(
        findings=[*findings, *extra][:MAX_FINDINGS],
        service_mode="real",
        checked_lines=checked,
    )
