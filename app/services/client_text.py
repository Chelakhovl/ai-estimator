"""Drafts of the words a client reads in a quote: the cover paragraph, what is included, the working assumptions.

The writer sees what is being done (line names, sections, areas, units), never a price, and writes plain UK English in
a contractor's voice. Whatever it writes is cleaned before it is returned: a sentence or line that carries a price, an
internal pricing word or one of the house-style banned words (the client document check would refuse them) is dropped.
Without a model the text is assembled from the quote's own sections; if the model fails the same text is returned and
the response says so. The person always reads and edits the draft before it goes anywhere.
"""

from __future__ import annotations

import logging
import re

from app.config import settings
from app.schemas import ClientTextRequest, ClientTextResponse, LLMClientTextOutput
from app.services.retry import call_with_request_retries

logger = logging.getLogger(__name__)

MAX_LINES = 10
MAX_LINE = 140
MAX_COVER = 900

# What a client document must not say (mirrors the export check): internal pricing words, shorthand, house-style bans.
BANNED = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bmark[\s-]?up\b",
        r"\buplift\b",
        r"\bprofit\b",
        r"\bmargin\b",
        r"\bpackage\b",
        r"\bsundries\b",
        r"\bn/a\b",
        r"\bincl\.",
        r"\bfor example\b",
        r"\be\.g\.",
        r"\bnot available\b",
        r"\blabour only\b",
        r"(?<!budget )(?<!provisional )\ballowance\b",
    )
)
PRICE = re.compile(
    r"£|\bGBP\b|\b\d[\d,]*(?:\.\d+)?\s?(?:%|per cent|pounds?)\b", re.IGNORECASE
)


def _dirty(text: str) -> bool:
    return bool(PRICE.search(text)) or any(pattern.search(text) for pattern in BANNED)


def _clean_lines(raw: str) -> list[str]:
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if line and not _dirty(line):
            lines.append(line[:MAX_LINE].rstrip(" ;,"))
    seen: set[str] = set()
    unique = [
        line for line in lines if not (line.lower() in seen or seen.add(line.lower()))
    ]
    return unique[:MAX_LINES]


def _clean_paragraph(raw: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(raw.split()))
    kept = [sentence for sentence in sentences if sentence and not _dirty(sentence)]
    return " ".join(kept)[:MAX_COVER].strip()


def clean_draft(kind: str, raw: str) -> str:
    return _clean_paragraph(raw) if kind == "cover" else "\n".join(_clean_lines(raw))


def _sections(request: ClientTextRequest) -> list[str]:
    seen: dict[str, None] = {}
    for item in request.items:
        name = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", item.group or "").strip()
        if (
            name
            and name.lower() not in ("internal", "preliminaries")
            and not _dirty(name)
        ):
            seen.setdefault(name, None)
    return list(seen)


def _mentions(request: ClientTextRequest, pattern: str) -> bool:
    rx = re.compile(pattern, re.IGNORECASE)
    return any(rx.search(f"{item.name} {item.group}") for item in request.items)


def _rules_text(request: ClientTextRequest) -> str:
    sections = _sections(request)
    if request.kind == "includes":
        lines = sections or [
            item.name for item in request.items if not _dirty(item.name)
        ]
        return "\n".join(line[:MAX_LINE] for line in lines[:MAX_LINES])
    if request.kind == "assumptions":
        lines = [
            "The works are carried out with vacant possession and clear access to the areas being worked on.",
            "Water and electricity are available on site throughout.",
            "Parking for the team's vehicles is available at or near the property.",
            "Anything found once surfaces are opened up, such as hidden defects or damp, is agreed with you before we continue.",
        ]
        if _mentions(request, r"strip|demoli|remov"):
            lines.append(
                "Any asbestos found during the strip-out is dealt with separately by a licensed contractor."
            )
        if _mentions(request, r"electric|socket|light|wiring|fuse"):
            lines.append(
                "Electrical work is tested and a certificate is provided on completion."
            )
        if _mentions(request, r"boiler|radiator|heating|plumb"):
            lines.append(
                "Plumbing and heating work is tested and commissioned before handover."
            )
        return "\n".join(lines[:MAX_LINES])
    where = f" at {request.property_address}" if request.property_address else ""
    greeting = (
        f"Dear {request.client_name}, thank you" if request.client_name else "Thank you"
    )
    scope = ""
    if sections:
        scope = (
            " It covers "
            + ", ".join(s.lower() for s in sections[:-1])
            + (" and " if len(sections) > 1 else "")
            + sections[-1].lower()
            + "."
        )
    project = request.project_type or "your project"
    return f"{greeting} for the opportunity to quote for {project}{where}.{scope} The schedule that follows sets out each part of the work and what is included."


KIND_BRIEF = {
    "cover": (
        "Write the short opening paragraph of a quotation (2 to 4 sentences, one paragraph, under 700 characters). Thank the "
        "client, say what the quotation covers in plain terms, and say the schedule that follows sets out the detail."
    ),
    "includes": (
        "Write the list of what this quotation includes: one short line per item (under 12 words), at most 10 lines, "
        "grouped by trade or area as a client would think of the work. One item per line, no bullets or numbering."
    ),
    "assumptions": (
        "Write the working assumptions behind this quotation: the conditions its price depends on, one short sentence per "
        "line, at most 6 lines, no bullets or numbering. They are NOT a description of the work: never restate the quote "
        "lines. Cover only conditions that really apply to this scope, such as access, services on site, vacant "
        "possession, parking, hidden conditions found when surfaces are opened up, certification, and decisions the "
        "client still has to make."
    ),
}


def _system_prompt(kind: str) -> str:
    return f"""You write the client-facing words of a quotation for a UK interior refurbishment contractor.

{KIND_BRIEF[kind]}

Rules:
- Plain British English, in the contractor's voice ("we"), friendly and professional, no jargon, no marketing language.
- Use only what is in the list of quote lines. Never invent work, products, brands, dates or promises.
- Never mention money, prices, percentages, margins, mark-up, profit or allowances.
- Do not use these words or shorthand: package, sundries, n/a, incl., for example, e.g., not available, labour only.
- Return only the text in the "text" field."""


def _user_message(request: ClientTextRequest) -> str:
    lines = [
        f"Project type: {request.project_type or 'not stated'}",
        f"Property: {request.property_address or 'not stated'}",
        f"Client: {request.client_name or 'not stated'}",
        f"Company: {request.company_name or 'not stated'}",
        "",
        "Quote lines (work, section, area, quantity):",
    ]
    for item in request.items[:120]:
        lines.append(
            f"- {item.name} | {item.group or '-'} | {item.area or '-'} | {item.quantity or '-'} {item.unit or ''}".rstrip()
        )
    return "\n".join(lines)


def _llm_text(request: ClientTextRequest) -> str:
    from openai import OpenAI

    client = OpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=3,
    )
    messages = [
        {"role": "system", "content": _system_prompt(request.kind)},
        {"role": "user", "content": _user_message(request)},
    ]

    def _call() -> LLMClientTextOutput | None:
        responses_api = getattr(client, "responses", None)
        if callable(getattr(responses_api, "parse", None)):
            response = client.responses.parse(
                model=settings.openai_model,
                input=messages,
                text_format=LLMClientTextOutput,
                temperature=0.3,
            )
            return getattr(response, "output_parsed", None)
        response = client.beta.chat.completions.parse(
            model=settings.openai_model,
            messages=messages,
            response_format=LLMClientTextOutput,
            temperature=0.3,
        )
        return response.choices[0].message.parsed if response.choices else None

    parsed = call_with_request_retries(_call, label="client text LLM")
    if parsed is None:
        raise ValueError("Model returned no structured output.")
    return parsed.text


def draft_client_text(request: ClientTextRequest) -> ClientTextResponse:
    fallback = clean_draft(request.kind, _rules_text(request))
    if not request.items or not (settings.openai_api_key and settings.openai_model):
        return ClientTextResponse(text=fallback, service_mode="rules")
    try:
        text = clean_draft(request.kind, _llm_text(request))
        if not text:
            raise ValueError("Nothing usable was left after cleaning the draft.")
    except Exception as exc:  # a failed or unusable model answer must still leave the person with a draft
        logger.warning(
            "client text LLM failed (%s): using the quote's own sections", exc
        )
        return ClientTextResponse(text=fallback, service_mode="mock-fallback")
    return ClientTextResponse(text=text, service_mode="real")
