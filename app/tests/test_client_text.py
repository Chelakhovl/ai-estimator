from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ClientTextItem, ClientTextRequest, LLMClientTextOutput
from app.services import client_text
from app.services.client_text import BANNED, PRICE, clean_draft, draft_client_text


def _settings(key="", model=""):
    return SimpleNamespace(
        openai_api_key=key, openai_model=model, openai_timeout_seconds=5
    )


def _req(kind, *names, **extra):
    items = [ClientTextItem(name=n, group=g) for n, g in names]
    return ClientTextRequest(kind=kind, items=items, **extra)


KITCHEN = [
    ("Kitchen units and appliances remove to dispose", "1.0 Demolition/stripping"),
    ("Double socket supply and install", "10.0 Electrics"),
    ("Sink and tap install and connect", "11.0 Plumbing"),
    ("Ceiling paint, 2 coats", "9.0 Plastering/tiling/painting"),
    ("Site set up", "Preliminaries"),
]


def _clean_of_banned(text: str) -> bool:
    return not PRICE.search(text) and not any(rx.search(text) for rx in BANNED)


def test_without_a_model_every_kind_is_written_from_the_quotes_own_sections():
    with patch.object(client_text, "settings", _settings()):
        includes = draft_client_text(_req("includes", *KITCHEN))
        cover = draft_client_text(
            _req(
                "cover",
                *KITCHEN,
                project_type="a kitchen refit",
                property_address="12 Elm Road, Leeds",
                client_name="Mrs Smith",
            )
        )
        assumptions = draft_client_text(_req("assumptions", *KITCHEN))
    assert (
        includes.service_mode
        == cover.service_mode
        == assumptions.service_mode
        == "rules"
    )
    assert includes.text.splitlines() == [
        "Demolition/stripping",
        "Electrics",
        "Plumbing",
        "Plastering/tiling/painting",
    ]  # numbering and Preliminaries dropped
    assert (
        "Mrs Smith" in cover.text
        and "12 Elm Road, Leeds" in cover.text
        and "a kitchen refit" in cover.text
    )
    assert "electrical work is tested" in assumptions.text.lower()
    assert "asbestos" in assumptions.text.lower()  # there is strip-out
    assert (
        "heating work" not in assumptions.text.lower()
        or "plumbing" in assumptions.text.lower()
    )
    for draft in (includes, cover, assumptions):
        assert _clean_of_banned(draft.text), draft.text


def test_assumptions_only_mention_what_applies_to_the_scope():
    with patch.object(client_text, "settings", _settings()):
        paint_only = draft_client_text(
            _req("assumptions", ("Walls paint, 2 coats", "Decoration"))
        ).text.lower()
    assert (
        "asbestos" not in paint_only
        and "electrical" not in paint_only
        and "plumbing" not in paint_only
    )
    assert "vacant possession" in paint_only


def test_an_empty_quote_gets_an_empty_draft_not_an_invention():
    with patch.object(client_text, "settings", _settings("k", "m")):
        for kind in ("cover", "includes", "assumptions"):
            response = draft_client_text(ClientTextRequest(kind=kind, items=[]))
            assert response.service_mode == "rules"
    # nothing to write from: the lists are empty, never invented


def test_cleaning_drops_prices_banned_words_bullets_repeats_and_caps_the_list():
    raw = (
        "- Full strip-out\n2) Rewire for example the hall\n* Skim to walls\n• Skim to walls\nPlastering at £30 per m2\nSundries and extras\nProfit sharing\nPaint 20% off\n"
        + "\n".join(f"Item {i}" for i in range(20))
    )
    lines = clean_draft("includes", raw).splitlines()
    assert lines[:2] == ["Full strip-out", "Skim to walls"]
    assert len(lines) == 10
    assert all(_clean_of_banned(line) for line in lines)
    cover = clean_draft(
        "cover",
        "Thank you for asking. The total is £4,000 plus VAT. We will start in May e.g. soon. The schedule follows.",
    )
    assert cover == "Thank you for asking. The schedule follows."


def test_the_model_draft_is_cleaned_and_a_failed_or_empty_one_falls_back():
    request = _req("includes", *KITCHEN)
    dirty = LLMClientTextOutput(
        text="Strip out the kitchen\nSupply package of units\nNew sockets\nCost £5000"
    )
    with (
        patch.object(client_text, "settings", _settings("k", "m")),
        patch.object(client_text, "_llm_text", return_value=dirty.text),
    ):
        real = draft_client_text(request)
    assert real.service_mode == "real" and real.text.splitlines() == [
        "Strip out the kitchen",
        "New sockets",
    ]
    with (
        patch.object(client_text, "settings", _settings("k", "m")),
        patch.object(client_text, "_llm_text", side_effect=RuntimeError("boom")),
    ):
        failed = draft_client_text(request)
    assert failed.service_mode == "mock-fallback" and "Electrics" in failed.text
    with (
        patch.object(client_text, "settings", _settings("k", "m")),
        patch.object(client_text, "_llm_text", return_value="Only £100 prices here"),
    ):
        unusable = draft_client_text(_req("cover", *KITCHEN))
    assert unusable.service_mode == "mock-fallback"


def test_the_endpoint_needs_the_key_and_refuses_unknown_kinds_and_extra_fields(
    monkeypatch,
):
    from app import security

    monkeypatch.setattr(
        security, "get_settings", lambda: SimpleNamespace(service_api_key="secret")
    )
    monkeypatch.setattr(client_text, "settings", _settings())
    client = TestClient(app)
    body = {
        "kind": "includes",
        "items": [{"name": "Paint walls", "group": "Decoration"}],
    }
    assert client.post("/v1/writing/client-text", json=body).status_code == 401
    ok = client.post(
        "/v1/writing/client-text", json=body, headers={"x-api-key": "secret"}
    )
    assert ok.status_code == 200 and ok.json()["text"] == "Decoration"
    assert (
        client.post(
            "/v1/writing/client-text",
            json={**body, "kind": "poem"},
            headers={"x-api-key": "secret"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/writing/client-text",
            json={**body, "price": 5},
            headers={"x-api-key": "secret"},
        ).status_code
        == 422
    )


def test_the_model_output_schema_is_closed_for_openai_strict_mode():
    schema = LLMClientTextOutput.model_json_schema()
    assert schema["additionalProperties"] is False and set(schema["properties"]) == set(
        schema["required"]
    )
