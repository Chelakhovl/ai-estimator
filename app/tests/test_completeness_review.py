from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import (
    CompletenessFinding,
    CompletenessItem,
    CompletenessRequest,
    LLMCompletenessOutput,
)
from app.services import completeness_review
from app.services.completeness_review import (
    _clean_llm_findings,
    _rules_review,
    review_completeness,
)

from types import SimpleNamespace


def _settings(key: str = "", model: str = ""):
    return SimpleNamespace(
        openai_api_key=key, openai_model=model, openai_timeout_seconds=5
    )


def _req(*names: str, project_type: str = "House") -> CompletenessRequest:
    return CompletenessRequest(
        project_type=project_type,
        items=[
            CompletenessItem(display_index=i, name=name)
            for i, name in enumerate(names, start=1)
        ],
    )


def _titles(request: CompletenessRequest) -> set[str]:
    return {finding.title for finding in _rules_review(request)}


def test_a_bathroom_with_no_waterproofing_is_flagged_and_pointed_at_its_line():
    request = _req(
        "Bathroom appliances remove to dispose",
        "Standard toilet install and connect",
        "Skip hire",
    )
    findings = {f.title: f for f in _rules_review(request)}
    wet = findings["Wet area without waterproofing"]
    assert wet.severity == "warning"
    assert wet.related_indices == [1, 2]
    assert "tanking" in wet.suggested_work.lower()


def test_waterproofing_anywhere_in_the_quote_clears_the_flag():
    request = _req("Bathroom floor tiling", "Water proofing (tanking)")
    assert "Wet area without waterproofing" not in _titles(request)


def test_strip_out_with_no_waste_is_flagged_but_a_dispose_line_covers_it():
    assert "Strip-out with no waste removal" in _titles(_req("Wall paper stripping"))
    assert "Strip-out with no waste removal" not in _titles(
        _req("Kitchen units remove to dispose")
    )
    assert "Strip-out with no waste removal" not in _titles(
        _req("Floor boards removal", "Skip 8 yard")
    )


def test_new_boarding_needs_a_finish_and_plastering_needs_decoration():
    titles = _titles(_req("Timber stud wall, single board"))
    assert "New boarding with no plastering" in titles
    assert "New boarding with no plastering" not in _titles(
        _req("Timber stud wall", "Plaster - skimming")
    )
    assert "Plastering with no decoration" in _titles(
        _req("Plaster - skimming ceilings")
    )
    assert "Plastering with no decoration" not in _titles(
        _req("Plaster - skimming ceilings", "Ceiling paint")
    )


def test_electrics_and_heating_need_their_certificates():
    assert "Electrics with no testing or certificate" in _titles(
        _req("Double socket supply and install")
    )
    assert "Electrics with no testing or certificate" not in _titles(
        _req("Double socket", "EICR certificate")
    )
    assert "Heating work with no commissioning" in _titles(
        _req("Radiator supply and install")
    )
    assert "Heating work with no commissioning" not in _titles(
        _req("Radiator install", "System flush and commission")
    )


def test_general_checks_need_enough_lines_and_site_set_up_only_applies_to_a_bigger_quote():
    small = _req("Paint walls")
    assert "No cleaning allowance" not in _titles(small)  # too few lines to say
    assert "No site set-up, welfare or health & safety line" not in _titles(
        _req(*["Paint walls"] * 5)
    )
    big = _req(*[f"Paint room {i}" for i in range(8)])
    assert "No site set-up, welfare or health & safety line" in _titles(big)
    assert "No site set-up, welfare or health & safety line" not in _titles(
        _req(*[f"Paint room {i}" for i in range(7)], "Site set up")
    )


def test_a_complete_looking_quote_gets_no_warnings():
    request = _req(
        "Site set up",
        "Health & Safety set up",
        "Floor protection",
        "Strip-out to dispose",
        "Skip hire",
        "Plaster skim",
        "Paint walls",
        "Daily cleaning",
    )
    assert [f for f in _rules_review(request) if f.severity == "warning"] == []


def test_without_a_model_it_answers_from_the_checklist_alone():
    with patch.object(completeness_review, "settings", _settings()):
        response = review_completeness(_req("Bathroom refit", "Remove old bath"))
    assert response.service_mode == "rules"
    assert response.checked_lines == 2
    assert {f.title for f in response.findings} >= {"Wet area without waterproofing"}


def test_an_empty_quote_has_nothing_to_review():
    response = review_completeness(CompletenessRequest(items=[]))
    assert (response.findings, response.checked_lines) == ([], 0)


def test_model_findings_are_cleaned_of_bad_line_numbers_repeats_and_blanks():
    request = _req("Bathroom refit", "Strip out")
    already = _rules_review(request)
    raw = [
        CompletenessFinding(
            severity="info",
            title="Wet area without waterproofing",
            message="dup",
            related_indices=[1],
            suggested_work="",
        ),
        CompletenessFinding(
            severity="warning",
            title="Extractor fan",
            message="No ventilation for the bathroom.",
            related_indices=[1, 99, 2],
            suggested_work=" Extractor fan ",
        ),
        CompletenessFinding(
            severity="info",
            title="",
            message="empty title",
            related_indices=[],
            suggested_work="",
        ),
        CompletenessFinding(
            severity="info",
            title="No message",
            message="  ",
            related_indices=[],
            suggested_work="",
        ),
    ]
    cleaned = _clean_llm_findings(raw, request, already)
    assert [f.title for f in cleaned] == ["Extractor fan"]
    assert cleaned[0].related_indices == [1, 2]
    assert cleaned[0].suggested_work == "Extractor fan"


def test_with_a_model_its_findings_follow_the_checklist_and_a_failure_falls_back():
    request = _req("Bathroom refit")
    model_finding = CompletenessFinding(
        severity="warning",
        title="Ventilation",
        message="No extractor.",
        related_indices=[1],
        suggested_work="Extractor fan",
    )
    with (
        patch.object(completeness_review, "settings", _settings("k", "m")),
        patch.object(
            completeness_review, "_llm_findings", return_value=[model_finding]
        ),
    ):
        real = review_completeness(request)
    assert real.service_mode == "real"
    assert real.findings[-1].title == "Ventilation"
    assert real.findings[0].title == "Wet area without waterproofing"
    with (
        patch.object(completeness_review, "settings", _settings("k", "m")),
        patch.object(
            completeness_review, "_llm_findings", side_effect=RuntimeError("boom")
        ),
    ):
        fallback = review_completeness(request)
    assert fallback.service_mode == "mock-fallback"
    assert fallback.findings[0].title == "Wet area without waterproofing"


def test_the_endpoint_needs_the_api_key_and_returns_findings(monkeypatch):
    from app import security

    monkeypatch.setattr(
        security, "get_settings", lambda: SimpleNamespace(service_api_key="secret")
    )
    monkeypatch.setattr(completeness_review, "settings", _settings())
    client = TestClient(app)
    body = {
        "project_type": "House",
        "items": [{"display_index": 1, "name": "Bathroom refit"}],
    }
    assert client.post("/v1/review/completeness", json=body).status_code == 401
    ok = client.post(
        "/v1/review/completeness", json=body, headers={"x-api-key": "secret"}
    )
    assert ok.status_code == 200
    payload = ok.json()
    assert payload["service_mode"] == "rules"
    assert payload["checked_lines"] == 1
    assert payload["findings"][0]["title"] == "Wet area without waterproofing"
    assert (
        client.post(
            "/v1/review/completeness",
            json={"items": [{"display_index": 1, "name": "x", "price": 3}]},
            headers={"x-api-key": "secret"},
        ).status_code
        == 422
    )


def test_the_model_output_schema_is_closed_for_openai_strict_mode():
    schema = LLMCompletenessOutput.model_json_schema()
    finding = schema["$defs"]["CompletenessFinding"]
    assert schema["additionalProperties"] is False
    assert finding["additionalProperties"] is False
    assert set(finding["properties"]) == set(
        finding["required"]
    )  # strict mode wants every field required
