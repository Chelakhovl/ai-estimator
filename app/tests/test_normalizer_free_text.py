"""Plain-English descriptions: nothing the person wrote may silently vanish before the draft is built.

Found by running AI Fill on production with a realistic kitchen description: the tiling line, the room size and the
quantities after commas were dropped by the normalizer, so the draft had no tiling row, no room sizes and 'Qty 1'
everywhere.
"""

from app.schemas import PromptNormalizationRequest
from app.services.intake_normalizer import normalize_intake_prompt
from app.services.scope_extractor import extract_scope

KITCHEN = (
    "Kitchen 4.2 x 3.1, ceiling height 2.4.\n"
    "Strip out existing kitchen units and worktops and remove floor covering.\n"
    "Replaster the kitchen walls (bonding coat and skim), approx 38 m2.\n"
    "Supply and fix porcelain floor tiles, 13 m2.\n"
    "Electrical: 6 new double sockets and 4 LED downlights.\n"
    "Paint all walls and ceilings, two coats emulsion.\n"
    "Kitchen units are client supply."
)


def normalized(prompt: str):
    return normalize_intake_prompt(PromptNormalizationRequest(prompt=prompt))


def test_a_job_written_in_the_plural_is_not_dropped():
    result = normalized("Supply and fix porcelain floor tiles")
    assert result.status != "unsupported"
    assert "porcelain floor tiles" in result.normalized_prompt_markdown
    assert "TILING" in result.normalized_prompt_markdown


def test_a_quantity_after_a_comma_stays_with_its_job():
    markdown = normalized(KITCHEN).normalized_prompt_markdown
    assert "Supply and fix porcelain floor tiles, 13 m2" in markdown
    assert "approx 38 m2" in markdown
    assert "Replaster the kitchen walls" in markdown


def test_a_line_nobody_recognised_is_kept_as_free_scope_not_dropped():
    result = normalized(
        "Install new gutters to the rear elevation and fit a front garden gate."
    )
    assert "FULL SCOPE" in result.normalized_prompt_markdown
    assert "new gutters" in result.normalized_prompt_markdown


def test_a_line_that_is_only_numbers_is_not_kept_as_scope():
    assert normalized("4.2 x 3.1\n13 m2").status == "unsupported"


def test_a_room_size_is_understood_with_or_without_a_colon():
    for line in (
        "Kitchen: 4.2 x 3.1",
        "Kitchen 4.2 x 3.1",
        "Kitchen 4.2 x 3.1, ceiling height 2.4",
    ):
        markdown = normalized(
            f"{line}\nStrip out the kitchen units."
        ).normalized_prompt_markdown
        assert "Kitchen: 4.2 x 3.1" in markdown, line
        assert "FLOOR AREAS & ROOMS" in markdown, line


def test_the_room_sizes_reach_the_takeoff_so_areas_can_be_worked_out():
    scope = extract_scope(normalized(KITCHEN).normalized_prompt_markdown)
    assert [(room.name, room.area_m2) for room in scope.rooms] == [("Kitchen", 13.02)]
    assert scope.takeoff_summary.estimated_wall_finish_area_m2 > 0
    assert scope.takeoff_summary.estimated_ceiling_finish_area_m2 == 13.02


def test_a_section_word_followed_by_numbers_is_not_mistaken_for_a_room():
    markdown = normalized("Electrical: 6 x 2 sockets").normalized_prompt_markdown
    assert "ELECTRICAL" in markdown
    assert "FLOOR AREAS" not in markdown


def test_a_dormer_is_still_not_a_room():
    markdown = normalized("Dormer: 3 x 2\nReplaster walls").normalized_prompt_markdown
    assert "FLOOR AREAS" not in markdown


def test_one_verb_over_a_list_of_measured_jobs_applies_to_each_of_them():
    markdown = normalized(
        "Paint the interior of a 3 bed house: about 180 m2 of walls, 70 m2 of ceilings and 60 linear metres of skirting."
    ).normalized_prompt_markdown
    assert "Paint 70 m2 of ceilings" in markdown
    assert "Paint 60 linear metres of skirting" in markdown, "skirting must read as painting, not as supplying skirting"


def test_an_and_between_two_measured_items_makes_two_jobs_with_the_verb_repeated():
    markdown = normalized("Supply and fit 8 base units and 5 wall units (client supply).").normalized_prompt_markdown
    assert "Supply and fit 8 base units" in markdown
    assert "Supply and fit 5 wall units" in markdown


def test_an_and_that_is_not_followed_by_a_number_is_left_alone():
    markdown = normalized("Strip out kitchen units and worktops.").normalized_prompt_markdown
    assert "Strip out kitchen units and worktops" in markdown
