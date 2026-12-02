from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CandidateRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    INSIDEQUOTESGUID: str
    WORKGUID: str | None = None
    WorkItemCode: str | None = None
    WorkGroupGUID: str | None = None
    WorkGroupName: str | None = None
    GuardrailCode: str | None = None
    GuardrailStatus: str | None = None
    GuardrailDetail: str | None = None
    WorkName: str
    Unit: str | None = None
    WorkLabourCost: float = 0
    WorkMatCost: float = 0
    WorkOtherCost: float = 0
    WorkQTYforNorm: float = Field(default=1, gt=0)
    WorkToolsHire: float = 0
    WorkDays: float = 0
    Work8Skips: float = 0
    Work12Skips: float = 0
    AREA: str | None = ""
    QUANTITY: float | None = 0
    PROFIT: float = 0
    LabourMarkup: float = 0
    MaterialMarkup: float = 0
    IsFixedRate: bool = False
    FixedClientRate: float | None = None


class PreviewRulesContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_version: str = ""
    canonical_source: str = ""
    runtime_source: str = ""
    published_version: str = ""
    published_at: str | None = None


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quote_guid: str
    prompt: str = Field(min_length=1)
    candidate_rows: list[CandidateRow] = Field(min_length=1)
    accepted_examples: list["PreviewAcceptedExample"] = Field(default_factory=list)
    rules_context: PreviewRulesContext | None = None
    normalized_prompt_markdown: str | None = None
    normalized_scope: ScopeExtractionResponse | None = None
    clarification_answers: list["PromptNormalizationAnswer"] = Field(
        default_factory=list
    )
    intake_confidence: float | None = Field(default=None, ge=0, le=1)
    document_context: str | None = (
        None  # AI-synthesized project context from Document Analysis
    )
    catalog_context: "CatalogContext | None" = (
        None  # enables batch-pricing of unmatched items
    )
    # Explicit opt-in only - never auto-triggered server-side, since it doubles
    # LLM cost/latency for this request. See matcher._should_recommend_double_read
    # for the (advisory-only) threshold that tells the frontend when to suggest it.
    double_read: bool = False


class ScopeExtractionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)


class PromptNormalizationAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str
    value: str | float | bool | list[str]


class ClarificationQuestionOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str
    label: str


class ClarificationQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    reason: str
    required: bool = True
    answer_type: str
    options: list[ClarificationQuestionOption] = Field(default_factory=list)
    applies_to_section: str | None = None


class PromptBlocker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    title: str
    message: str
    severity: str = "warning"
    scope_label: str | None = None
    recommended_action: str = ""


class PromptNormalizationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    quote_guid: str | None = None
    project_type_id: str | int | None = None
    site_id: str | int | None = None
    template_id: str | None = None
    existing_quote_context: dict[str, object] | None = None
    clarification_answers: list[PromptNormalizationAnswer] = Field(default_factory=list)


class PreviewMatchedRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    INSIDEQUOTESGUID: str
    WORKGUID: str | None = None
    WorkName: str
    Unit: str | None = None
    AREA: str = ""
    QUANTITY: float = Field(gt=0)
    PROFIT: float = Field(ge=0, le=200)
    LabourMarkup: float = Field(ge=0, le=200)
    MaterialMarkup: float = Field(ge=0, le=100)
    WorkLabourCost: float = 0
    WorkMatCost: float = 0
    WorkOtherCost: float = 0
    WorkQTYforNorm: float = Field(gt=0)
    ClientCostPerUnit: float = Field(ge=0)
    ClientTotalCost: float = Field(ge=0)
    Confidence: float = Field(ge=0, le=1)
    NeedsReview: bool = False
    ReviewReason: str | None = None
    # The literal line from the scope/prompt this row was derived from, shown next
    # to the row so the estimator can see exactly why it appeared without re-reading
    # the whole prompt. Best-effort - None when nothing scores well enough, never a
    # fabricated quote (see matcher._find_source_snippet / _resolve_source_snippet).
    SourceSnippet: str | None = None
    MatchedSectionKey: str | None = None
    MatchedSectionTitle: str | None = None
    MatchedSectionOrder: int | None = None
    # True when the model returned a PROFIT/LabourMarkup/MaterialMarkup that differs
    # from the candidate row's own catalog default - the only legitimate way a
    # preview row's computed rate can diverge from the catalog's own baseline math,
    # since resolve_client_cost_per_unit otherwise reproduces it exactly.
    MarkupOverridden: bool = False
    # None when double-read wasn't run for this request. Otherwise: True if this
    # row's catalog id also appears in the independent second pass with a
    # similar quantity, False if it's absent or diverges - see
    # matcher._generate_llm_preview's double-read comparison.
    Corroborated: bool | None = None


class PreviewUnmatchedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_text: str
    reason: str


class PreviewAssumption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    kind: str = "general"
    severity: str = "info"


class PreviewReviewQueueItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    title: str
    message: str
    severity: str = "warning"
    kind: str = "manual_review"
    scope_label: str | None = None
    recommended_action: str = ""
    suggested_prompt: str = ""


class PreviewCoveragePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    title: str
    message: str
    severity: str = "warning"
    scope_label: str | None = None
    suggested_prompt: str = ""


class PreviewAcceptedExampleRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    work_name: str
    unit: str | None = None
    area: str | None = ""
    quantity: float | None = None
    section_title: str | None = None


class PreviewAcceptedExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    prompt_template_title: str | None = ""
    accepted_rows: list[PreviewAcceptedExampleRow] = Field(default_factory=list)


class ExtractedPropertyContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    property_type: str = ""
    location: str = ""
    project_scopes: list[str] = Field(default_factory=list)


class ExtractedRoom(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: str
    name: str
    width_m: float = Field(gt=0)
    length_m: float = Field(gt=0)
    area_m2: float = Field(gt=0)


class ExtractedRoomTakeoff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: str
    name: str
    room_type: str = ""
    area_m2: float = Field(gt=0)
    estimated_wall_finish_area_m2: float = Field(ge=0)
    estimated_ceiling_finish_area_m2: float = Field(ge=0)
    estimated_skirting_lm: float = Field(ge=0)
    estimated_wall_tiling_area_m2: float = Field(ge=0)
    estimated_floor_finish_area_m2: float = Field(ge=0)
    estimated_plumbing_points: float = Field(ge=0, default=0)
    estimated_wc_count: float = Field(ge=0, default=0)
    estimated_basin_count: float = Field(ge=0, default=0)
    estimated_bath_count: float = Field(ge=0, default=0)
    estimated_shower_count: float = Field(ge=0, default=0)
    estimated_sink_count: float = Field(ge=0, default=0)
    estimated_sanitary_set_count: float = Field(ge=0, default=0)
    estimated_vanity_unit_count: float = Field(ge=0, default=0)
    estimated_concealed_cistern_count: float = Field(ge=0, default=0)
    estimated_appliance_connection_count: float = Field(ge=0, default=0)
    estimated_socket_count: float = Field(ge=0, default=0)
    estimated_switch_count: float = Field(ge=0, default=0)
    estimated_lighting_point_count: float = Field(ge=0, default=0)
    estimated_downlight_count: float = Field(ge=0, default=0)
    estimated_extractor_fan_count: float = Field(ge=0, default=0)
    estimated_ducted_extractor_count: float = Field(ge=0, default=0)
    estimated_hardwired_appliance_count: float = Field(ge=0, default=0)
    estimated_electrical_second_fix_points: float = Field(ge=0, default=0)
    estimated_plumbing_second_fix_points: float = Field(ge=0, default=0)


class ExtractedCountItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_key: str
    name: str
    quantity: float = Field(gt=0)
    raw_text: str


class ExtractedMeasureItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_key: str
    name: str
    value: float
    unit: str | None = None
    raw_text: str


class ExtractedDimensionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_key: str
    name: str
    raw_text: str
    count: float = Field(default=1, gt=0)
    length_m: float | None = Field(default=None, gt=0)
    width_m: float | None = Field(default=None, gt=0)
    height_m: float | None = Field(default=None, gt=0)
    area_m2: float | None = Field(default=None, gt=0)
    volume_m3: float | None = Field(default=None, gt=0)


class ExtractedSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    title: str
    lines: list[str] = Field(default_factory=list)
    count_items: list[ExtractedCountItem] = Field(default_factory=list)
    measure_items: list[ExtractedMeasureItem] = Field(default_factory=list)
    dimension_items: list[ExtractedDimensionItem] = Field(default_factory=list)


class StructuredTakeoffSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    room_count: int = 0
    basement_area_m2: float = 0
    ground_floor_area_m2: float = 0
    first_floor_area_m2: float = 0
    second_floor_area_m2: float = 0
    loft_area_m2: float = 0
    total_internal_floor_area_m2: float = 0
    estimated_wall_finish_area_m2: float = 0
    estimated_ceiling_finish_area_m2: float = 0
    estimated_skirting_lm: float = 0
    estimated_hard_floor_scope_area_m2: float = 0
    estimated_carpet_scope_area_m2: float = 0
    estimated_boarding_coverage_m2: float = 0
    estimated_insulation_coverage_m2: float = 0
    estimated_extension_slab_area_m2: float = 0
    estimated_extension_flat_roof_area_m2: float = 0
    estimated_extension_external_wall_area_m2: float = 0
    estimated_loft_roof_finish_area_m2: float = 0
    estimated_roof_removal_area_m2: float = 0
    estimated_dormer_build_area_m2: float = 0
    wet_room_count: int = 0
    estimated_wet_room_wall_tiling_area_m2: float = 0
    estimated_wet_room_floor_tiling_area_m2: float = 0
    total_wc_count: float = 0
    total_basin_count: float = 0
    total_bath_count: float = 0
    total_shower_count: float = 0
    total_sink_count: float = 0
    total_sanitary_set_count: float = 0
    total_vanity_unit_count: float = 0
    total_concealed_cistern_count: float = 0
    total_appliance_connection_count: float = 0
    consumer_unit_count: float = 0
    downlight_count: float = 0
    ducted_extractor_count: float = 0
    hardwired_appliance_count: float = 0
    client_supply_sanitaryware: bool = False
    client_supply_appliances: bool = False
    estimated_electrical_second_fix_points: float = 0
    estimated_plumbing_second_fix_points: float = 0
    pad_foundation_volume_m3: float = 0
    trench_foundation_volume_m3: float = 0
    internal_foundation_volume_m3: float = 0
    total_foundation_concrete_m3: float = 0
    patio_area_m2: float = 0
    roof_area_m2: float = 0
    dormer_area_m2: float = 0
    skylight_count: int = 0
    skylight_area_m2: float = 0
    velux_count: int = 0
    upvc_window_count: int = 0
    steel_post_count: int = 0
    steel_junction_count: int = 0
    radiator_removal_count: int = 0
    radiator_install_count: int = 0
    socket_count: int = 0
    switch_count: int = 0
    extractor_fan_count: int = 0
    door_set_count: int = 0
    fire_rated_door_set_count: float = 0
    pocket_door_set_count: float = 0
    fire_rated_pocket_door_set_count: float = 0
    double_pocket_door_set_count: float = 0
    staircase_count: float = 0
    storage_door_set_count: float = 0
    architrave_set_count: float = 0
    estimated_architrave_lm: float = 0
    window_board_count: float = 0
    estimated_window_board_lm: float = 0
    door_supply_allowance_total: float = 0
    tree_count: int = 0
    fence_count: int = 0
    soil_volume_m3: float = 0


class ScopeExtractionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parser_mode: str = "rule_parser"
    property_context: ExtractedPropertyContext
    rooms: list[ExtractedRoom]
    room_takeoff: list[ExtractedRoomTakeoff] = Field(default_factory=list)
    sections: list[ExtractedSection]
    takeoff_summary: StructuredTakeoffSummary
    assumptions: list[PreviewAssumption]
    error_text: str = ""


class PromptNormalizationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    confidence: float = Field(ge=0, le=1)
    normalized_prompt_markdown: str = ""
    normalized_scope: ScopeExtractionResponse | None = None
    questions: list[ClarificationQuestion] = Field(default_factory=list)
    blockers: list[PromptBlocker] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    error_text: str = ""


class PreviewReviewSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched_count: int
    ready_count: int
    review_count: int
    unmatched_count: int
    assumption_count: int


class PreviewTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_row_count: int = 0
    shortlist_size: int = 0
    accepted_example_count: int = 0
    room_count: int = 0
    llm_attempt_count: int = 0
    llm_latency_ms: int = 0
    parse_retry_used: bool = False
    structured_output_mode: str = ""
    fallback_reason: str = ""
    takeoff_heuristics_version: str = ""
    takeoff_heuristics_source: str = ""
    rule_version: str = ""
    canonical_source: str = ""
    runtime_source: str = ""
    published_version: str = ""
    published_at: str = ""


class PreviewCoverageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    room_count: int = 0
    section_count: int = 0
    matched_section_count: int = 0
    unmatched_item_count: int = 0
    normalized_scope_used: bool = False


class CustomPricedRow(BaseModel):
    """An unmatched scope item that was auto-priced via batch GPT call."""

    model_config = ConfigDict(extra="forbid")

    source_text: str  # original unmatched item description
    name: str
    unit: str
    labour_cost: float
    material_cost: float
    other_cost: float
    work_days: float
    qty_for_norm: float
    suggested_work_group_id: int | None = None
    suggested_work_group_name: str = ""
    market_justification: str = ""
    price_source_notes: str = ""
    confidence_level: float = 0.0


class LLMBatchPricedItem(BaseModel):
    """One item in the batch pricing GPT output."""

    source_text: str
    name: str
    unit: str
    labour_cost: float = Field(ge=0)
    material_cost: float = Field(ge=0)
    other_cost: float = Field(ge=0)
    work_days: float = Field(ge=0)
    qty_for_norm: float = Field(gt=0, default=1.0)
    suggested_work_group_id: int | None = None
    suggested_work_group_name: str = ""
    market_justification: str = ""
    price_source_notes: str = ""
    confidence_level: float = Field(ge=0, le=1, default=0.7)


class LLMBatchPriceOutput(BaseModel):
    items: list[LLMBatchPricedItem]


class PreviewIndicativeRange(BaseModel):
    """A rough low/high £ band shown before the fully-priced draft, so the
    estimator isn't anchored on a precise-looking number that may still need
    work. Deliberately not a second pricing system - just a confidence-weighted
    spread of the matched_rows totals already computed for this preview."""

    model_config = ConfigDict(extra="forbid")

    low: float = Field(ge=0)
    high: float = Field(ge=0)
    matched_total: float = Field(ge=0)
    basis: str
    incomplete: bool = Field(
        default=False,
        description=(
            "True when a large enough share of the scope is still unmatched "
            "(by item count or by whole scope sections) that this range "
            "should not be read as a real estimate yet."
        ),
    )


class PreviewDuplicateFlag(BaseModel):
    """Two DIFFERENT matched rows that look like the same work counted twice in
    the same room/section - e.g. two variants of "strip out kitchen" both
    matched for the same area. Distinct from the existing used_ids dedup in
    matcher.py, which only catches the model picking the exact same catalog row
    id twice, not two different rows describing overlapping scope."""

    model_config = ConfigDict(extra="forbid")

    row_a_guid: str
    row_b_guid: str
    row_a_title: str
    row_b_title: str
    similarity: float = Field(ge=0, le=1)
    scope_label: str = ""
    suggested_action: str


class PreviewDoubleReadSummary(BaseModel):
    """Result of comparing the requested pass against an independent, perturbed
    second LLM pass over the same scope (different temperature, shuffled
    candidate order, no few-shot examples) - a cross-check, never a second
    source of pricing truth. Only present when PreviewRequest.double_read was
    explicitly set."""

    model_config = ConfigDict(extra="forbid")

    corroborated_count: int = 0
    diverged_count: int = 0
    only_in_first_pass_count: int = 0
    only_in_second_pass_count: int = 0


class PreviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary_text: str
    service_mode: str = "mock"
    input_mode: str = "raw"
    review_summary: PreviewReviewSummary
    matched_rows: list[PreviewMatchedRow]
    unmatched_items: list[PreviewUnmatchedItem]
    custom_priced_rows: list[CustomPricedRow] = Field(default_factory=list)
    assumptions: list[PreviewAssumption]
    review_queue: list[PreviewReviewQueueItem] = Field(default_factory=list)
    coverage_prompts: list[PreviewCoveragePrompt] = Field(default_factory=list)
    telemetry: PreviewTelemetry = Field(default_factory=PreviewTelemetry)
    warnings: list[str] = Field(default_factory=list)
    coverage_summary: PreviewCoverageSummary = Field(
        default_factory=PreviewCoverageSummary
    )
    indicative_range: PreviewIndicativeRange | None = None
    duplicate_flags: list[PreviewDuplicateFlag] = Field(default_factory=list)
    double_read_summary: PreviewDoubleReadSummary | None = None
    # Advisory only - set by matcher._should_recommend_double_read from this
    # same response's matched_rows. Never triggers a second LLM pass on its
    # own; the frontend uses it to pre-highlight the manual re-check button.
    double_read_recommended: bool = False
    error_text: str = ""


class PromptTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    description: str
    category: str
    prompt: str


class PromptTemplatesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    templates: list[PromptTemplate]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    service: str
    mode: str


class LLMPreviewMatchedRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    INSIDEQUOTESGUID: str
    AREA: str | None = ""
    QUANTITY: float | None = None
    PROFIT: float | None = None
    LabourMarkup: float | None = None
    MaterialMarkup: float | None = None
    Confidence: float | None = None
    NeedsReview: bool | None = None
    ReviewReason: str | None = None
    # Optional: the model's own quote of the prompt line this row came from. Cross-
    # checked against the actual prompt before being trusted (see
    # matcher._looks_like_valid_source_snippet) - never shown to the user unverified.
    SourceSnippet: str | None = None


class LLMPreviewOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched_rows: list[LLMPreviewMatchedRow]
    unmatched_items: list[PreviewUnmatchedItem]
    assumptions: list[PreviewAssumption]


class IntakeAssetPagePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int
    text_excerpt: str = ""
    text_length: int = 0
    preview_url: str = ""


class IntakeAssetSheetExcerpt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    row_count_excerpt: int = 0
    recognized_schedule: bool = False
    rows: list[list[str]] = Field(default_factory=list)
    excerpt: str = ""


class IntakeAssetExcerpt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: int
    filename: str
    asset_type: str
    checksum: str
    extraction_status: str
    document_excerpt: str = ""
    warnings: list[str] = Field(default_factory=list)
    page_count: int = 0
    sheet_count: int = 0
    page_previews: list[IntakeAssetPagePreview] = Field(default_factory=list)
    sheets: list[IntakeAssetSheetExcerpt] = Field(default_factory=list)
    table_excerpt: str = ""
    pdf_base64: str | None = None


class IntakeTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    message: str = ""
    structured_delta: dict[str, object] = Field(default_factory=dict)
    created_at: str = ""


class ProjectBriefFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    source: str = "ai"
    confidence: str = "medium"
    uncertain: bool = False


class ProjectBriefSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    summary: str = ""
    facts: list[ProjectBriefFact] = Field(default_factory=list)


class IntakeQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    reason: str
    required: bool = True


class ProjectBriefLLM(BaseModel):
    """The part of the brief the model fills in: the twelve sections.

    The service adds ``source_documents`` and ``confidence_summary`` itself. They are free-form dictionaries, which
    OpenAI's strict structured output rejects ("Extra required key 'source_documents' supplied"), so they must not be
    part of the schema the model is asked to produce. That rejection made every intake chat and finalize fail, and the
    failure was swallowed into a canned reply.
    """

    model_config = ConfigDict(extra="forbid")

    project_overview: ProjectBriefSection
    existing_layout: ProjectBriefSection
    proposed_layout_scope: ProjectBriefSection
    areas_dimensions: ProjectBriefSection
    structural: ProjectBriefSection
    extension_roof_external: ProjectBriefSection
    internal_build: ProjectBriefSection
    mep: ProjectBriefSection
    finishes: ProjectBriefSection
    site_conditions: ProjectBriefSection
    client_supply_vs_combit_supply: ProjectBriefSection
    missing_rfi: ProjectBriefSection


class ProjectBriefV1(ProjectBriefLLM):
    source_documents: list[dict[str, object]] = Field(default_factory=list)
    confidence_summary: dict[str, object] = Field(default_factory=dict)


class IntakeChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: int
    quote_id: int
    knowledge_version: str = ""
    current_project_brief_json: dict[str, object] = Field(default_factory=dict)
    assets: list[IntakeAssetExcerpt] = Field(default_factory=list)
    turns: list[IntakeTurn] = Field(default_factory=list)
    message: str = Field(min_length=1)


class IntakeChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assistant_message: str
    updated_project_brief_json: ProjectBriefV1
    questions: list[IntakeQuestion] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    ready_to_finalize: bool = False
    model_name: str = ""


class IntakeFinalizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: int
    quote_id: int
    knowledge_version: str = ""
    current_project_brief_json: dict[str, object] = Field(default_factory=dict)
    assets: list[IntakeAssetExcerpt] = Field(default_factory=list)
    turns: list[IntakeTurn] = Field(default_factory=list)


class IntakeFinalizeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_brief_json: ProjectBriefV1
    structured_scope_markdown: str
    final_missing_items: list[str] = Field(default_factory=list)
    final_warnings: list[str] = Field(default_factory=list)
    handoff_readiness: bool = False
    model_name: str = ""


class LLMIntakeChatOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assistant_message: str
    updated_project_brief_json: ProjectBriefLLM
    questions: list[IntakeQuestion] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    ready_to_finalize: bool = False


class LLMIntakeFinalizeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_brief_json: ProjectBriefLLM
    structured_scope_markdown: str
    final_missing_items: list[str] = Field(default_factory=list)
    final_warnings: list[str] = Field(default_factory=list)
    handoff_readiness: bool = False


# ---------------------------------------------------------------------------
# Custom Work Creator chat schemas
# ---------------------------------------------------------------------------


class CustomWorkChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str  # "user" | "assistant"
    content: str


class CatalogWorkGroupContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    name: str


class CatalogLabourRateContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    name: str
    net_rate: float


class CatalogContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    work_groups: list[CatalogWorkGroupContext] = Field(default_factory=list)
    labour_rates: list[CatalogLabourRateContext] = Field(default_factory=list)


class CustomWorkProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    unit: str  # m2 | lm | m3 | each | nr
    labour_cost: float
    material_cost: float
    other_cost: float
    work_days: float
    qty_for_norm: float
    suggested_work_group_id: int
    suggested_work_group_name: str
    market_justification: str
    price_source_notes: str  # explicit source attribution per cost line
    confidence_level: float  # 0.0–1.0


class CustomWorkChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[CustomWorkChatMessage] = Field(min_length=1)
    catalog_context: CatalogContext


class CustomWorkChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str
    status: str  # "chatting" | "proposing"
    work_proposal: CustomWorkProposal | None = None
    model_name: str = ""


class LLMCustomWorkOutput(BaseModel):
    """Internal structured output model used by responses.parse — not exposed in the API."""

    model_config = ConfigDict(extra="forbid")

    message: str
    status: str  # "chatting" | "proposing"
    work_proposal: CustomWorkProposal | None = None
    handoff_readiness: bool = False


# ── Batch Corrections ────────────────────────────────────────────────────────


class ItemContext(BaseModel):
    """A current quote item provided as context for the AI corrections parser."""

    model_config = ConfigDict(extra="forbid")

    id: int
    ref: str  # excel ref code, e.g. "1.1.4"
    display_index: int  # 1-based position in quote
    name: str  # effective display name
    area: str
    quantity: str


class BatchCorrectionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    items: list[ItemContext]


class CorrectionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: int
    ref: str
    name: str  # current item name (for UI diff display)
    field: str  # which field is being changed
    old_value: str
    new_value: str


class BatchCorrectionsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patches: list[CorrectionPatch]
    unresolved: list[str]  # correction clauses the AI could not map to any item
    service_mode: str  # "real" | "mock"


class LLMCorrectionPatch(BaseModel):
    """What the model actually returns for one patch. The model only ever sees the
    '#' (display_index) column in its input table — never the real database id — so
    it is asked for display_index here rather than item_id. The real item_id is
    resolved server-side by looking display_index up against the known item list,
    which also lets us safely reject an out-of-range index instead of passing an
    unverified id straight into the bulk-update API."""

    model_config = ConfigDict(extra="forbid")

    display_index: int
    ref: str
    name: str
    field: str
    old_value: str
    new_value: str


class LLMBatchCorrectionsOutput(BaseModel):
    """Internal structured output model for the corrections parser — not exposed in API."""

    model_config = ConfigDict(extra="forbid")

    patches: list[LLMCorrectionPatch]
    unresolved: list[str]


# --- Public calculator AI (combit-construction.com/calculator/) ---------------


class CalculatorParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2000)


class CalculatorParseResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_types: list[str] = Field(default_factory=list)
    areas: dict[str, float] = Field(default_factory=dict)
    options: dict[str, bool] = Field(default_factory=dict)
    location: dict[str, str] = Field(default_factory=dict)
    uncertain: list[str] = Field(default_factory=list)
    summary: str = ""
    understood: bool = True  # false = not a building/renovation project description
    # free-text details the client gave that no wizard field/checkbox captures — carried
    # into the enquiry message, never used to compute the estimate itself
    extra_notes: str = ""
    # is this the kind of project Combit takes on: "fit" | "too_small" | "unsure"
    fit: str = "fit"
    fit_message: str = ""  # shown to the client only when fit != "fit"
    transcript: str = ""  # populated when the input came from voice
    service_mode: str = "mock"  # "real" | "mock"


class LLMAreaGuess(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    sqm: float


class LLMLocationGuess(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    value: str


class LLMCalculatorParseOutput(BaseModel):
    """Internal structured output for the parse prompt (not exposed directly)."""

    model_config = ConfigDict(extra="forbid")

    project_types: list[str] = Field(default_factory=list)
    areas: list[LLMAreaGuess] = Field(default_factory=list)
    options: list[str] = Field(default_factory=list)
    location: list[LLMLocationGuess] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)
    summary: str = ""
    understood: bool = True
    extra_notes: str = ""
    fit: str = "fit"
    fit_message: str = ""


class CalculatorVoiceParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_base64: str = Field(min_length=1, max_length=8_000_000)
    mime_type: str = "audio/webm"


class CalculatorExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_types: list[str] = Field(default_factory=list, max_length=20)
    location: dict[str, str] = Field(default_factory=dict)
    options: dict[str, bool] = Field(default_factory=dict)
    totals: dict[str, float] = Field(default_factory=dict)
    floor_areas: dict[str, float] = Field(default_factory=dict)


class CalculatorExplainResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    included: list[str] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)
    cost_drivers: list[str] = Field(default_factory=list)
    disclaimer: str = ""
    service_mode: str = "mock"  # "real" | "mock"


class LLMCalculatorExplainOutput(BaseModel):
    """Internal structured output for the explain prompt."""

    model_config = ConfigDict(extra="forbid")

    included: list[str] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)
    cost_drivers: list[str] = Field(default_factory=list)


class CalculatorAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    project_types: list[str] = Field(default_factory=list, max_length=20)
    location: dict[str, str] = Field(default_factory=dict)
    options: dict[str, bool] = Field(default_factory=dict)
    totals: dict[str, float] = Field(default_factory=dict)


class CalculatorAskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = ""
    deflected: bool = (
        False  # true = we declined (asked for a detailed quote / off-topic)
    )
    service_mode: str = "mock"  # "real" | "mock"


class LLMCalculatorAskOutput(BaseModel):
    """Internal structured output for the ask prompt."""

    model_config = ConfigDict(extra="forbid")

    answer: str = ""
    deflected: bool = False


# --- Missing-work review (does the quote leave out something an estimator would expect?) ----------------------


class CompletenessItem(BaseModel):
    """One line of the quote, as the reviewer sees it. No prices: the review is about scope, never about money."""

    model_config = ConfigDict(extra="forbid")

    display_index: int  # 1-based position in the quote; findings point back to it
    name: str
    group: str = ""
    area: str = ""
    unit: str = ""
    quantity: str = ""


class CompletenessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_type: str = ""
    items: list[CompletenessItem] = Field(max_length=400)


class CompletenessFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["warning", "info"]
    title: str
    message: str
    related_indices: list[
        int
    ]  # the lines that triggered it (empty when the finding is about the whole quote)
    suggested_work: str  # a short plain description of the line to add; empty if none


class CompletenessResponse(BaseModel):
    findings: list[CompletenessFinding]
    # rules = the built-in checklist only; real = checklist plus the model; mock-fallback = the model failed
    service_mode: str
    checked_lines: int


class LLMCompletenessOutput(BaseModel):
    """Structured output of the model: extra findings on top of the checklist. Not exposed in the API."""

    model_config = ConfigDict(extra="forbid")

    findings: list[CompletenessFinding]


# --- Client-facing text drafts (cover paragraph, what is included, assumptions) ----------------------------------


class ClientTextItem(BaseModel):
    """A quote line as the writer sees it: what is being done and where, never what it costs."""

    model_config = ConfigDict(extra="forbid")

    name: str
    group: str = ""
    area: str = ""
    unit: str = ""
    quantity: str = ""


class ClientTextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["cover", "includes", "assumptions"]
    project_type: str = ""
    property_address: str = ""
    client_name: str = ""
    company_name: str = ""
    items: list[ClientTextItem] = Field(max_length=400)


class ClientTextResponse(BaseModel):
    text: str
    # rules = written from the quote's own sections; real = drafted by the model; mock-fallback = the model failed
    service_mode: str


class LLMClientTextOutput(BaseModel):
    """Structured output of the model for a client text draft. Not exposed in the API."""

    model_config = ConfigDict(extra="forbid")

    text: str
