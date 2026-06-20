"""Structured output contracts for registry-book extraction."""

from pydantic import BaseModel, Field


class FieldEvidence(BaseModel):
    """A field value with confidence and supporting OCR evidence."""

    value: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: str | None = None
    page: int | None = Field(default=None, ge=1)


class RegistryRecord(BaseModel):
    """Canonical JSON target for old registry-book entries."""

    record_id: str | None = None
    act_type: FieldEvidence = Field(default_factory=FieldEvidence)
    book: FieldEvidence = Field(default_factory=FieldEvidence)
    folio: FieldEvidence = Field(default_factory=FieldEvidence)
    page_number: FieldEvidence = Field(default_factory=FieldEvidence)
    registry_date: FieldEvidence = Field(default_factory=FieldEvidence)
    event_date: FieldEvidence = Field(default_factory=FieldEvidence)
    primary_name: FieldEvidence = Field(default_factory=FieldEvidence)
    related_names: list[FieldEvidence] = Field(default_factory=list)
    location: FieldEvidence = Field(default_factory=FieldEvidence)
    notes: str | None = None
    needs_human_review: bool = True


class RegistryExtraction(BaseModel):
    """Structured extraction result for one page or record group."""

    source_filename: str
    transcription: str
    records: list[RegistryRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

