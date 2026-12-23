from datetime import datetime, timezone
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, Field, field_validator


LABELS = {
    "D00": "Longitudinal crack",
    "D10": "Transverse crack",
    "D20": "Alligator crack",
    "D40": "Pothole",
}


class Detection(BaseModel):
    code: str
    label: str
    confidence: float = Field(ge=0, le=1)
    box: tuple[float, float, float, float]


class Analysis(BaseModel):
    id: UUID
    created_at: AwareDatetime
    filename: str
    width: int
    height: int
    location_name: str | None
    latitude: float | None
    longitude: float | None
    model_version: str
    detections: list[Detection]

    @field_validator("created_at")
    @classmethod
    def normalize_created_at(cls, created_at: datetime) -> datetime:
        return created_at.astimezone(timezone.utc)


class MapReports(BaseModel):
    items: list[Analysis]


class History(MapReports):
    total: int


class CategoryCount(BaseModel):
    code: str
    label: str
    count: int


class Confidence(BaseModel):
    mean: float | None
    min: float | None
    max: float | None
    count: int


class Dashboard(BaseModel):
    total_images: int
    total_defects: int
    geotagged_reports: int
    category_distribution: list[CategoryCount]
    confidence: Confidence
    recent_submissions: list[Analysis]
