from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel


class ClassroomUpdateSchema(BaseModel):
    name: str | None = None
    camera_source: str | None = None
    camera_profile: str | None = None
    frame_skip: int | None = None
    suspicious_hold_sec: float | None = None
    phone_conf_thres: float | None = None


class ClassroomResponseSchema(BaseModel):
    id: int
    name: str
    camera_source: str
    camera_profile: str
    frame_skip: int
    suspicious_hold_sec: float
    phone_conf_thres: float

    model_config = {"from_attributes": True}


class TrackedPersonSchema(BaseModel):
    track_id: int
    subject_label: str
    status: str
    suspect_seconds: float
    confidence: float | None = None


class TrackSummarySchema(BaseModel):
    total: int
    normal: int
    suspicious: int
    violation: int


class StartMonitoringSchema(BaseModel):
    classroom_id: int


class ViolationLogSchema(BaseModel):
    id: int
    classroom_id: int
    track_id: int | None
    subject_label: str
    level: str
    confidence: float | None
    snapshot_url: str | None
    created_at: datetime

    model_config = {"from_attributes": True}
