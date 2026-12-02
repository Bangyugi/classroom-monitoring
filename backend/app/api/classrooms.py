from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.entities import Classroom
from backend.app.schemas.payloads import (
    ClassroomResponseSchema,
    ClassroomUpdateSchema,
)
from backend.app.ai.worker import worker_instance

router = APIRouter(prefix="/api/classrooms", tags=["classrooms"])


def seed_default_classrooms(db: Session) -> None:
    if db.query(Classroom).count() > 0:
        return

    room1 = Classroom(
        name="Phòng Demo Webcam (FRONT_VIEW)",
        camera_source="0",
        camera_profile="FRONT_VIEW",
        frame_skip=2,
        suspicious_hold_sec=2.0,
        phone_conf_thres=0.35,
    )
    room2 = Classroom(
        name="Phòng A1-310 CCTV (REAR_VIEW)",
        camera_source="datasets/processed/cctv_by_room/val/images",
        camera_profile="REAR_VIEW",
        frame_skip=2,
        suspicious_hold_sec=1.5,
        phone_conf_thres=0.55,
    )
    db.add_all([room1, room2])
    db.commit()


@router.get("", response_model=list[ClassroomResponseSchema])
def list_classrooms(db: Session = Depends(get_db)):
    seed_default_classrooms(db)
    return db.query(Classroom).order_by(Classroom.id).all()


@router.post("", response_model=ClassroomResponseSchema)
def create_classroom(payload: ClassroomUpdateSchema, db: Session = Depends(get_db)):
    room = Classroom(
        name=payload.name or "Phòng học mới",
        camera_source=payload.camera_source or "0",
        camera_profile=payload.camera_profile or "FRONT_VIEW",
        frame_skip=payload.frame_skip or 3,
        suspicious_hold_sec=payload.suspicious_hold_sec or 3.0,
        phone_conf_thres=payload.phone_conf_thres or 0.55,
    )
    db.add(room)
    db.commit()
    db.refresh(room)
    return room


@router.put("/{classroom_id}", response_model=ClassroomResponseSchema)
def update_classroom(
    classroom_id: int, payload: ClassroomUpdateSchema, db: Session = Depends(get_db)
):
    room = db.query(Classroom).filter(Classroom.id == classroom_id).first()
    if not room:
        raise HTTPException(status_code=404, detail="Classroom not found")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(room, k, v)
    db.commit()
    db.refresh(room)
    worker_instance.reload_classroom_config(classroom_id)
    return room
