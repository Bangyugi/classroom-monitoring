export type TrackStatus = "NORMAL" | "SUSPICIOUS" | "VIOLATION";

export interface TrackedPerson {
  track_id: number;
  subject_label: string;
  status: TrackStatus;
  suspect_seconds: number;
  confidence: number | null;
}

export interface TrackSummary {
  total: number;
  normal: number;
  suspicious: number;
  violation: number;
}

export interface Classroom {
  id: number;
  name: string;
  camera_source: string;
  camera_profile: "FRONT_VIEW" | "REAR_VIEW";
  frame_skip: number;
  suspicious_hold_sec: number;
  phone_conf_thres: number;
}

export interface ViolationLog {
  id: number;
  classroom_id: number;
  track_id: number | null;
  subject_label: string;
  level: TrackStatus;
  confidence: number | null;
  snapshot_url: string | null;
  created_at: string;
}
