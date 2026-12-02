import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle } from "lucide-react";
import { Classroom, TrackedPerson, TrackSummary, ViolationLog } from "./types";
import { TopBar } from "./components/TopBar";
import { SettingsBar } from "./components/SettingsBar";
import { VideoStage } from "./components/VideoStage";
import { StudentMonitorPanel } from "./components/StudentMonitorPanel";
import { ViolationLogPanel } from "./components/ViolationLogPanel";
import { EvidenceModal } from "./components/EvidenceModal";

const EMPTY_SUMMARY: TrackSummary = {
  total: 0,
  normal: 0,
  suspicious: 0,
  violation: 0,
};

export const App: React.FC = () => {
  const [classrooms, setClassrooms] = useState<Classroom[]>([]);
  const [selectedRoom, setSelectedRoom] = useState<Classroom | null>(null);
  const [running, setRunning] = useState<boolean>(false);
  const [fps, setFps] = useState<number>(0);
  const [tracks, setTracks] = useState<TrackedPerson[]>([]);
  const [summary, setSummary] = useState<TrackSummary>(EMPTY_SUMMARY);
  const [violations, setViolations] = useState<ViolationLog[]>([]);
  const [previewViolation, setPreviewViolation] = useState<ViolationLog | null>(null);
  const [streamRetry, setStreamRetry] = useState<number>(0);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [savedNotice, setSavedNotice] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);

  const savedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    fetch("/api/classrooms")
      .then((r) => {
        if (!r.ok) throw new Error("Không thể tải danh sách phòng học");
        return r.json();
      })
      .then((data: Classroom[]) => {
        setClassrooms(data);
        setApiError(null);
        if (data.length > 0) setSelectedRoom(data[0]);
      })
      .catch(() => {
        setApiError("Chưa kết nối được máy chủ giám sát. Kiểm tra dịch vụ backend ở cổng 8000.");
      });
  }, []);

  useEffect(() => {
    if (!selectedRoom) return;
    setTracks([]);
    setSummary(EMPTY_SUMMARY);
    fetch(`/api/violations?classroom_id=${selectedRoom.id}`)
      .then((r) => r.json())
      .then((data: ViolationLog[]) => {
        if (Array.isArray(data)) setViolations(data);
      })
      .catch(() => {});

    let disposed = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connectWs = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${window.location.host}/ws/classrooms/${selectedRoom.id}`);

      ws.onopen = () => {
        if (!disposed) setWsConnected(true);
      };

      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.event === "INITIAL_STATE") {
          setTracks(Array.isArray(msg.tracks) ? msg.tracks : []);
          setSummary(msg.summary || EMPTY_SUMMARY);
        } else if (msg.event === "TRACKS_UPDATED" && msg.classroom_id === selectedRoom.id) {
          setTracks(Array.isArray(msg.tracks) ? msg.tracks : []);
          setSummary(msg.summary || EMPTY_SUMMARY);
          if (msg.has_new_violation) {
            fetch(`/api/violations?classroom_id=${selectedRoom.id}`)
              .then((r) => r.json())
              .then((data: ViolationLog[]) => {
                if (Array.isArray(data)) setViolations(data);
              })
              .catch(() => {});
          }
        }
      };

      ws.onclose = () => {
        if (!disposed) {
          setWsConnected(false);
          reconnectTimer = setTimeout(connectWs, 1500);
        }
      };

      ws.onerror = () => {
        if (!disposed) setWsConnected(false);
      };
    };

    connectWs();
    return () => {
      disposed = true;
      setWsConnected(false);
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (ws) ws.close();
    };
  }, [selectedRoom?.id]);

  useEffect(() => {
    if (!selectedRoom) return;
    const poll = () => {
      fetch("/api/monitoring/status")
        .then((r) => r.json())
        .then((st) => {
          setApiError(null);
          const isCurrentRoom = Boolean(st.running && st.classroom_id === selectedRoom.id);
          setRunning(isCurrentRoom);
          setFps(isCurrentRoom ? st.fps || 0 : 0);
          if (isCurrentRoom) {
            if (Array.isArray(st.tracks)) setTracks(st.tracks);
            if (st.summary) setSummary(st.summary);
          } else {
            setTracks([]);
            setSummary(EMPTY_SUMMARY);
          }
        })
        .catch(() => {});
    };

    poll();
    const timer = setInterval(poll, 1500);
    return () => clearInterval(timer);
  }, [selectedRoom?.id]);

  useEffect(() => {
    return () => {
      if (savedTimerRef.current) clearTimeout(savedTimerRef.current);
    };
  }, []);

  const handleSelectRoom = async (room: Classroom) => {
    if (running) {
      await fetch("/api/monitoring/stop", { method: "POST" }).catch(() => {});
      setRunning(false);
    }
    setTracks([]);
    setSummary(EMPTY_SUMMARY);
    setPreviewViolation(null);
    setSelectedRoom(room);
  };

  const toggleMonitoring = async () => {
    if (!selectedRoom) return;
    if (running) {
      await fetch("/api/monitoring/stop", { method: "POST" });
      setRunning(false);
      setTracks([]);
      setSummary(EMPTY_SUMMARY);
    } else {
      await fetch("/api/monitoring/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ classroom_id: selectedRoom.id }),
      });
      setStreamRetry((n) => n + 1);
      setRunning(true);
    }
  };

  const deleteViolation = async (v: ViolationLog) => {
    const res = await fetch(`/api/violations/${v.id}`, { method: "DELETE" });
    if (res.ok) {
      setViolations((prev) => prev.filter((item) => item.id !== v.id));
      if (previewViolation?.id === v.id) {
        setPreviewViolation(null);
      }
    }
  };

  const clearAllViolations = async () => {
    if (!selectedRoom || violations.length === 0) return;
    const res = await fetch(`/api/violations?classroom_id=${selectedRoom.id}`, {
      method: "DELETE",
    });
    if (res.ok) {
      setViolations([]);
      setPreviewViolation(null);
    }
  };

  const updateRoomParams = async (patch: Partial<Classroom>) => {
    if (!selectedRoom) return;
    const res = await fetch(`/api/classrooms/${selectedRoom.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      const updated: Classroom = await res.json();
      setSelectedRoom(updated);
      setClassrooms((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
      setSavedNotice(true);
      if (savedTimerRef.current) clearTimeout(savedTimerRef.current);
      savedTimerRef.current = setTimeout(() => setSavedNotice(false), 1800);
    }
  };

  const violationsWithSnapshots = useMemo(
    () => violations.filter((v) => Boolean(v.snapshot_url)),
    [violations]
  );

  const holdSec = selectedRoom?.suspicious_hold_sec || 2.0;

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col">
      <TopBar
        classrooms={classrooms}
        selectedRoom={selectedRoom}
        running={running}
        wsConnected={wsConnected}
        settingsOpen={settingsOpen}
        onSelectRoom={handleSelectRoom}
        onToggleSettings={() => setSettingsOpen((prev) => !prev)}
        onToggleMonitoring={toggleMonitoring}
      />

      {settingsOpen && selectedRoom && (
        <SettingsBar
          room={selectedRoom}
          savedNotice={savedNotice}
          onUpdate={updateRoomParams}
          onClose={() => setSettingsOpen(false)}
        />
      )}

      {apiError && (
        <div className="max-w-[1600px] w-full mx-auto px-4 sm:px-6 pt-4">
          <div
            role="status"
            className="flex items-center gap-2.5 px-3.5 py-2.5 rounded-md bg-status-warn-soft border border-status-warn-border text-[13px] text-status-warn"
          >
            <AlertCircle className="w-4 h-4 shrink-0" strokeWidth={1.85} />
            <span>{apiError}</span>
          </div>
        </div>
      )}

      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 sm:px-6 py-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Primary Optical Camera Stage (~65%) */}
        <div className="lg:col-span-8">
          <VideoStage
            room={selectedRoom}
            running={running}
            fps={fps}
            streamRetry={streamRetry}
            summary={summary}
            onRetryStream={() => setStreamRetry((n) => n + 1)}
            onStartMonitoring={toggleMonitoring}
          />
        </div>

        {/* Right Operational Inspector (~35%) */}
        <div className="lg:col-span-4 flex flex-col gap-5">
          <StudentMonitorPanel tracks={tracks} running={running} holdSec={holdSec} />
          <ViolationLogPanel
            key={selectedRoom?.id ?? "none"}
            violations={violations}
            onPreview={(v) => setPreviewViolation(v)}
            onDeleteOne={deleteViolation}
            onClearAll={clearAllViolations}
          />
        </div>
      </main>

      {previewViolation && previewViolation.snapshot_url && (
        <EvidenceModal
          violation={previewViolation}
          allWithSnapshots={violationsWithSnapshots}
          onClose={() => setPreviewViolation(null)}
          onSelect={(v) => setPreviewViolation(v)}
          onDelete={deleteViolation}
        />
      )}
    </div>
  );
};
