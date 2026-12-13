"""Background camera worker dengan Finite State Machine (FSM) dan waktu monotonic.
Terpisah dari modul Machine Learning; menerima fungsi klasifikasi lewat dependency injection.
"""

import base64
import queue
import threading
import time
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from motion_detector import MotionAndPresenceDetector


class SystemState(str, Enum):
    IDLE = "IDLE"
    MOTION_DETECTED = "MOTION_DETECTED"
    MONITORING = "MONITORING"
    WAITING_STABLE = "WAITING_STABLE"
    CAPTURING = "CAPTURING"
    CLASSIFYING = "CLASSIFYING"
    COMPLETED = "COMPLETED"
    COOLDOWN = "COOLDOWN"
    ERROR = "ERROR"


class CameraMonitorService:
    """Singleton service untuk pemantauan kamera event-driven pada background thread."""

    def __init__(
        self,
        classify_bgr_fn: Callable[[np.ndarray], Dict[str, Any]],
        get_accuracy_fn: Callable[[], Dict[str, Any]],
        set_k_fn: Callable[[int], None],
        get_k_fn: Callable[[], int],
        camera_index: Union[int, str] = 0,
    ):
        self._classify_bgr_fn = classify_bgr_fn
        self._get_accuracy_fn = get_accuracy_fn
        self._set_k_fn = set_k_fn
        self._get_k_fn = get_k_fn
        self.camera_source: Union[int, str] = camera_index
        self.detector = MotionAndPresenceDetector(sensitivity=0.5, use_human_check=False)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._manual_capture_event = threading.Event()
        self._camera_switch_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Konfigurasi default
        self.monitor_width = 320
        self.monitor_height = 240
        self.monitor_fps = 4.0
        self.countdown_sec = 3.0
        self.cooldown_sec = 5.0
        self.history_retention_hours: float = 24.0
        self.roi_human: Tuple[float, float, float, float] = (0.10, 0.05, 0.90, 0.95)
        self.roi_shoes: Tuple[float, float, float, float] = (0.15, 0.50, 0.85, 0.98)

        # State FSM
        self.state: SystemState = SystemState.IDLE
        self.is_monitoring: bool = False
        self.camera_connected: bool = False
        self.motion_detected: bool = False
        self.human_present: bool = False
        self.countdown_remaining: float = 0.0
        self.capture_count: int = 0
        self.last_error: Optional[str] = None

        self.last_result: Optional[Dict[str, Any]] = None
        self.last_image_b64: Optional[str] = None
        self.history: List[Dict[str, Any]] = []

        # Antrean terbatas untuk frame preview
        self._preview_queue: queue.Queue[bytes] = queue.Queue(maxsize=2)
        self._latest_preview_jpeg: Optional[bytes] = None
        self.preview_enabled: bool = False

        self._listeners: List[Callable[[Dict[str, Any]], None]] = []

    def add_listener(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def remove_listener(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            if cb in self._listeners:
                self._listeners.remove(cb)

    def _notify(self) -> None:
        payload = self.get_status()
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(payload)
            except Exception:
                pass

    def get_status(self) -> Dict[str, Any]:
        accuracy_info = self._get_accuracy_fn()
        current_k = self._get_k_fn()
        with self._lock:
            self._prune_expired_history_locked()
            return {
                "state": self.state.value,
                "is_monitoring": self.is_monitoring,
                "camera_connected": self.camera_connected,
                "motion_detected": self.motion_detected,
                "human_present": self.human_present,
                "countdown_remaining": round(self.countdown_remaining, 1),
                "capture_count": self.capture_count,
                "last_error": self.last_error,
                "last_result": self.last_result,
                "last_image_b64": self.last_image_b64,
                "history": list(self.history[:50]),
                "accuracy_info": accuracy_info,
                "config": {
                    "k": current_k,
                    "camera_source": self.camera_source,
                    "sensitivity": self.detector.sensitivity,
                    "countdown_sec": self.countdown_sec,
                    "cooldown_sec": self.cooldown_sec,
                    "history_retention_hours": self.history_retention_hours,
                    "roi_human": list(self.roi_human),
                    "roi_shoes": list(self.roi_shoes),
                    "monitor_fps": self.monitor_fps,
                    "preview_enabled": self.preview_enabled,
                },
            }

    @staticmethod
    def _parse_camera_source(src: Union[int, str]) -> Union[int, str]:
        if isinstance(src, int):
            return src
        s = str(src).strip()
        if s.isdigit():
            return int(s)
        return s

    def update_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        if "k" in cfg and cfg["k"] is not None:
            self._set_k_fn(int(cfg["k"]))

        switch_cam = False
        with self._lock:
            if "camera_source" in cfg and cfg["camera_source"] is not None and str(cfg["camera_source"]).strip() != "":
                new_src = self._parse_camera_source(cfg["camera_source"])
                if new_src != self.camera_source:
                    self.camera_source = new_src
                    switch_cam = True
            if "sensitivity" in cfg and cfg["sensitivity"] is not None:
                self.detector.set_sensitivity(float(cfg["sensitivity"]))
            if "countdown_sec" in cfg and cfg["countdown_sec"] is not None:
                self.countdown_sec = max(1.0, min(15.0, float(cfg["countdown_sec"])))
            if "cooldown_sec" in cfg and cfg["cooldown_sec"] is not None:
                self.cooldown_sec = max(1.0, min(30.0, float(cfg["cooldown_sec"])))
            if "history_retention_hours" in cfg and cfg["history_retention_hours"] is not None:
                self.history_retention_hours = max(0.0, min(8760.0, float(cfg["history_retention_hours"])))
                self._prune_expired_history_locked()
            if "roi_human" in cfg and len(cfg["roi_human"]) == 4:
                self.roi_human = tuple(float(v) for v in cfg["roi_human"])  # type: ignore
            if "roi_shoes" in cfg and len(cfg["roi_shoes"]) == 4:
                self.roi_shoes = tuple(float(v) for v in cfg["roi_shoes"])  # type: ignore
            if "preview_enabled" in cfg and cfg["preview_enabled"] is not None:
                self.preview_enabled = bool(cfg["preview_enabled"])
        if switch_cam:
            self._camera_switch_event.set()
        self._notify()
        return self.get_status()

    def detect_available_cameras(self, max_index: int = 4) -> List[Dict[str, Any]]:
        """Deteksi indeks kamera lokal yang tersedia tanpa memutus kamera yang sedang aktif."""
        with self._lock:
            active_src = self.camera_source
            active_connected = self.camera_connected

        cameras: List[Dict[str, Any]] = []
        for idx in range(max_index + 1):
            if active_connected and active_src == idx:
                cameras.append({"source": idx, "label": f"Kamera {idx} (Aktif)"})
                continue
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cameras.append({"source": idx, "label": f"Kamera {idx}"})
            cap.release()
        if not any(c["source"] == active_src for c in cameras):
            cameras.insert(0, {"source": active_src, "label": f"Kamera {active_src} (Terpilih)"})
        return cameras

    @staticmethod
    def _parse_dt(val: Optional[str]) -> Optional[datetime]:
        if not val:
            return None
        s = val.strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return None

    def _prune_expired_history_locked(self, now_dt: Optional[datetime] = None) -> int:
        if self.history_retention_hours <= 0 or not self.history:
            return 0
        now_dt = now_dt or datetime.now()
        cutoff = now_dt - timedelta(hours=self.history_retention_hours)
        before = len(self.history)
        self.history = [
            h for h in self.history
            if (self._parse_dt(h.get("timestamp")) or now_dt) >= cutoff
        ]
        return before - len(self.history)

    def delete_history(
        self,
        mode: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        older_than_minutes: Optional[int] = None,
    ) -> Dict[str, Any]:
        now_dt = datetime.now()
        start_dt = self._parse_dt(start_time)
        end_dt = self._parse_dt(end_time)

        with self._lock:
            before_len = len(self.history)
            if mode == "all":
                self.history = []
            elif mode == "older_than":
                mins = max(1, int(older_than_minutes or 60))
                cutoff = now_dt - timedelta(minutes=mins)
                self.history = [
                    h for h in self.history
                    if (self._parse_dt(h.get("timestamp")) or now_dt) >= cutoff
                ]
            elif mode == "before":
                if end_dt is None:
                    raise ValueError("Format waktu batas akhir tidak valid.")
                self.history = [
                    h for h in self.history
                    if (self._parse_dt(h.get("timestamp")) or now_dt) > end_dt
                ]
            elif mode == "range":
                if start_dt is None or end_dt is None:
                    raise ValueError("Rentang waktu awal dan akhir harus diisi.")
                if start_dt > end_dt:
                    start_dt, end_dt = end_dt, start_dt
                self.history = [
                    h for h in self.history
                    if not (start_dt <= (self._parse_dt(h.get("timestamp")) or now_dt) <= end_dt)
                ]
            else:
                raise ValueError(f"Mode penghapusan tidak dikenal: {mode}")

            deleted = before_len - len(self.history)
            remaining = len(self.history)

        self._notify()
        return {"deleted_count": deleted, "remaining_count": remaining}

    def start_monitoring(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self.is_monitoring = True
            self.state = SystemState.IDLE
            self.last_error = None
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="CameraMonitorWorker")
            self._thread.start()
        self._notify()

    def stop_monitoring(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self._lock:
            self.is_monitoring = False
            self.camera_connected = False
            self.motion_detected = False
            self.human_present = False
            self.countdown_remaining = 0.0
            self.state = SystemState.IDLE
        self._notify()

    def trigger_manual_capture(self) -> None:
        self._manual_capture_event.set()

    def get_latest_preview_jpeg(self) -> Optional[bytes]:
        try:
            while not self._preview_queue.empty():
                self._latest_preview_jpeg = self._preview_queue.get_nowait()
        except queue.Empty:
            pass
        return self._latest_preview_jpeg

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        with self._lock:
            src = self.camera_source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return cap

    def _draw_rois_for_preview(self, frame: np.ndarray) -> bytes:
        vis = frame.copy()
        h, w = vis.shape[:2]
        hx1, hy1, hx2, hy2 = [int(v * s) for v, s in zip(self.roi_human, (w, h, w, h))]
        cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), (206, 214, 85), 2)
        sx1, sy1, sx2, sy2 = [int(v * s) for v, s in zip(self.roi_shoes, (w, h, w, h))]
        cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (102, 136, 20), 2)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else b""

    def _run_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        stable_start_mono: Optional[float] = None
        cooldown_start_mono: Optional[float] = None
        last_prune_mono: float = time.monotonic()
        frame_interval = 1.0 / max(1.0, self.monitor_fps)

        while not self._stop_event.is_set():
            loop_t0 = time.monotonic()

            if self._camera_switch_event.is_set():
                self._camera_switch_event.clear()
                if cap is not None:
                    cap.release()
                    cap = None

            if cap is None or not cap.isOpened():
                with self._lock:
                    self.camera_connected = False
                    self.state = SystemState.ERROR
                    self.last_error = "Kamera tidak terhubung. Mencoba reconnect..."
                self._notify()
                cap = self._open_camera()
                if cap is None:
                    self._stop_event.wait(2.0)
                    continue
                with self._lock:
                    self.camera_connected = True
                    self.last_error = None
                    self.state = SystemState.IDLE
                self._notify()

            try:
                ret, frame = cap.read()
            except cv2.error as exc:
                with self._lock:
                    self.last_error = str(exc)
                    self.camera_connected = False
                cap.release()
                cap = None
                self._stop_event.wait(0.5)
                continue
            if not ret or frame is None:
                cap.release()
                cap = None
                continue

            if self.preview_enabled:
                jpg = self._draw_rois_for_preview(frame)
                if jpg:
                    if self._preview_queue.full():
                        try:
                            self._preview_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self._preview_queue.put_nowait(jpg)

            if self._manual_capture_event.is_set():
                self._manual_capture_event.clear()
                self._execute_capture_and_classify(cap, frame)
                cooldown_start_mono = time.monotonic()
                with self._lock:
                    self.state = SystemState.COOLDOWN
                self._notify()
                continue

            monitor_frame = cv2.resize(frame, (self.monitor_width, self.monitor_height), interpolation=cv2.INTER_AREA)
            motion, human, _ = self.detector.detect_motion(monitor_frame, self.roi_human)
            now = time.monotonic()
            state_changed = False

            with self._lock:
                self.motion_detected = motion
                self.human_present = human

                if self.state == SystemState.COOLDOWN:
                    if cooldown_start_mono is not None and (now - cooldown_start_mono) >= self.cooldown_sec:
                        self.state = SystemState.IDLE
                        cooldown_start_mono = None
                        state_changed = True

                elif self.state == SystemState.IDLE:
                    if motion or human:
                        self.state = SystemState.MOTION_DETECTED
                        state_changed = True

                elif self.state == SystemState.MOTION_DETECTED:
                    self.state = SystemState.MONITORING
                    state_changed = True

                elif self.state == SystemState.MONITORING:
                    if not motion and not human:
                        self.state = SystemState.WAITING_STABLE
                        stable_start_mono = now
                        self.countdown_remaining = self.countdown_sec
                        state_changed = True

                elif self.state == SystemState.WAITING_STABLE:
                    if motion or human:
                        self.state = SystemState.MONITORING
                        stable_start_mono = None
                        self.countdown_remaining = 0.0
                        state_changed = True
                    else:
                        elapsed = now - (stable_start_mono or now)
                        self.countdown_remaining = max(0.0, self.countdown_sec - elapsed)
                        state_changed = True
                        if elapsed >= self.countdown_sec:
                            self.state = SystemState.CAPTURING
                            self.countdown_remaining = 0.0

            if self.state == SystemState.CAPTURING:
                self._execute_capture_and_classify(cap, frame)
                cooldown_start_mono = time.monotonic()
                with self._lock:
                    self.state = SystemState.COOLDOWN
                state_changed = True

            if (now - last_prune_mono) >= 10.0:
                last_prune_mono = now
                with self._lock:
                    if self._prune_expired_history_locked() > 0:
                        state_changed = True

            if state_changed:
                self._notify()

            elapsed_loop = time.monotonic() - loop_t0
            sleep_for = max(0.01, frame_interval - elapsed_loop)
            self._stop_event.wait(sleep_for)

        if cap is not None:
            cap.release()

    def _execute_capture_and_classify(self, cap: cv2.VideoCapture, fallback_frame: np.ndarray) -> None:
        with self._lock:
            self.state = SystemState.CAPTURING
        self._notify()

        # Gunakan frame asli tanpa mengubah resolusi kamera aktif.
        target_frame = fallback_frame.copy()
        shoe_crop = self.detector.crop_roi(target_frame, self.roi_shoes)

        with self._lock:
            self.state = SystemState.CLASSIFYING
        self._notify()

        t_start = time.perf_counter()
        res = self._classify_bgr_fn(shoe_crop)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        res["duration_ms"] = total_ms
        res["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ok, buf = cv2.imencode(".jpg", shoe_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

        with self._lock:
            self.capture_count += 1
            self.last_result = res
            self.last_image_b64 = img_b64
            self.history.insert(0, {
                "id": self.capture_count,
                "timestamp": res["timestamp"],
                "label": res["label"],
                "k": res["k"],
                "votes": res["votes"],
                "duration_ms": total_ms,
            })
            self._prune_expired_history_locked()
            self.history = self.history[:50]
            self.state = SystemState.COMPLETED
        self._notify()
