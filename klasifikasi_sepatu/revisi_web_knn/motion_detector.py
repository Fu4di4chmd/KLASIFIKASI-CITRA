"""Modul deteksi gerakan & keberadaan manusia yang ringan menggunakan OpenCV (MOG2 + kontur + HOG opsional).
Terpisah sepenuhnya dari modul machine learning (model_knn.py & ekstraksi_fitur_rgb_glcm.py).
"""

from typing import Any, Optional, Tuple
import cv2
import numpy as np


class MotionAndPresenceDetector:
    """Detektor gerakan berbasis MOG2 (mengabaikan bayangan) dengan pemeriksaan manusia opsional."""

    def __init__(self, sensitivity: float = 0.5, use_human_check: bool = False):
        self.sensitivity = float(np.clip(sensitivity, 0.05, 1.0))
        self.use_human_check = use_human_check
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=self._calc_var_threshold(self.sensitivity),
            detectShadows=True,
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._hog = None

    @staticmethod
    def _calc_var_threshold(sensitivity: float) -> float:
        return float(64.0 - sensitivity * 48.0)

    def set_sensitivity(self, sensitivity: float) -> None:
        self.sensitivity = float(np.clip(sensitivity, 0.05, 1.0))
        self._bg_sub.setVarThreshold(self._calc_var_threshold(self.sensitivity))

    def _get_hog(self) -> Optional[Any]:
        if self._hog is None and hasattr(cv2, "HOGDescriptor"):
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self._hog = hog
        return self._hog

    @staticmethod
    def crop_roi(frame: np.ndarray, roi_norm: Tuple[float, float, float, float]) -> np.ndarray:
        """Potong frame berdasarkan koordinat ROI ternormalisasi (x1, y1, x2, y2) dalam [0, 1]."""
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 2, int(roi_norm[0] * w)))
        y1 = max(0, min(h - 2, int(roi_norm[1] * h)))
        x2 = max(x1 + 2, min(w, int(roi_norm[2] * w)))
        y2 = max(y1 + 2, min(h, int(roi_norm[3] * h)))
        return frame[y1:y2, x1:x2]

    def detect_motion(
        self,
        frame_bgr: np.ndarray,
        roi_human: Tuple[float, float, float, float],
    ) -> Tuple[bool, bool, float]:
        """Deteksi gerakan pada ROI manusia. Mengembalikan (motion_detected, human_present, motion_ratio)."""
        roi_frame = self.crop_roi(frame_bgr, roi_human)
        fg_mask = self._bg_sub.apply(roi_frame)

        _, binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._kernel)
        binary = cv2.dilate(binary, self._kernel, iterations=1)

        roi_area = float(roi_frame.shape[0] * roi_frame.shape[1]) or 1.0
        min_contour_area = max(80.0, roi_area * (0.025 - self.sensitivity * 0.02))

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        active_area = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) >= min_contour_area)
        motion_ratio = active_area / roi_area
        motion_detected = active_area >= min_contour_area

        human_present = motion_detected
        if self.use_human_check and motion_detected and roi_frame.shape[0] >= 128 and roi_frame.shape[1] >= 64:
            hog = self._get_hog()
            if hog is not None:
                rects, _ = hog.detectMultiScale(
                    roi_frame, winStride=(8, 8), padding=(8, 8), scale=1.08
                )
                human_present = len(rects) > 0 or motion_ratio > 0.08

        return motion_detected, human_present, round(motion_ratio, 4)
