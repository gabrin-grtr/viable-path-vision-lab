"""Hardware V4L2 camera driver with zero-copy acquisition and hard locks.

This module locks down optical controls (disabling autofocus, auto-exposure,
and auto-white-balance) to prevent lighting adaptation artifacts, and extracts
raw luminance directly into a pre-allocated buffer.
"""

from __future__ import annotations

import logging
import re
import subprocess
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.core.interfaces import CameraStreamProtocol
from src.core.types import CameraConfiguration

logger = logging.getLogger(__name__)

DEFAULT_V4L2_RANGES: Dict[str, Tuple[float, float]] = {
    "exposure": (1.0, 1000.0),
    "gain": (0.0, 255.0),
    "brightness": (0.0, 255.0),
    "contrast": (0.0, 255.0),
    "hw_gamma": (72.0, 500.0),
    "backlight": (0.0, 2.0),
}


def query_v4l2_control_ranges(device_index: int) -> Dict[str, Tuple[float, float]]:
    """Queries actual V4L2 hardware min/max ranges for standard optical controls."""
    ranges = dict(DEFAULT_V4L2_RANGES)
    try:
        res = subprocess.run(
            ["v4l2-ctl", "--device", f"/dev/video{device_index}", "--list-ctrls"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode != 0:
            return ranges

        for line in res.stdout.splitlines():
            m = re.search(r"min=(-?\d+)\s+max=(-?\d+)", line)
            if not m:
                continue
            c_min, c_max = float(m.group(1)), float(m.group(2))
            if c_max <= c_min:
                continue
            low_line = line.lower()
            if "exposure_time_absolute" in low_line or "exposure_absolute" in low_line:
                ranges["exposure"] = (c_min, c_max)
            elif re.search(r"\bgain\b", low_line):
                ranges["gain"] = (c_min, c_max)
            elif re.search(r"\bbrightness\b", low_line):
                ranges["brightness"] = (c_min, c_max)
            elif re.search(r"\bcontrast\b", low_line):
                ranges["contrast"] = (c_min, c_max)
            elif re.search(r"\bgamma\b", low_line):
                ranges["hw_gamma"] = (c_min, c_max)
            elif "backlight_compensation" in low_line:
                ranges["backlight"] = (c_min, c_max)
    except Exception:
        pass
    return ranges


def map_pct_to_hw(pct: float, hw_min: float, hw_max: float) -> float:
    """Maps normalized percentage [0.0, 100.0] linearly to hardware register range [hw_min, hw_max]."""
    clamped = max(0.0, min(100.0, float(pct))) / 100.0
    return hw_min + clamped * (hw_max - hw_min)


def map_exp_pct_to_hw(pct: float, hw_min: float, hw_max: float) -> float:
    """Maps exposure percentage [0.0, 100.0] logarithmically (EV stops) to [hw_min, hw_max]."""
    clamped = max(0.0, min(100.0, float(pct))) / 100.0
    safe_min = max(1.0, float(hw_min))
    safe_max = max(safe_min, float(hw_max))
    return safe_min * ((safe_max / safe_min) ** clamped)


def map_norm_to_hw(norm: float, hw_min: float, hw_max: float) -> float:
    """Maps centered bipolar value [-1.0, +1.0] to hardware register range [hw_min, hw_max]."""
    clamped = max(-1.0, min(1.0, float(norm)))
    alpha = (clamped + 1.0) * 0.5
    return hw_min + alpha * (hw_max - hw_min)


class DynamicExposurePreProcessor:
    """Closed-loop hardware AE/Gain regulator + local CLAHE tone compressor.

    Runs prior to SpatialMorphology so both indoor and outdoor lighting transitions
    remain centered within the sensor's usable dynamic range without clipping.
    """

    def __init__(
        self,
        hw_ranges: Dict[str, Tuple[float, float]],
        dynamic_ae_enabled: bool = True,
        target_luma_pct: float = 48.0,
        max_sat_pct: float = 2.0,
        ae_speed: float = 0.35,
        clahe_strength: float = 0.35,
        exposure_pct: float = 45.0,
        gain_pct: float = 15.0,
    ) -> None:
        self.hw_ranges = hw_ranges
        self.dynamic_ae_enabled = bool(dynamic_ae_enabled)
        self.target_luma_pct = max(20.0, min(80.0, float(target_luma_pct)))
        self.max_sat_pct = max(0.5, min(15.0, float(max_sat_pct)))
        self.ae_speed = max(0.05, min(1.0, float(ae_speed)))
        self.clahe_strength = max(0.0, min(1.0, float(clahe_strength)))
        self.exposure_pct = max(0.0, min(100.0, float(exposure_pct)))
        self.gain_pct = max(0.0, min(100.0, float(gain_pct)))

        self._frame_counter = 0
        self._last_applied_exp = -1.0
        self._last_applied_gain = -1.0
        self._clahe = None
        self._last_clahe_strength = -1.0

    def _get_clahe(self):
        if self.clahe_strength <= 0.0:
            return None
        if self._clahe is None or abs(self.clahe_strength - self._last_clahe_strength) > 1e-4:
            clip_limit = 1.0 + 4.0 * self.clahe_strength  # [1.0, 5.0]
            self._clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(4, 4))
            self._last_clahe_strength = self.clahe_strength
        return self._clahe

    def compute_stats(self, raw_luma_frame: np.ndarray) -> Dict[str, float]:
        """Computes raw sensor luminance statistics (ground-weighted lower 2/3 for AE)."""
        h = raw_luma_frame.shape[0]
        ground_roi = raw_luma_frame[h // 3 :, :]
        luma_mean = float(np.mean(ground_roi))
        luma_pct = (luma_mean / 255.0) * 100.0
        luma_std = float(np.std(raw_luma_frame))
        total_px = float(raw_luma_frame.size)
        clip_high_pct = (float(np.count_nonzero(raw_luma_frame >= 250)) / total_px) * 100.0
        clip_low_pct = (float(np.count_nonzero(raw_luma_frame <= 5)) / total_px) * 100.0
        return {
            "luma_mean": round(luma_mean, 1),
            "luma_pct": round(luma_pct, 1),
            "luma_std": round(luma_std, 1),
            "clip_high_pct": round(clip_high_pct, 2),
            "clip_low_pct": round(clip_low_pct, 2),
            "exposure_pct": round(self.exposure_pct, 1),
            "gain_pct": round(self.gain_pct, 1),
        }

    def process(
        self,
        luma_frame: np.ndarray,
        capture_device: Optional[cv2.VideoCapture] = None,
    ) -> Dict[str, float]:
        """Updates closed-loop hardware AE/Gain if enabled and applies local CLAHE compression."""
        stats = self.compute_stats(luma_frame)
        self._frame_counter += 1

        if self.dynamic_ae_enabled and (self._frame_counter % 4 == 0):
            err_pct = self.target_luma_pct - stats["luma_pct"]
            delta = 0.0

            if stats["clip_high_pct"] > self.max_sat_pct:
                # Highlight protection overrides mean target to prevent outdoor blowout
                sat_excess = stats["clip_high_pct"] - self.max_sat_pct
                delta = -max(1.0, self.ae_speed * 2.5 * sat_excess)
            elif abs(err_pct) > 3.5:
                delta = self.ae_speed * 0.35 * err_pct

            delta = max(-6.0, min(6.0, delta))

            if delta < 0.0:
                # Too bright: drop Gain first (reduce noise), then lower Exposure
                if self.gain_pct > 0.0:
                    self.gain_pct = max(0.0, self.gain_pct + delta * 2.0)
                else:
                    self.exposure_pct = max(5.0, self.exposure_pct + delta)
            elif delta > 0.0:
                # Too dark: raise Exposure up to 85% first, then boost Gain indoors
                if self.exposure_pct < 85.0:
                    self.exposure_pct = min(85.0, self.exposure_pct + delta)
                else:
                    self.gain_pct = min(80.0, self.gain_pct + delta * 1.5)

            if capture_device is not None and capture_device.isOpened():
                if abs(self.exposure_pct - self._last_applied_exp) >= 0.5:
                    exp_hw = map_exp_pct_to_hw(self.exposure_pct, *self.hw_ranges["exposure"])
                    capture_device.set(cv2.CAP_PROP_EXPOSURE, exp_hw)
                    self._last_applied_exp = self.exposure_pct
                if abs(self.gain_pct - self._last_applied_gain) >= 0.5:
                    gain_hw = map_pct_to_hw(self.gain_pct, *self.hw_ranges["gain"])
                    capture_device.set(cv2.CAP_PROP_GAIN, gain_hw)
                    self._last_applied_gain = self.gain_pct

            stats["exposure_pct"] = round(self.exposure_pct, 1)
            stats["gain_pct"] = round(self.gain_pct, 1)

        clahe = self._get_clahe()
        if clahe is not None:
            luma_frame[:] = clahe.apply(luma_frame)

        return stats


class CameraDriver(CameraStreamProtocol):
    """V4L2 hardware driver for capturing low-resolution raw luminance frames."""

    def __init__(self, configuration: CameraConfiguration) -> None:
        self._configuration = configuration
        self._capture_device: Optional[cv2.VideoCapture] = None
        self._initialize_device()

    def _initialize_device(self) -> None:
        """Initializes the V4L2 video capture device and applies optical locks."""
        device_index = self._configuration.device_index
        logger.info("Opening video capture device at index: %d", device_index)

        # Use V4L2 backend on Linux systems for direct kernel driver control
        self._capture_device = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
        if not self._capture_device.isOpened():
            # Fallback to default backend if V4L2 specifically fails
            logger.warning(
                "Failed to open device %d with V4L2 backend, falling back to default.",
                device_index,
            )
            self._capture_device = cv2.VideoCapture(device_index)

        if not self._capture_device.isOpened():
            error_message = f"Unable to open video capture device at index {device_index}"
            logger.error(error_message)
            raise RuntimeError(error_message)

        # Prefer MJPG and minimal ring buffer to avoid USB 2.0 bandwidth/select() stalls on RP4
        self._capture_device.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
        self._capture_device.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

        # Set resolution and framerate
        self._capture_device.set(
            cv2.CAP_PROP_FRAME_WIDTH, float(self._configuration.width)
        )
        self._capture_device.set(
            cv2.CAP_PROP_FRAME_HEIGHT, float(self._configuration.height)
        )
        self._capture_device.set(
            cv2.CAP_PROP_FPS, float(self._configuration.target_fps)
        )

        # Load optical calibration profile from config/camera_calibration.json if present
        calibration = self._load_calibration_file(device_index)
        hw_ranges = query_v4l2_control_ranges(device_index)

        # Determine optical control values (standard abstract domains take precedence over legacy raw values)
        auto_exposure_enabled = (
            calibration.get("auto_exposure", self._configuration.auto_exposure_enabled)
            if calibration
            else self._configuration.auto_exposure_enabled
        )

        if calibration and "exposure_pct" in calibration:
            exp_hw = map_exp_pct_to_hw(float(calibration["exposure_pct"]), *hw_ranges["exposure"])
        elif calibration and "exposure_absolute" in calibration:
            exp_hw = float(calibration["exposure_absolute"])
        else:
            exp_hw = map_exp_pct_to_hw(45.0, *hw_ranges["exposure"])

        if calibration and "gain_pct" in calibration:
            gain_hw = map_pct_to_hw(float(calibration["gain_pct"]), *hw_ranges["gain"])
        elif calibration and "gain" in calibration:
            gain_hw = float(calibration["gain"])
        else:
            gain_hw = map_pct_to_hw(15.0, *hw_ranges["gain"])

        if calibration and "brightness_norm" in calibration:
            bright_hw = map_norm_to_hw(float(calibration["brightness_norm"]), *hw_ranges["brightness"])
        elif calibration and "brightness" in calibration:
            bright_hw = float(calibration["brightness"])
        else:
            bright_hw = map_norm_to_hw(-0.10, *hw_ranges["brightness"])

        if calibration and "contrast_norm" in calibration:
            contrast_hw = map_norm_to_hw(float(calibration["contrast_norm"]), *hw_ranges["contrast"])
        elif calibration and "contrast" in calibration:
            contrast_hw = float(calibration["contrast"])
        else:
            contrast_hw = map_norm_to_hw(-0.30, *hw_ranges["contrast"])

        hw_gamma_pct = float(calibration.get("hw_gamma_pct", 25.0)) if calibration else 25.0
        hw_gamma_val = map_pct_to_hw(hw_gamma_pct, *hw_ranges["hw_gamma"])

        backlight_val = float(calibration.get("backlight_comp", 1)) if calibration else 1.0
        backlight_val = max(hw_ranges["backlight"][0], min(hw_ranges["backlight"][1], backlight_val))

        # Optical locks to ensure consistent exposure and biological light consistency
        if not self._configuration.autofocus_enabled:
            self._capture_device.set(cv2.CAP_PROP_AUTOFOCUS, 0.0)

        if not auto_exposure_enabled:
            self._capture_device.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
            self._capture_device.set(cv2.CAP_PROP_EXPOSURE, exp_hw)
            logger.info("Manual exposure set to hw=%.1f (range=%s)", exp_hw, hw_ranges["exposure"])
        else:
            self._capture_device.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3.0)
            logger.info("Auto-exposure engaged.")

        self._capture_device.set(cv2.CAP_PROP_GAIN, gain_hw)
        self._capture_device.set(cv2.CAP_PROP_BRIGHTNESS, bright_hw)
        self._capture_device.set(cv2.CAP_PROP_CONTRAST, contrast_hw)
        self._capture_device.set(cv2.CAP_PROP_GAMMA, hw_gamma_val)
        self._capture_device.set(cv2.CAP_PROP_BACKLIGHT, backlight_val)

        self._preprocessor = DynamicExposurePreProcessor(
            hw_ranges=hw_ranges,
            dynamic_ae_enabled=bool(calibration.get("dynamic_ae_enabled", True)) if calibration else True,
            target_luma_pct=float(calibration.get("target_luma_pct", 48.0)) if calibration else 48.0,
            max_sat_pct=float(calibration.get("max_sat_pct", 2.0)) if calibration else 2.0,
            ae_speed=float(calibration.get("ae_speed", 0.35)) if calibration else 0.35,
            clahe_strength=float(calibration.get("clahe_strength", 0.35)) if calibration else 0.35,
            exposure_pct=float(calibration.get("exposure_pct", 45.0)) if calibration else 45.0,
            gain_pct=float(calibration.get("gain_pct", 15.0)) if calibration else 15.0,
        )

        if not self._configuration.auto_white_balance_enabled:
            self._capture_device.set(cv2.CAP_PROP_AUTO_WB, 0.0)

        logger.info(
            "Camera initialized at %dx%d @ %d FPS (Calibration applied: %s)",
            self._configuration.width,
            self._configuration.height,
            self._configuration.target_fps,
            "Yes" if calibration else "Default",
        )

    def _load_calibration_file(self, device_index: int) -> Optional[dict]:
        """Loads camera_calibration.json if it exists and matches the target device index."""
        import json
        from pathlib import Path

        calibration_paths = [
            Path("config/camera_calibration.json"),
            Path(__file__).resolve().parent.parent.parent / "config" / "camera_calibration.json",
        ]

        for path in calibration_paths:
            if path.exists():
                try:
                    with path.open("r", encoding="utf-8") as file_handle:
                        data = json.load(file_handle)
                        if data.get("device_index", device_index) == device_index:
                            logger.info("Loaded optical calibration from %s for device %d", str(path), device_index)
                            return data
                except Exception as error:
                    logger.warning("Failed to parse calibration file %s: %s", str(path), str(error))

        return None

    def read_frame(self, out_buffer: np.ndarray) -> bool:
        """Reads a single luminance frame into the pre-allocated buffer."""
        if self._capture_device is None or not self._capture_device.isOpened():
            logger.error("Attempted to read from an uninitialized or closed camera device.")
            return False

        success, frame = self._capture_device.read()
        if not success or frame is None:
            logger.warning("Camera driver failed to retrieve video frame.")
            return False

        if frame.shape[0] != out_buffer.shape[0] or frame.shape[1] != out_buffer.shape[1]:
            frame = cv2.resize(frame, (out_buffer.shape[1], out_buffer.shape[0]), interpolation=cv2.INTER_AREA)

        # Extract luminance directly to avoid color space conversion overhead
        if frame.ndim == 2:
            # Frame is already single-channel grayscale
            np.copyto(out_buffer, frame)
        elif frame.ndim == 3:
            # Frame is multi-channel (e.g., BGR), convert directly into destination buffer
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY, dst=out_buffer)
        else:
            logger.error("Unexpected frame dimension: %s", str(frame.shape))
            return False

        # Execute dynamic pre-processing (closed-loop AE/Gain + CLAHE) prior to morphology
        if hasattr(self, "_preprocessor") and self._preprocessor is not None:
            self._preprocessor.process(out_buffer, self._capture_device)

        return True

    def release(self) -> None:
        """Releases the camera device and associated hardware resources."""
        if self._capture_device is not None and self._capture_device.isOpened():
            logger.info("Releasing video capture device.")
            self._capture_device.release()
            self._capture_device = None

