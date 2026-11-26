"""Interactive Camera Calibration Suite and Optical Tuning Tool.

Provides device scanning, real-time exposure/gain/contrast adjustment,
dual-panel live visualization (Raw Luma vs Binary Mask with Canonical Quad),
and configuration persistence to config/camera_calibration.json.

Supports both native OpenCV GUI and an interactive Web Dashboard fallback.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
import threading
import time
import subprocess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

# Ensure project root is available in sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np

from src.core.types import (
    CalibrationProfile,
    CameraConfiguration,
    PipelineConfiguration,
    StaticBufferPool,
    VisionConfiguration,
)
from src.drivers.camera_driver import (
    DynamicExposurePreProcessor,
    map_exp_pct_to_hw,
    map_norm_to_hw,
    map_pct_to_hw,
    query_v4l2_control_ranges,
)
from src.pipeline.geometry_extractor import GeometryExtractor
from src.pipeline.spatial_morphology import SpatialMorphology

logger = logging.getLogger("calibrate_camera")

CALIBRATION_FILE_PATH = Path(_project_root) / "config" / "camera_calibration.json"


def scan_video_devices() -> List[Dict[str, object]]:
    """Scans and diagnoses available /dev/video* devices."""
    detected_devices: List[Dict[str, object]] = []

    video_nodes = sorted(
        Path("/dev").glob("video*"),
        key=lambda p: int(p.name.replace("video", ""))
        if p.name.replace("video", "").isdigit()
        else 999,
    )

    for node in video_nodes:
        suffix = node.name.replace("video", "")
        if not suffix.isdigit():
            continue

        index = int(suffix)
        device_path = str(node)

        # Fast-skip Raspberry Pi internal hardware codec/ISP/decoder virtual nodes
        sys_name_file = Path(f"/sys/class/video4linux/video{index}/name")
        if sys_name_file.exists():
            try:
                dev_name = sys_name_file.read_text(encoding="utf-8", errors="ignore").lower()
                if any(skip in dev_name for skip in ("bcm2835-codec", "bcm2835-isp", "rpi-hevc", "pispbe")):
                    continue
            except OSError:
                pass

        # Query V4L2 capabilities before opening the device with OpenCV
        try:
            result = subprocess.run(
                [
                    "v4l2-ctl",
                    "--device",
                    device_path,
                    "--all",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )

            if result.returncode != 0:
                continue

            capabilities = result.stdout

            # Skip codec/ISP/metadata nodes that are not real camera capture devices
            if any(skip in capabilities.lower() for skip in ("bcm2835-codec", "bcm2835-isp", "rpi-hevc", "pispbe")):
                continue
            if (
                "Video Capture" not in capabilities
                and "Video Capture Multiplanar" not in capabilities
            ):
                continue

        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            OSError,
        ):
            logger.debug(
                "Could not query V4L2 capabilities for %s",
                device_path,
            )
            continue

        capture: Optional[cv2.VideoCapture] = None

        try:
            capture = cv2.VideoCapture(
                device_path,
                cv2.CAP_V4L2,
            )

            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(device_path)

            if not capture.isOpened():
                continue

            width = int(
                capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            )
            height = int(
                capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )
            fps = int(
                capture.get(cv2.CAP_PROP_FPS)
            )
            backend = capture.getBackendName()

            # Read a test frame to verify actual image stream vs metadata node
            success, frame = capture.read()
            is_valid_video = (
                success
                and frame is not None
                and frame.size > 0
            )

            detected_devices.append(
                {
                    "index": index,
                    "path": device_path,
                    "backend": backend,
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "is_video_stream": is_valid_video,
                }
            )

        except Exception as error:
            logger.debug(
                "Could not probe video device %s: %s",
                device_path,
                str(error),
            )

        finally:
            if capture is not None:
                capture.release()

    return detected_devices

class CameraCalibrationController:
    """Manages optical camera parameters, interactive controls, and persistence."""

    def __init__(
        self,
        config_path: Path,
        initial_device_index: int = 0,
    ) -> None:
        self.config_path = config_path
        self.vision_config = VisionConfiguration.from_json_file(config_path)

        self.device_index = initial_device_index
        # Standard abstract parameter domains (hardware-agnostic)
        self.exposure_pct = 45.0       # [0.0, 100.0] % (logarithmic EV stops)
        self.gain_pct = 15.0           # [0.0, 100.0] %
        self.brightness_norm = 0.00    # [-1.0, +1.0] (0.0 = neutral midpoint)
        self.contrast_norm = -0.30     # [-1.0, +1.0] (negative compresses harsh sensor contrast)
        self.hw_gamma_pct = 25.0       # [0.0, 100.0] % (camera ISP hardware gamma compression)
        self.backlight_comp = 1        # [0, 1, 2] (camera ISP backlight/DR compensation)
        self.threshold_offset = 0      # [-50, +50] 8-bit luma units
        self.auto_exposure = False
        self.gamma = 0.80              # [0.30, 1.80] software photometric LUT

        # Dynamic Pre-Processing parameters (Indoor <-> Outdoor adaptation)
        self.dynamic_ae_enabled = True
        self.target_luma_pct = 48.0    # [20.0, 80.0] %
        self.max_sat_pct = 2.0         # [0.5, 15.0] %
        self.ae_speed = 0.35           # [0.05, 1.00]
        self.clahe_strength = 0.35     # [0.00, 1.00]

        self.hw_ranges = query_v4l2_control_ranges(self.device_index)
        self.luma_stats: Dict[str, float] = {
            "luma_mean": 0.0,
            "luma_pct": 0.0,
            "luma_std": 0.0,
            "clip_high_pct": 0.0,
            "clip_low_pct": 0.0,
            "exposure_pct": self.exposure_pct,
            "gain_pct": self.gain_pct,
        }

        self._load_existing_calibration()

        self.preprocessor = DynamicExposurePreProcessor(
            hw_ranges=self.hw_ranges,
            dynamic_ae_enabled=self.dynamic_ae_enabled,
            target_luma_pct=self.target_luma_pct,
            max_sat_pct=self.max_sat_pct,
            ae_speed=self.ae_speed,
            clahe_strength=self.clahe_strength,
            exposure_pct=self.exposure_pct,
            gain_pct=self.gain_pct,
        )

        # Allocate image buffers (160x120)
        self.width = self.vision_config.camera.width
        self.height = self.vision_config.camera.height
        self.buffers = StaticBufferPool(self.width, self.height)

        # Pipeline engines
        self.morphology_engine = SpatialMorphology(
            self.vision_config.pipeline, self.height, self.width
        )
        self.morphology_engine.set_gamma(self.gamma)
        self.geometry_engine = GeometryExtractor(
            self.vision_config.pipeline,
            self.vision_config.ipm_lut_centimeters,
            self.height,
            self.width,
        )

        # Dual panel canvas (640x240 RGB)
        self.canvas = np.zeros((240, 640, 3), dtype=np.uint8)
        self.latest_jpeg: Optional[bytes] = None
        self.lock = threading.Lock()

        # Capture device
        self.capture_device: Optional[cv2.VideoCapture] = None
        self._open_device(self.device_index)

    def _load_existing_calibration(self) -> None:
        """Loads saved calibration parameters if available."""
        if CALIBRATION_FILE_PATH.exists():
            try:
                with CALIBRATION_FILE_PATH.open("r", encoding="utf-8") as file_handle:
                    data = json.load(file_handle)

                    self.auto_exposure = bool(data.get("auto_exposure", self.auto_exposure))
                    if "exposure_pct" in data:
                        self.exposure_pct = float(data["exposure_pct"])
                    if "gain_pct" in data:
                        self.gain_pct = float(data["gain_pct"])
                    if "brightness_norm" in data:
                        self.brightness_norm = float(data["brightness_norm"])
                    if "contrast_norm" in data:
                        self.contrast_norm = float(data["contrast_norm"])
                    if "hw_gamma_pct" in data:
                        self.hw_gamma_pct = float(data["hw_gamma_pct"])
                    if "backlight_comp" in data:
                        self.backlight_comp = int(data["backlight_comp"])
                    if "dynamic_ae_enabled" in data:
                        self.dynamic_ae_enabled = bool(data["dynamic_ae_enabled"])
                    if "target_luma_pct" in data:
                        self.target_luma_pct = float(data["target_luma_pct"])
                    if "max_sat_pct" in data:
                        self.max_sat_pct = float(data["max_sat_pct"])
                    if "ae_speed" in data:
                        self.ae_speed = float(data["ae_speed"])
                    if "clahe_strength" in data:
                        self.clahe_strength = float(data["clahe_strength"])

                    self.threshold_offset = int(data.get("threshold_offset", self.threshold_offset))
                    self.gamma = float(data.get("gamma", self.gamma))

                    logger.info(
                        "Loaded initial calibration from %s",
                        str(CALIBRATION_FILE_PATH),
                    )

            except Exception as error:
                logger.warning(
                    "Could not read calibration file: %s",
                    str(error),
                )

    def set_gamma(self, gamma: float) -> None:
        """Updates pipeline gamma LUT for midtone expansion."""
        self.gamma = max(0.1, min(2.5, gamma))
        self.morphology_engine.set_gamma(self.gamma)

    def _open_device(self, index: int) -> None:
        """Opens the selected video device."""
        device_path = f"/dev/video{index}"

        if self.capture_device is not None:
            self.capture_device.release()
            self.capture_device = None

        self.device_index = index
        self.hw_ranges = query_v4l2_control_ranges(index)
        if hasattr(self, "preprocessor"):
            self.preprocessor.hw_ranges = self.hw_ranges

        logger.info(
            "Opening capture device: %s (V4L2 ranges: %s)",
            device_path,
            self.hw_ranges,
        )

        self.capture_device = cv2.VideoCapture(
            device_path,
            cv2.CAP_V4L2,
        )

        if not self.capture_device.isOpened():
            self.capture_device.release()
            self.capture_device = cv2.VideoCapture(device_path)

        if not self.capture_device.isOpened():
            logger.error(
                "Failed to open capture device: %s",
                device_path,
            )
            return

        self.capture_device.set(
            cv2.CAP_PROP_FOURCC,
            float(cv2.VideoWriter_fourcc(*"MJPG")),
        )
        self.capture_device.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
        self.capture_device.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            float(self.width),
        )
        self.capture_device.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            float(self.height),
        )
        self.capture_device.set(
            cv2.CAP_PROP_FPS,
            float(self.vision_config.camera.target_fps),
        )
        self._consecutive_read_failures = 0

        # Apply controls
        self.apply_controls()

    def apply_controls(self) -> None:
        """Maps abstract standard domains to hardware V4L2 register values and applies them."""
        if self.capture_device is None or not self.capture_device.isOpened():
            return

        # Optical locks
        self.capture_device.set(cv2.CAP_PROP_AUTOFOCUS, 0.0)
        self.capture_device.set(cv2.CAP_PROP_AUTO_WB, 0.0)

        exp_hw = map_exp_pct_to_hw(self.exposure_pct, *self.hw_ranges["exposure"])
        gain_hw = map_pct_to_hw(self.gain_pct, *self.hw_ranges["gain"])
        bright_hw = map_norm_to_hw(self.brightness_norm, *self.hw_ranges["brightness"])
        contrast_hw = map_norm_to_hw(self.contrast_norm, *self.hw_ranges["contrast"])
        hw_gamma_val = map_pct_to_hw(self.hw_gamma_pct, *self.hw_ranges["hw_gamma"])
        backlight_val = max(self.hw_ranges["backlight"][0], min(self.hw_ranges["backlight"][1], float(self.backlight_comp)))

        if not self.auto_exposure:
            self.capture_device.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
            self.capture_device.set(cv2.CAP_PROP_EXPOSURE, exp_hw)
        else:
            self.capture_device.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3.0)

        self.capture_device.set(cv2.CAP_PROP_GAIN, gain_hw)
        self.capture_device.set(cv2.CAP_PROP_BRIGHTNESS, bright_hw)
        self.capture_device.set(cv2.CAP_PROP_CONTRAST, contrast_hw)
        self.capture_device.set(cv2.CAP_PROP_GAMMA, hw_gamma_val)
        self.capture_device.set(cv2.CAP_PROP_BACKLIGHT, backlight_val)

        if hasattr(self, "preprocessor"):
            self.preprocessor.dynamic_ae_enabled = self.dynamic_ae_enabled
            self.preprocessor.target_luma_pct = self.target_luma_pct
            self.preprocessor.max_sat_pct = self.max_sat_pct
            self.preprocessor.ae_speed = self.ae_speed
            self.preprocessor.clahe_strength = self.clahe_strength
            self.preprocessor.exposure_pct = self.exposure_pct
            self.preprocessor.gain_pct = self.gain_pct

    def save_calibration(self) -> None:
        """Serializes abstract calibrated parameters to config/camera_calibration.json."""
        calibration_data = {
            "device_index": self.device_index,
            "auto_exposure": self.auto_exposure,
            "exposure_pct": round(self.exposure_pct, 2),
            "gain_pct": round(self.gain_pct, 2),
            "brightness_norm": round(self.brightness_norm, 3),
            "contrast_norm": round(self.contrast_norm, 3),
            "hw_gamma_pct": round(self.hw_gamma_pct, 2),
            "backlight_comp": int(self.backlight_comp),
            "dynamic_ae_enabled": bool(self.dynamic_ae_enabled),
            "target_luma_pct": round(self.target_luma_pct, 1),
            "max_sat_pct": round(self.max_sat_pct, 2),
            "ae_speed": round(self.ae_speed, 2),
            "clahe_strength": round(self.clahe_strength, 2),
            "threshold_offset": self.threshold_offset,
            "gamma": round(self.gamma, 2),
            "calibrated_timestamp": datetime.datetime.now().isoformat(),
        }

        CALIBRATION_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CALIBRATION_FILE_PATH.open("w", encoding="utf-8") as file_handle:
            json.dump(calibration_data, file_handle, indent=2)

        logger.info("Saved camera calibration to: %s", str(CALIBRATION_FILE_PATH))

    def process_frame(self) -> bool:
        """Captures a frame, processes the pipeline, and updates the canvas."""
        if self.capture_device is None or not self.capture_device.isOpened():
            return False

        success, frame = self.capture_device.read()
        if not success or frame is None:
            self._consecutive_read_failures = getattr(self, "_consecutive_read_failures", 0) + 1
            if self._consecutive_read_failures == 1 or self._consecutive_read_failures % 15 == 0:
                logger.warning(
                    "Camera read failed (%d consecutive) on /dev/video%d",
                    self._consecutive_read_failures,
                    self.device_index,
                )
            if self._consecutive_read_failures >= 15:
                logger.warning("Attempting camera stream recovery on /dev/video%d...", self.device_index)
                self._open_device(self.device_index)
            return False

        self._consecutive_read_failures = 0

        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

        # Convert to raw luminance
        if frame.ndim == 2:
            np.copyto(self.buffers.raw_luma_frame, frame)
        elif frame.ndim == 3:
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY, dst=self.buffers.raw_luma_frame)

        # Compute dynamic pre-processing (Closed-loop HW AE/Gain + CLAHE prior to morphology)
        stats = self.preprocessor.process(self.buffers.raw_luma_frame, self.capture_device)
        if self.dynamic_ae_enabled:
            self.exposure_pct = self.preprocessor.exposure_pct
            self.gain_pct = self.preprocessor.gain_pct
        with self.lock:
            self.luma_stats = stats

        # Morphology processing
        self.morphology_engine.process(
            raw_luma_frame=self.buffers.raw_luma_frame,
            blurred_buffer=self.buffers.blurred_frame,
            gradient_buffer=self.buffers.morphological_gradient_frame,
            binary_mask_buffer=self.buffers.binary_obstacle_mask,
        )

        # Apply threshold offset if non-zero
        if self.threshold_offset != 0:
            adjusted_threshold = int(
                np.clip(
                    self.morphology_engine.calibration_profile.dynamic_threshold
                    + self.threshold_offset,
                    10,
                    200,
                )
            )
            cv2.threshold(
                self.buffers.morphological_gradient_frame,
                adjusted_threshold,
                255,
                cv2.THRESH_BINARY,
                dst=self.buffers.binary_obstacle_mask,
            )

        photometric_confidence = self.morphology_engine.calculate_photometric_confidence(self.buffers.raw_luma_frame)

        # Geometry extraction
        topological_frame = self.geometry_engine.extract(
            binary_obstacle_mask=self.buffers.binary_obstacle_mask,
            traversable_ground_mask=self.buffers.traversable_ground_mask,
            labels_buffer=self.buffers.labels_buffer,
            calibration_profile=self.morphology_engine.calibration_profile,
            photometric_confidence=photometric_confidence,
        )

        # Render dual panel canvas (640x240)
        self._render_dual_panel(topological_frame)

        # Compress to JPEG
        _, jpeg = cv2.imencode(".jpg", self.canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            self.latest_jpeg = jpeg.tobytes()

        return True

    def _render_dual_panel(self, frame: object) -> None:
        """Draws Panel 1 (Raw Luma) and Panel 2 (Binary + Canonical Quad)."""
        # Panel 1: Raw Luminance with safe crest overlay
        raw_bgr = cv2.cvtColor(self.buffers.raw_luma_frame, cv2.COLOR_GRAY2BGR)
        safe_crest_row = int(self.height * (1.0 - self.vision_config.pipeline.safe_crest_fraction))
        cv2.line(raw_bgr, (0, safe_crest_row), (self.width, safe_crest_row), (0, 255, 0), 1)
        # Strict ROI rectangle
        cv2.rectangle(raw_bgr, (20, 80), (140, 119), (255, 255, 0), 1)

        panel_raw = cv2.resize(raw_bgr, (320, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel_raw, "Panel 1: Raw Luma + Crest ROI", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # Panel 2: Binary Mask with Canonical Quadrilateral
        mask_bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        mask_bgr[self.buffers.traversable_ground_mask > 0] = (30, 160, 40)   # Green traversable
        mask_bgr[self.buffers.binary_obstacle_mask > 0] = (30, 30, 180)     # Red obstacle

        # Draw Canonical Quadrilateral: V0 -> V1 -> V2 -> V3 -> V0
        polyline = getattr(frame, "polyline", ())
        if len(polyline) == 4:
            quad_pts = np.array(
                [[polyline[0].x, polyline[0].y],
                 [polyline[1].x, polyline[1].y],
                 [polyline[2].x, polyline[2].y],
                 [polyline[3].x, polyline[3].y]],
                dtype=np.int32,
            )
            cv2.polylines(mask_bgr, [quad_pts], isClosed=True, color=(0, 255, 255), thickness=1)

            # Draw labeled vertices
            colors = [(255, 0, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255)]
            labels = ["V0", "V1", "V2", "V3"]
            for idx, (vertex, color, label) in enumerate(zip(polyline, colors, labels)):
                cv2.circle(mask_bgr, (vertex.x, vertex.y), 2, color, -1)

        panel_mask = cv2.resize(mask_bgr, (320, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel_mask, "Panel 2: Binary + Canonical Quad", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(
            panel_mask,
            f"PhotoConf: {getattr(frame, 'photometric_confidence', 0)} | State: {getattr(frame, 'macro_state', '').name if hasattr(getattr(frame, 'macro_state', None), 'name') else ''}",
            (8, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        self.canvas[0:240, 0:320] = panel_raw
        self.canvas[0:240, 320:640] = panel_mask
        cv2.line(self.canvas, (320, 0), (320, 240), (80, 80, 80), 1)

    def release(self) -> None:
        """Releases the camera device."""
        if self.capture_device is not None:
            self.capture_device.release()
            self.capture_device = None


# Web GUI Server for headless Linux environments
WEB_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Camera Calibration Tool - Viable Path Vision Lab</title>
    <style>
        body { margin: 0; padding: 20px; background-color: #0f141c; color: #e6edf3; font-family: sans-serif; text-align: center; }
        h1 { color: #58a6ff; font-size: 22px; margin-bottom: 5px; }
        .dashboard { display: flex; flex-wrap: wrap; justify-content: center; gap: 20px; margin-top: 15px; }
        .view-panel { border: 2px solid #30363d; border-radius: 8px; overflow: hidden; background: #000; }
        .controls-panel { width: 340px; text-align: left; background: #161b22; padding: 15px 20px; border-radius: 8px; border: 1px solid #30363d; }
        .control-group { margin-bottom: 12px; }
        .control-group label { display: block; font-size: 13px; font-weight: 600; margin-bottom: 4px; color: #8b949e; }
        .control-group input[type=range] { width: 100%; }
        .control-group select {
            width: 100%;
            padding: 6px;
            background: #0f141c;
            color: #e6edf3;
            border: 1px solid #30363d;
            border-radius: 4px;
        }
        .val-badge { float: right; color: #58a6ff; font-variant-numeric: tabular-nums; }
        .meter-box { background: #0f141c; border: 1px solid #30363d; border-radius: 6px; padding: 10px; margin-bottom: 14px; font-size: 12px; }
        .meter-status { font-weight: bold; padding: 2px 8px; border-radius: 10px; font-size: 11px; float: right; }
        .st-ok { background: rgba(35,134,54,0.25); color: #7ee787; border: 1px solid #238636; }
        .st-sat { background: rgba(218,54,51,0.25); color: #ff7b72; border: 1px solid #da3633; }
        .st-dark { background: rgba(210,153,34,0.25); color: #e3b341; border: 1px solid #d29922; }
        .meter-bar { width: 100%; height: 8px; background: #21262d; border-radius: 4px; margin: 8px 0; position: relative; overflow: hidden; }
        .meter-fill { height: 100%; background: #58a6ff; width: 50%; transition: width 0.15s; }
        .meter-target { position: absolute; left: 45%; width: 10%; top: 0; bottom: 0; border-left: 1px dashed #7ee787; border-right: 1px dashed #7ee787; }
        button.btn-preset { width: 100%; padding: 8px; background-color: #1f6feb; border: none; border-radius: 6px; color: #fff; font-size: 13px; font-weight: 600; cursor: pointer; margin-bottom: 10px; }
        button.btn-save { width: 100%; padding: 10px; background-color: #238636; border: none; border-radius: 6px; color: #fff; font-size: 15px; font-weight: bold; cursor: pointer; margin-top: 10px; }
        button.btn-save:hover { background-color: #2ea043; }
        .msg { margin-top: 10px; font-size: 13px; color: #7ee787; text-align: center; }
    </style>
</head>
<body>
    <h1>Camera Calibration Tool - Viable Path Vision Lab</h1>
    <div class="dashboard">
        <div class="view-panel">
            <img src="/stream.mjpg" width="640" height="240" alt="Calibration Stream">
        </div>
        <div class="controls-panel">
            <div class="meter-box">
                <div>Sensor Luma Centering <span id="luma_badge" class="meter-status st-ok">--</span></div>
                <div class="meter-bar"><div id="luma_fill" class="meter-fill"></div><div class="meter-target"></div></div>
                <div>Mean: <b id="stat_mean">--</b>/255 (<span id="stat_pct">--</span>%) | Sat(&ge;250): <b id="stat_sat">--</b>% | Dark(&le;5): <b id="stat_dark">--</b>%</div>
            </div>
            <button class="btn-preset" onclick="applyAntiSatPreset()">Apply Anti-Saturation Preset (Center ~50%)</button>
            <div class="control-group">
                <label>Camera Device: <span id="val_dev" class="val-badge">{{DEV}}</span></label>
                <select id="device_select" onchange="updateParam('dev', this.value)">
                    {{DEVICES}}
                </select>
            </div>
            <div class="control-group">
                <label>Exposure (%): <span id="val_exp" class="val-badge">{{EXP}} %</span></label>
                <input id="in_exp" type="range" min="0" max="100" step="0.5" value="{{EXP}}" oninput="updateParam('exp', this.value, ' %')">
            </div>
            <div class="control-group">
                <label>Analog Gain (%): <span id="val_gain" class="val-badge">{{GAIN}} %</span></label>
                <input id="in_gain" type="range" min="0" max="100" step="1" value="{{GAIN}}" oninput="updateParam('gain', this.value, ' %')">
            </div>
            <div class="control-group">
                <label>Brightness (Black Level): <span id="val_bright" class="val-badge">{{BRIGHT}}</span></label>
                <input id="in_bright" type="range" min="-1.0" max="1.0" step="0.05" value="{{BRIGHT}}" oninput="updateParam('bright', this.value, '')">
            </div>
            <div class="control-group">
                <label>Contrast (Post-Center): <span id="val_contrast" class="val-badge">{{CONTRAST}}</span></label>
                <input id="in_contrast" type="range" min="-1.0" max="1.0" step="0.05" value="{{CONTRAST}}" oninput="updateParam('contrast', this.value, '')">
            </div>
            <div class="control-group">
                <label>HW ISP Gamma Compression (%): <span id="val_hw_gamma" class="val-badge">{{HW_GAMMA}} %</span></label>
                <input id="in_hw_gamma" type="range" min="0" max="100" step="1" value="{{HW_GAMMA}}" oninput="updateParam('hw_gamma', this.value, ' %')">
            </div>
            <div class="control-group">
                <label>HW Backlight Comp (0=Off, 1=Mid, 2=High): <span id="val_backlight" class="val-badge">{{BACKLIGHT}}</span></label>
                <input id="in_backlight" type="range" min="0" max="2" step="1" value="{{BACKLIGHT}}" oninput="updateParam('backlight', this.value, '')">
            </div>
            <hr style="border-color:#30363d; margin:12px 0;">
            <div class="control-group">
                <label><input id="in_dyn_ae" type="checkbox" {{DYN_AE_CHECKED}} onchange="updateParam('dyn_ae', this.checked ? 1 : 0, '')"> Dynamic Auto-Exposure (Indoor &harr; Outdoor)</label>
            </div>
            <div class="control-group">
                <label>Target Luma (%): <span id="val_target_luma" class="val-badge">{{TARGET_LUMA}} %</span></label>
                <input id="in_target_luma" type="range" min="20" max="80" step="1" value="{{TARGET_LUMA}}" oninput="updateParam('target_luma', this.value, ' %')">
            </div>
            <div class="control-group">
                <label>Max Highlight Clip (%): <span id="val_max_sat" class="val-badge">{{MAX_SAT}} %</span></label>
                <input id="in_max_sat" type="range" min="0.5" max="15.0" step="0.5" value="{{MAX_SAT}}" oninput="updateParam('max_sat', this.value, ' %')">
            </div>
            <div class="control-group">
                <label>AE Adaptation Speed: <span id="val_ae_speed" class="val-badge">{{AE_SPEED}}</span></label>
                <input id="in_ae_speed" type="range" min="0.05" max="1.00" step="0.05" value="{{AE_SPEED}}" oninput="updateParam('ae_speed', this.value, '')">
            </div>
            <div class="control-group">
                <label>Local Tone Compression (CLAHE): <span id="val_clahe" class="val-badge">{{CLAHE}}</span></label>
                <input id="in_clahe" type="range" min="0.00" max="1.00" step="0.05" value="{{CLAHE}}" oninput="updateParam('clahe', this.value, '')">
            </div>
            <hr style="border-color:#30363d; margin:12px 0;">
            <div class="control-group">
                <label>Threshold Offset (8-bit): <span id="val_thresh" class="val-badge">{{THRESH}}</span></label>
                <input id="in_thresh" type="range" min="-50" max="50" step="1" value="{{THRESH}}" oninput="updateParam('thresh', this.value, '')">
            </div>
            <div class="control-group">
                <label>SW Gamma (Mask LUT): <span id="val_gamma" class="val-badge">{{GAMMA}}</span></label>
                <input id="in_gamma" type="range" min="0.30" max="1.80" step="0.05" value="{{GAMMA}}" oninput="updateParam('gamma', this.value, '')">
            </div>
            <button class="btn-save" onclick="saveCalibration()">Save Calibration (config/camera_calibration.json)</button>
            <div id="status_msg" class="msg"></div>
        </div>
    </div>
    <script>
        function updateParam(name, val, suffix) {
            document.getElementById('val_' + name).innerText = val + (suffix || '');
            fetch('/update?' + name + '=' + val);
        }
        function applyAntiSatPreset() {
            const p = { exp: 45, gain: 15, bright: 0.00, contrast: -0.30, hw_gamma: 25, backlight: 1, gamma: 0.80, thresh: 0 };
            document.getElementById('in_exp').value = p.exp; document.getElementById('val_exp').innerText = p.exp + ' %';
            document.getElementById('in_gain').value = p.gain; document.getElementById('val_gain').innerText = p.gain + ' %';
            document.getElementById('in_bright').value = p.bright; document.getElementById('val_bright').innerText = p.bright;
            document.getElementById('in_contrast').value = p.contrast; document.getElementById('val_contrast').innerText = p.contrast;
            document.getElementById('in_hw_gamma').value = p.hw_gamma; document.getElementById('val_hw_gamma').innerText = p.hw_gamma + ' %';
            document.getElementById('in_backlight').value = p.backlight; document.getElementById('val_backlight').innerText = p.backlight;
            document.getElementById('in_gamma').value = p.gamma; document.getElementById('val_gamma').innerText = p.gamma;
            document.getElementById('in_thresh').value = p.thresh; document.getElementById('val_thresh').innerText = p.thresh;
            fetch(`/update?exp=${p.exp}&gain=${p.gain}&bright=${p.bright}&contrast=${p.contrast}&hw_gamma=${p.hw_gamma}&backlight=${p.backlight}&gamma=${p.gamma}&thresh=${p.thresh}`);
        }
        function saveCalibration() {
            fetch('/save').then(r => r.text()).then(t => {
                document.getElementById('status_msg').innerText = 'Saved successfully!';
                setTimeout(() => { document.getElementById('status_msg').innerText = ''; }, 3000);
            });
        }
        setInterval(() => {
            fetch('/stats').then(r => r.json()).then(s => {
                document.getElementById('stat_mean').innerText = s.luma_mean.toFixed(1);
                document.getElementById('stat_pct').innerText = s.luma_pct.toFixed(1);
                document.getElementById('stat_sat').innerText = s.clip_high_pct.toFixed(1);
                document.getElementById('stat_dark').innerText = s.clip_low_pct.toFixed(1);
                document.getElementById('luma_fill').style.width = Math.min(100, Math.max(0, s.luma_pct)) + '%';
                if (document.getElementById('in_dyn_ae').checked) {
                    document.getElementById('in_exp').value = s.exposure_pct;
                    document.getElementById('val_exp').innerText = s.exposure_pct.toFixed(1) + ' %';
                    document.getElementById('in_gain').value = s.gain_pct;
                    document.getElementById('val_gain').innerText = s.gain_pct.toFixed(0) + ' %';
                }
                const b = document.getElementById('luma_badge');
                if (s.clip_high_pct > 5.0 || s.luma_mean > 175) { b.innerText = 'SATURANDO'; b.className = 'meter-status st-sat'; }
                else if (s.luma_mean < 85) { b.innerText = 'SUBEXPUESTO'; b.className = 'meter-status st-dark'; }
                else { b.innerText = 'CENTRADO'; b.className = 'meter-status st-ok'; }
            }).catch(() => {});
        }, 250);
    </script>
</body>
                setTimeout(() => document.getElementById('status_msg').innerText = '', 3000);
            });
        }
    </script>
</body>
</html>
"""


def create_web_handler(
    controller: CameraCalibrationController,
    devices: List[Dict[str, object]],
) -> type:
    """Creates the HTTP handler for the calibration web dashboard."""

    valid_devices = [
        device
        for device in devices
        if bool(device["is_video_stream"])
    ]

    valid_device_indices = {
        int(device["index"])
        for device in valid_devices
    }

    class CalibrationHttpHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)

            if parsed.path == "/" or parsed.path == "/index.html":
                # Build device selector from scanned valid video streams
                device_options = ""

                for device in valid_devices:
                    index = int(device["index"])
                    path = str(device["path"])
                    width = int(device["width"])
                    height = int(device["height"])
                    fps = int(device["fps"])

                    selected = (
                        " selected"
                        if index == controller.device_index
                        else ""
                    )

                    device_options += (
                        f'<option value="{index}"{selected}>'
                        f'Device {index} ({path}) - '
                        f'{width}x{height} @ {fps} FPS'
                        f'</option>'
                    )

                # Keep a fallback option when no valid camera was detected
                if not device_options:
                    device_options = (
                        f'<option value="{controller.device_index}" selected>'
                        f'Device {controller.device_index} '
                        f'(fallback)'
                        f'</option>'
                    )

                page = (
                    WEB_HTML_TEMPLATE
                    .replace(
                        "{{DEV}}",
                        str(controller.device_index),
                    )
                    .replace(
                        "{{DEVICES}}",
                        device_options,
                    )
                    .replace(
                        "{{EXP}}",
                        f"{controller.exposure_pct:.1f}",
                    )
                    .replace(
                        "{{GAIN}}",
                        f"{controller.gain_pct:.0f}",
                    )
                    .replace(
                        "{{BRIGHT}}",
                        f"{controller.brightness_norm:.2f}",
                    )
                    .replace(
                        "{{CONTRAST}}",
                        f"{controller.contrast_norm:.2f}",
                    )
                    .replace(
                        "{{HW_GAMMA}}",
                        f"{controller.hw_gamma_pct:.0f}",
                    )
                    .replace(
                        "{{BACKLIGHT}}",
                        str(controller.backlight_comp),
                    )
                    .replace(
                        "{{DYN_AE_CHECKED}}",
                        "checked" if controller.dynamic_ae_enabled else "",
                    )
                    .replace(
                        "{{TARGET_LUMA}}",
                        f"{controller.target_luma_pct:.0f}",
                    )
                    .replace(
                        "{{MAX_SAT}}",
                        f"{controller.max_sat_pct:.1f}",
                    )
                    .replace(
                        "{{AE_SPEED}}",
                        f"{controller.ae_speed:.2f}",
                    )
                    .replace(
                        "{{CLAHE}}",
                        f"{controller.clahe_strength:.2f}",
                    )
                    .replace(
                        "{{THRESH}}",
                        str(controller.threshold_offset),
                    )
                    .replace(
                        "{{GAMMA}}",
                        f"{controller.gamma:.2f}",
                    )
                )

                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "text/html; charset=utf-8",
                )
                self.end_headers()
                self.wfile.write(page.encode("utf-8"))

            elif parsed.path == "/update":
                if "dev" in query:
                    new_dev = int(query["dev"][0])

                    # Only allow devices confirmed by the initial scan
                    if new_dev in valid_device_indices:
                        if new_dev != controller.device_index:
                            controller._open_device(new_dev)
                    else:
                        logger.warning(
                            "Ignoring unavailable video device: /dev/video%d",
                            new_dev,
                        )

                if "exp" in query:
                    controller.exposure_pct = max(0.0, min(100.0, float(query["exp"][0])))
                    controller.apply_controls()

                if "gain" in query:
                    controller.gain_pct = max(0.0, min(100.0, float(query["gain"][0])))
                    controller.apply_controls()

                if "bright" in query:
                    controller.brightness_norm = max(-1.0, min(1.0, float(query["bright"][0])))
                    controller.apply_controls()

                if "contrast" in query:
                    controller.contrast_norm = max(-1.0, min(1.0, float(query["contrast"][0])))
                    controller.apply_controls()

                if "hw_gamma" in query:
                    controller.hw_gamma_pct = max(0.0, min(100.0, float(query["hw_gamma"][0])))
                    controller.apply_controls()

                if "backlight" in query:
                    controller.backlight_comp = max(0, min(2, int(query["backlight"][0])))
                    controller.apply_controls()

                if "dyn_ae" in query:
                    controller.dynamic_ae_enabled = bool(int(query["dyn_ae"][0]))
                    controller.apply_controls()

                if "target_luma" in query:
                    controller.target_luma_pct = max(20.0, min(80.0, float(query["target_luma"][0])))
                    controller.apply_controls()

                if "max_sat" in query:
                    controller.max_sat_pct = max(0.5, min(15.0, float(query["max_sat"][0])))
                    controller.apply_controls()

                if "ae_speed" in query:
                    controller.ae_speed = max(0.05, min(1.0, float(query["ae_speed"][0])))
                    controller.apply_controls()

                if "clahe" in query:
                    controller.clahe_strength = max(0.0, min(1.0, float(query["clahe"][0])))
                    controller.apply_controls()

                if "thresh" in query:
                    controller.threshold_offset = int(
                        query["thresh"][0]
                    )

                if "gamma" in query:
                    controller.set_gamma(
                        float(query["gamma"][0])
                    )

                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"OK")

            elif parsed.path == "/stats":
                with controller.lock:
                    stats_json = json.dumps(controller.luma_stats).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(stats_json)))
                self.end_headers()
                self.wfile.write(stats_json)

            elif parsed.path == "/save":
                controller.save_calibration()

                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"SAVED")

            elif parsed.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.send_header(
                    "Cache-Control",
                    "no-cache, private",
                )
                self.end_headers()

                try:
                    while True:
                        with controller.lock:
                            frame_data = controller.latest_jpeg

                        if frame_data is not None:
                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                b"Content-Length: "
                                + str(len(frame_data)).encode("ascii")
                                + b"\r\n\r\n"
                            )

                            self.wfile.write(header)
                            self.wfile.write(frame_data)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()

                        time.sleep(0.066)

                except (
                    BrokenPipeError,
                    ConnectionResetError,
                ):
                    pass

            else:
                self.send_error(404, "Not Found")

        def log_message(
            self,
            format_string: str,
            *args: object,
        ) -> None:
            return

    return CalibrationHttpHandler


def run_opencv_gui(
    controller: CameraCalibrationController,
    devices: List[Dict[str, object]],
) -> None:
    """Attempts to run the native OpenCV GUI with trackbars."""
    window_name = "Camera Calibration Tool - Viable Path Vision Lab"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )
    cv2.resizeWindow(
        window_name,
        640,
        240,
    )

    valid_devices = [
        device
        for device in devices
        if bool(device["is_video_stream"])
    ]

    # Trackbars
    if valid_devices:
        device_indices = [
            int(device["index"])
            for device in valid_devices
        ]

        try:
            initial_position = device_indices.index(
                controller.device_index
            )
        except ValueError:
            initial_position = 0
            controller._open_device(
                device_indices[initial_position]
            )

        def select_device(position: int) -> None:
            """Selects a scanned video device by GUI position."""
            if not 0 <= position < len(device_indices):
                return

            new_index = device_indices[position]

            if new_index != controller.device_index:
                controller._open_device(new_index)

        cv2.createTrackbar(
            "Camera",
            window_name,
            initial_position,
            len(device_indices) - 1,
            select_device,
        )

    cv2.createTrackbar(
        "Exposure %",
        window_name,
        int(controller.exposure_pct),
        100,
        lambda value: _update_and_apply(
            controller,
            "exposure_pct",
            float(value),
        ),
    )

    cv2.createTrackbar(
        "Gain %",
        window_name,
        int(controller.gain_pct),
        100,
        lambda value: _update_and_apply(
            controller,
            "gain_pct",
            float(value),
        ),
    )

    cv2.createTrackbar(
        "Bright(-1..1)",
        window_name,
        int((controller.brightness_norm + 1.0) * 100.0),
        200,
        lambda value: _update_and_apply(
            controller,
            "brightness_norm",
            (value / 100.0) - 1.0,
        ),
    )

    cv2.createTrackbar(
        "Contr(-1..1)",
        window_name,
        int((controller.contrast_norm + 1.0) * 100.0),
        200,
        lambda value: _update_and_apply(
            controller,
            "contrast_norm",
            (value / 100.0) - 1.0,
        ),
    )

    cv2.createTrackbar(
        "ThreshOffset",
        window_name,
        controller.threshold_offset + 50,
        100,
        lambda value: _update_threshold(
            controller,
            value - 50,
        ),
    )

    cv2.createTrackbar(
        "Gamma x100",
        window_name,
        int(controller.gamma * 100),
        200,
        lambda value: controller.set_gamma(
            max(10, value) / 100.0
        ),
    )

    logger.info(
        "OpenCV GUI active. Press 'S' to save calibration, "
        "'Q' or ESC to exit."
    )

    while True:
        controller.process_frame()

        # Update actual selected device in the window title
        cv2.setWindowTitle(
            window_name,
            f"Camera Calibration Tool - /dev/video{controller.device_index}",
        )

        cv2.imshow(
            window_name,
            controller.canvas,
        )

        key = cv2.waitKey(30) & 0xFF

        if key in [ord("q"), ord("Q"), 27]:
            break

        elif key in [ord("s"), ord("S")]:
            controller.save_calibration()

    cv2.destroyAllWindows()


def _update_and_apply(controller: CameraCalibrationController, attr: str, val: int) -> None:
    setattr(controller, attr, val)
    controller.apply_controls()


def _update_threshold(controller: CameraCalibrationController, val: int) -> None:
    controller.threshold_offset = val


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Viable Path Camera Calibration Tool"
    )
    parser.add_argument(
        "--config",
        default="config/config.json",
        help="Path to config.json",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Initial device index",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Force web dashboard mode",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8081,
        help="Web dashboard port (default: 8081)",
    )

    arguments = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] "
               "%(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    print("=== Scanning Available Video Devices ===")

    devices = scan_video_devices()

    for dev in devices:
        status = (
            "Active Video Stream"
            if dev["is_video_stream"]
            else "Metadata / Not Available"
        )

        print(
            f"Device [{dev['index']}] "
            f"({dev['path']}): "
            f"{dev['backend']} "
            f"{dev['width']}x{dev['height']} @ "
            f"{dev['fps']} FPS - {status}"
        )

    print("========================================")

    # Select initial device:
    # explicit CLI argument > first valid scanned stream > device 0 fallback
    valid_devices = [
        dev
        for dev in devices
        if bool(dev["is_video_stream"])
    ]

    if arguments.device is not None:
        initial_device = arguments.device
    elif valid_devices:
        initial_device = int(valid_devices[0]["index"])
    else:
        initial_device = 0

    logger.info(
        "Initial camera selection: /dev/video%d",
        initial_device,
    )

    config_path = Path(arguments.config)

    controller = CameraCalibrationController(
        config_path=config_path,
        initial_device_index=initial_device,
    )

    # Determine whether to use OpenCV GUI or Web GUI
    use_web = arguments.web

    if not use_web:
        try:
            # Test if OpenCV GUI is supported
            cv2.namedWindow(
                "probe",
                cv2.WINDOW_AUTOSIZE,
            )
            cv2.destroyWindow("probe")

        except Exception:
            logger.info(
                "OpenCV GUI not supported in current environment. "
                "Launching Web Dashboard."
            )
            use_web = True

    if use_web:
        handler_class = create_web_handler(
            controller,
            devices,
        )

        server = ThreadingHTTPServer(
            ("0.0.0.0", arguments.port),
            handler_class,
        )

        server_thread = threading.Thread(
            target=server.serve_forever,
            daemon=True,
        )
        server_thread.start()

        print(
            f"\n[INFO] Calibration Web Dashboard running at: "
            f"http://localhost:{arguments.port}\n"
        )

        try:
            while True:
                controller.process_frame()
                time.sleep(0.066)

        except KeyboardInterrupt:
            print(
                "\nShutting down calibration tool..."
            )

        finally:
            controller.release()
            server.shutdown()

    else:
        try:
            run_opencv_gui(
                controller,
                devices,
            )
        finally:
            controller.release()


if __name__ == "__main__":
    main()
