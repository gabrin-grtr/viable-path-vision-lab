"""Type definitions, immutable configurations, and memory buffer containers.

All configurations are immutable to guarantee thread-safety and deterministic
runtime behavior. Pre-allocated static buffers eliminate garbage collector jitter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np


class MacroState(IntEnum):
    """Categorization of environmental topological threat."""

    FREE = 0
    IRREGULAR_TERRAIN = 1
    PROXIMITY_ALERT = 2
    TOTAL_BLOCKAGE = 3


@dataclass(frozen=True)
class CameraConfiguration:
    """Hardware acquisition parameters for V4L2 camera driver."""

    device_index: int
    width: int
    height: int
    target_fps: int
    autofocus_enabled: bool
    auto_exposure_enabled: bool
    auto_white_balance_enabled: bool
    exposure_value: int


@dataclass(frozen=True)
class PipelineConfiguration:
    """Algorithmic tuning parameters for classical vision pipeline."""

    boot_calibration_frames: int
    safe_crest_fraction: float
    box_blur_kernel_size: int
    morphological_gradient_kernel_size: int
    rdp_epsilon: float
    max_polyline_vertices: int
    sector_count: int
    variance_threshold_multiplier: float
    minimum_component_area_pixels: int
    gamma: float = 0.65
    morphological_opening_kernel_size: int = 2
    chassis_track_width_fraction: float = 0.6


@dataclass(frozen=True)
class SerialConfiguration:
    """Hardware interface parameters for UART communication with ESP32-S3."""

    port: str
    baud_rate: int
    timeout_seconds: float


@dataclass(frozen=True)
class VisionConfiguration:
    """Master immutable configuration for the vision subsystem."""

    camera: CameraConfiguration
    pipeline: PipelineConfiguration
    serial: SerialConfiguration
    ipm_lut_centimeters: Tuple[float, ...]

    @classmethod
    def from_json_file(cls, path: str | Path) -> VisionConfiguration:
        """Loads and validates configuration from a static JSON file."""
        file_path = Path(path)
        with file_path.open("r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)

        camera_data = data["camera"]
        pipeline_data = data["pipeline"]
        serial_data = data["serial"]
        ipm_lut = tuple(float(value) for value in data["ipm_lut_centimeters"])

        return cls(
            camera=CameraConfiguration(
                device_index=int(camera_data["device_index"]),
                width=int(camera_data["width"]),
                height=int(camera_data["height"]),
                target_fps=int(camera_data["target_fps"]),
                autofocus_enabled=bool(camera_data["autofocus_enabled"]),
                auto_exposure_enabled=bool(camera_data["auto_exposure_enabled"]),
                auto_white_balance_enabled=bool(camera_data["auto_white_balance_enabled"]),
                exposure_value=int(camera_data["exposure_value"]),
            ),
            pipeline=PipelineConfiguration(
                boot_calibration_frames=int(pipeline_data["boot_calibration_frames"]),
                safe_crest_fraction=float(pipeline_data["safe_crest_fraction"]),
                box_blur_kernel_size=int(pipeline_data["box_blur_kernel_size"]),
                morphological_gradient_kernel_size=int(
                    pipeline_data["morphological_gradient_kernel_size"]
                ),
                rdp_epsilon=float(pipeline_data["rdp_epsilon"]),
                max_polyline_vertices=int(pipeline_data["max_polyline_vertices"]),
                sector_count=int(pipeline_data["sector_count"]),
                variance_threshold_multiplier=float(
                    pipeline_data["variance_threshold_multiplier"]
                ),
                minimum_component_area_pixels=int(
                    pipeline_data["minimum_component_area_pixels"]
                ),
                gamma=float(pipeline_data.get("gamma", 0.65)),
                morphological_opening_kernel_size=int(
                    pipeline_data.get("morphological_opening_kernel_size", 2)
                ),
                chassis_track_width_fraction=float(
                    pipeline_data.get("chassis_track_width_fraction", 0.6)
                ),
            ),
            serial=SerialConfiguration(
                port=str(serial_data["port"]),
                baud_rate=int(serial_data["baud_rate"]),
                timeout_seconds=float(serial_data["timeout_seconds"]),
            ),
            ipm_lut_centimeters=ipm_lut,
        )


@dataclass(frozen=True)
class CalibrationProfile:
    """Statistical ground surface baseline determined during initial boot phase."""

    is_calibrated: bool
    floor_mean_luminance: float
    floor_variance: float
    floor_standard_deviation: float
    dynamic_threshold: int


@dataclass(frozen=True)
class PolylineVertex:
    """Discrete 2D coordinate on the simplified boundary polyline."""

    x: int
    y: int


@dataclass(frozen=True)
class TopologicalFrame:
    """Extracted geometric features representing navigable ground topology."""

    macro_state: MacroState
    gap_center: int
    gap_width: int
    min_clearance: int
    clearance_left: int
    clearance_mid: int
    clearance_rgt: int
    photometric_confidence: int
    sector_mask: int
    polyline: Tuple[PolylineVertex, ...]


class StaticBufferPool:
    """Zero-copy pre-allocated array memory pool for high-throughput image processing."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

        # Single-channel 8-bit unsigned integer buffers
        self.raw_luma_frame = np.zeros((height, width), dtype=np.uint8)
        self.blurred_frame = np.zeros((height, width), dtype=np.uint8)
        self.morphological_gradient_frame = np.zeros((height, width), dtype=np.uint8)
        self.binary_obstacle_mask = np.zeros((height, width), dtype=np.uint8)
        self.traversable_ground_mask = np.zeros((height, width), dtype=np.uint8)

        # 32-bit integer buffer for connected components labeling
        self.labels_buffer = np.zeros((height, width), dtype=np.int32)

