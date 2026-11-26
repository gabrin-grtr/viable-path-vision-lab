"""Mock camera driver for testing and offline development on Linux workstations.

Provides deterministic synthetic test patterns and video file playback to validate
vision algorithms without requiring physical camera hardware or embedded setups.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.core.interfaces import CameraStreamProtocol

logger = logging.getLogger(__name__)


class MockCameraStream(CameraStreamProtocol):
    """Mock camera stream supporting recorded video files or synthetic geometric patterns."""

    def __init__(
        self,
        source: str = "synthetic",
        width: int = 160,
        height: int = 120,
        target_fps: int = 15,
        loop_video: bool = True,
        throttle_to_fps: bool = True,
    ) -> None:
        self._source = source
        self._width = width
        self._height = height
        self._target_fps = target_fps
        self._loop_video = loop_video
        self._throttle_to_fps = throttle_to_fps
        self._frame_interval_seconds = 1.0 / float(target_fps)
        self._last_frame_timestamp: float = 0.0

        self._capture_device: Optional[cv2.VideoCapture] = None
        self._synthetic_frame_index: int = 0

        self._initialize_source()

    def _initialize_source(self) -> None:
        """Initializes the file reader or synthetic generator."""
        if self._source == "synthetic":
            logger.info(
                "Initialized synthetic procedural camera stream at %dx%d @ %d FPS",
                self._width,
                self._height,
                self._target_fps,
            )
            return

        source_path = Path(self._source)
        if not source_path.exists():
            error_message = f"Video source file does not exist: {self._source}"
            logger.error(error_message)
            raise FileNotFoundError(error_message)

        logger.info("Opening mock video file: %s", self._source)
        self._capture_device = cv2.VideoCapture(str(source_path))
        if not self._capture_device.isOpened():
            error_message = f"Failed to open video file: {self._source}"
            logger.error(error_message)
            raise RuntimeError(error_message)

    def read_frame(self, out_buffer: np.ndarray) -> bool:
        """Reads the next frame into out_buffer, throttling to target FPS if enabled."""
        if self._throttle_to_fps:
            current_time = time.monotonic()
            elapsed_time = current_time - self._last_frame_timestamp
            sleep_duration = self._frame_interval_seconds - elapsed_time
            if sleep_duration > 0.0:
                time.sleep(sleep_duration)
            self._last_frame_timestamp = time.monotonic()

        if self._source == "synthetic":
            self._generate_synthetic_frame(out_buffer)
            self._synthetic_frame_index += 1
            return True

        if self._capture_device is None or not self._capture_device.isOpened():
            return False

        success, frame = self._capture_device.read()
        if not success or frame is None:
            if self._loop_video:
                # Rewind video to the beginning for continuous simulation
                self._capture_device.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = self._capture_device.read()
                if not success or frame is None:
                    return False
            else:
                return False

        # Resize if necessary and convert to grayscale in-place
        if frame.shape[0] != self._height or frame.shape[1] != self._width:
            resized = cv2.resize(
                frame, (self._width, self._height), interpolation=cv2.INTER_LINEAR
            )
            if resized.ndim == 3:
                cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY, dst=out_buffer)
            else:
                np.copyto(out_buffer, resized)
        else:
            if frame.ndim == 3:
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY, dst=out_buffer)
            else:
                np.copyto(out_buffer, frame)

        return True

    def _generate_synthetic_frame(self, out_buffer: np.ndarray) -> None:
        """Generates a procedural corridor scene with ground texture and side obstacles."""
        # Baseline ground luminance with slight Gaussian noise
        out_buffer.fill(120)

        # Draw traversable corridor: bright ground in center-bottom
        # Corridor width expands from top to bottom due to perspective
        for row in range(self._height):
            # Horizon at row 30, chassis at row 119
            if row < 30:
                # Distant background / wall
                out_buffer[row, :] = 40
                continue

            # Fractional progress from horizon (30) to bottom (119)
            progress = (row - 30) / float(self._height - 30)
            corridor_half_width = int(15 + progress * 45)  # 15px at horizon to 60px at base
            center_x = self._width // 2

            left_bound = max(0, center_x - corridor_half_width)
            right_bound = min(self._width, center_x + corridor_half_width)

            # Left obstacle (dark textured relief)
            out_buffer[row, :left_bound] = 30
            # Right obstacle (dark textured relief)
            out_buffer[row, right_bound:] = 30
            # Center navigable floor (uniform ground)
            out_buffer[row, left_bound:right_bound] = 160

    def release(self) -> None:
        """Releases video file handle if open."""
        if self._capture_device is not None and self._capture_device.isOpened():
            self._capture_device.release()
            self._capture_device = None

