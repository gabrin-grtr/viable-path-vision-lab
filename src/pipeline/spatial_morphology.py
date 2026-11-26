"""Motor 2: Spatial Morphology and 3D relief discrimination.

Applies low-overhead spatial filtering, morphological gradient (Dilation - Erosion),
and boot calibration of the ground baseline to binarize 3D physical relief obstacles
without dynamic memory allocations.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.core.interfaces import MorphologyProcessorProtocol
from src.core.types import CalibrationProfile, PipelineConfiguration

logger = logging.getLogger(__name__)


class SpatialMorphology(MorphologyProcessorProtocol):
    """Executes spatial filtering and morphological gradient with dynamic calibration."""

    def __init__(self, configuration: PipelineConfiguration, height: int, width: int) -> None:
        self._configuration = configuration
        self._height = height
        self._width = width

        # Calculate safe crest region (lower fraction of frame representing immediate chassis support)
        safe_crest_height = int(height * configuration.safe_crest_fraction)
        self._safe_crest_start_row = height - safe_crest_height

        # Pre-allocate morphological structuring elements
        kernel_size = configuration.morphological_gradient_kernel_size
        self._morphology_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (kernel_size, kernel_size)
        )
        self._blur_kernel_size = (
            configuration.box_blur_kernel_size,
            configuration.box_blur_kernel_size,
        )

        # Pre-allocate morphological opening kernel for isotropic noise suppression
        opening_size = configuration.morphological_opening_kernel_size
        self._opening_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (opening_size, opening_size)
        )

        # Precompute 1D Gamma correction LUT (256 elements) to expand midtones and eliminate black crush
        self._gamma = configuration.gamma
        self._gamma_lut = np.array(
            [int(np.clip(((index / 255.0) ** self._gamma) * 255.0, 0, 255)) for index in range(256)],
            dtype=np.uint8,
        )

        # Strict ROI for photometric confidence evaluation (lower third, ignoring vignetting)
        self._roi_start_row = 80
        self._roi_end_row = 120
        self._roi_start_col = 20
        self._roi_end_col = 140

        # Calibration accumulation registers
        self._calibration_frames_collected: int = 0
        self._accumulated_mean_luminance: float = 0.0
        self._accumulated_variance_luminance: float = 0.0
        self._accumulated_gradient_mean: float = 0.0
        self._accumulated_gradient_variance: float = 0.0
        self._accumulated_roi_std: float = 0.0

        self._calibration_profile = CalibrationProfile(
            is_calibrated=False,
            floor_mean_luminance=128.0,
            floor_variance=25.0,
            floor_standard_deviation=5.0,
            dynamic_threshold=30,
        )
        self._threshold_offset: int = 0

        logger.info(
            "SpatialMorphology initialized: Safe crest rows [%d to %d], Gamma=%.2f, Opening=%dx%d",
            self._safe_crest_start_row,
            self._height - 1,
            self._gamma,
            opening_size,
            opening_size,
        )

    @property
    def is_calibrated(self) -> bool:
        """Returns True if boot calibration has completed."""
        return self._calibration_profile.is_calibrated

    @property
    def calibration_profile(self) -> CalibrationProfile:
        """Returns the active calibration profile."""
        return self._calibration_profile

    @property
    def gamma(self) -> float:
        """Returns active gamma correction value."""
        return self._gamma

    def set_gamma(self, gamma: float) -> None:
        """Updates gamma value and recomputes the 1D LUT in-place."""
        self._gamma = gamma
        self._gamma_lut = np.array(
            [int(np.clip(((index / 255.0) ** gamma) * 255.0, 0, 255)) for index in range(256)],
            dtype=np.uint8,
        )

    def load_calibration_overrides(self, calib_path: Optional[Path] = None) -> None:
        """Loads saved gamma and threshold_offset from config/camera_calibration.json if present."""
        candidates = [calib_path] if calib_path is not None else [
            Path("config/camera_calibration.json"),
            Path(__file__).resolve().parent.parent.parent / "config" / "camera_calibration.json",
        ]
        for path in candidates:
            if path is not None and path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if "gamma" in data:
                        self.set_gamma(float(data["gamma"]))
                    if "threshold_offset" in data:
                        self._threshold_offset = int(data["threshold_offset"])
                    logger.info(
                        "Loaded morphology overrides from %s (gamma=%.2f, threshold_offset=%d)",
                        str(path),
                        self._gamma,
                        self._threshold_offset,
                    )
                    return
                except Exception as exc:
                    logger.warning("Failed to load morphology overrides from %s: %s", str(path), str(exc))

    def calculate_photometric_confidence(self, raw_luma_frame: np.ndarray) -> int:
        """Calculates the real-time Photometric Stability Index of the sensor in the support crest.

        Evaluates the histogram on the strict support crest ROI (Y in [80, 120], X in [20, 140]):
        - Returns 255 when the illumination histogram is fully contained within the useful
          dynamic range, free of highlight clipping (pixels > 250 from direct sun/glare)
          and black crush (pixels < 10 from harsh shadows or underexposure).
        - Smoothly degrades to 0 when 50% or more pixels are saturated or crushed.
        - Serves exclusively as a measurement noise covariance modulator (R) for the kinematic
          Kalman Filter on the ESP32-S3, indicating when the frame photons are numerically dependable.
        """
        roi = raw_luma_frame[
            self._roi_start_row : self._roi_end_row,
            self._roi_start_col : self._roi_end_col,
        ]
        total_pixels = float(roi.size)
        crushed_blacks = float(np.count_nonzero(roi < 10))
        clipped_highlights = float(np.count_nonzero(roi > 250))

        corrupted_fraction = (crushed_blacks + clipped_highlights) / total_pixels

        # Scaling factor: 50% or more corrupted pixels drops confidence to 0
        stability_ratio = max(0.0, 1.0 - (2.0 * corrupted_fraction))
        photometric_confidence = int(np.clip(255.0 * stability_ratio, 0.0, 255.0))
        return photometric_confidence

    def process(
        self,
        raw_luma_frame: np.ndarray,
        blurred_buffer: np.ndarray,
        gradient_buffer: np.ndarray,
        binary_mask_buffer: np.ndarray,
    ) -> None:
        """Processes raw luminance frame in-place through gamma, blur, gradient, and opening."""
        # Step 1: Photometric range expansion via 1D Gamma LUT
        cv2.LUT(raw_luma_frame, self._gamma_lut, dst=blurred_buffer)

        # Step 2: Spatial Box Blur to suppress sensor noise
        cv2.blur(blurred_buffer, self._blur_kernel_size, dst=blurred_buffer)

        # Step 3: Morphological Gradient (Dilation minus Erosion) to extract 3D edges
        cv2.morphologyEx(
            blurred_buffer,
            cv2.MORPH_GRADIENT,
            self._morphology_kernel,
            dst=gradient_buffer,
        )

        # Step 4: Boot calibration update if still calibrating
        if not self._calibration_profile.is_calibrated:
            self._update_boot_calibration(raw_luma_frame, gradient_buffer)

        # Step 5: In-place dynamic thresholding (incorporating calibrated threshold_offset)
        effective_threshold = int(
            np.clip(self._calibration_profile.dynamic_threshold + self._threshold_offset, 10, 200)
        )
        cv2.threshold(
            gradient_buffer,
            effective_threshold,
            255,
            cv2.THRESH_BINARY,
            dst=binary_mask_buffer,
        )

        # Step 6: Isotropic noise suppression via Morphological Opening
        # Dissolves flat surface texture noise (porous asphalt, tile joints)
        cv2.morphologyEx(
            binary_mask_buffer,
            cv2.MORPH_OPEN,
            self._opening_kernel,
            dst=binary_mask_buffer,
        )

    def _update_boot_calibration(
        self, raw_luma_frame: np.ndarray, gradient_buffer: np.ndarray
    ) -> None:
        """Accumulates statistics from the safe crest region during initial boot."""
        safe_crest_luma = raw_luma_frame[self._safe_crest_start_row :, :]
        safe_crest_gradient = gradient_buffer[self._safe_crest_start_row :, :]

        roi = raw_luma_frame[
            self._roi_start_row : self._roi_end_row,
            self._roi_start_col : self._roi_end_col,
        ]
        frame_roi_std = float(np.std(roi))

        frame_luma_mean = float(np.mean(safe_crest_luma))
        frame_luma_variance = float(np.var(safe_crest_luma))
        frame_gradient_mean = float(np.mean(safe_crest_gradient))
        frame_gradient_variance = float(np.var(safe_crest_gradient))

        self._accumulated_mean_luminance += frame_luma_mean
        self._accumulated_variance_luminance += frame_luma_variance
        self._accumulated_gradient_mean += frame_gradient_mean
        self._accumulated_gradient_variance += frame_gradient_variance
        self._accumulated_roi_std += frame_roi_std
        self._calibration_frames_collected += 1

        if (
            self._calibration_frames_collected
            >= self._configuration.boot_calibration_frames
        ):
            count = float(self._calibration_frames_collected)
            avg_luma_mean = self._accumulated_mean_luminance / count
            avg_luma_var = self._accumulated_variance_luminance / count
            avg_grad_mean = self._accumulated_gradient_mean / count
            avg_grad_var = self._accumulated_gradient_variance / count
            avg_roi_std = self._accumulated_roi_std / count

            gradient_std = np.sqrt(max(avg_grad_var, 1.0))

            # Dynamic threshold separates floor noise from obstacle boundaries
            dynamic_threshold = int(
                avg_grad_mean
                + self._configuration.variance_threshold_multiplier * gradient_std
            )
            # Bound threshold to reasonable physical limits
            dynamic_threshold = int(np.clip(dynamic_threshold, 15, 80))

            self._calibration_profile = CalibrationProfile(
                is_calibrated=True,
                floor_mean_luminance=avg_luma_mean,
                floor_variance=avg_luma_var,
                floor_standard_deviation=float(avg_roi_std),
                dynamic_threshold=dynamic_threshold,
            )
            logger.info(
                "Boot calibration complete: Dynamic threshold=%d, Floor Luma Mean=%.1f, Baseline Std=%.2f",
                dynamic_threshold,
                avg_luma_mean,
                avg_roi_std,
            )

