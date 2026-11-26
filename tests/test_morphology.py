"""Unit tests for SpatialMorphology (Motor 2) and boot calibration."""

import numpy as np
import pytest

from src.core.types import (
    CalibrationProfile,
    PipelineConfiguration,
    StaticBufferPool,
)
from src.pipeline.spatial_morphology import SpatialMorphology


@pytest.fixture
def default_pipeline_configuration() -> PipelineConfiguration:
    """Fixture providing standard pipeline parameters."""
    return PipelineConfiguration(
        boot_calibration_frames=10,
        safe_crest_fraction=0.3333333333,
        box_blur_kernel_size=3,
        morphological_gradient_kernel_size=3,
        rdp_epsilon=2.0,
        max_polyline_vertices=4,
        sector_count=16,
        variance_threshold_multiplier=1.5,
        minimum_component_area_pixels=100,
    )


def test_boot_calibration_convergence(default_pipeline_configuration: PipelineConfiguration) -> None:
    """Verifies that boot calibration accurately transitions from uncalibrated to calibrated."""
    width, height = 160, 120
    morphology = SpatialMorphology(
        configuration=default_pipeline_configuration, height=height, width=width
    )
    buffers = StaticBufferPool(width=width, height=height)

    assert not morphology.is_calibrated

    # Feed frames with known constant ground luminance
    for frame_idx in range(default_pipeline_configuration.boot_calibration_frames - 1):
        buffers.raw_luma_frame.fill(130)
        morphology.process(
            raw_luma_frame=buffers.raw_luma_frame,
            blurred_buffer=buffers.blurred_frame,
            gradient_buffer=buffers.morphological_gradient_frame,
            binary_mask_buffer=buffers.binary_obstacle_mask,
        )
        assert not morphology.is_calibrated

    # The next frame should trigger calibration completion
    buffers.raw_luma_frame.fill(130)
    morphology.process(
        raw_luma_frame=buffers.raw_luma_frame,
        blurred_buffer=buffers.blurred_frame,
        gradient_buffer=buffers.morphological_gradient_frame,
        binary_mask_buffer=buffers.binary_obstacle_mask,
    )

    assert morphology.is_calibrated
    profile = morphology.calibration_profile
    assert profile.is_calibrated
    assert np.isclose(profile.floor_mean_luminance, 130.0, atol=1.0)
    assert profile.dynamic_threshold >= 15


def test_zero_copy_buffer_reuse(default_pipeline_configuration: PipelineConfiguration) -> None:
    """Verifies that buffers are modified in-place and memory addresses remain invariant."""
    width, height = 160, 120
    morphology = SpatialMorphology(
        configuration=default_pipeline_configuration, height=height, width=width
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Record buffer data pointers
    blurred_ptr = buffers.blurred_frame.__array_interface__["data"][0]
    gradient_ptr = buffers.morphological_gradient_frame.__array_interface__["data"][0]
    binary_ptr = buffers.binary_obstacle_mask.__array_interface__["data"][0]

    buffers.raw_luma_frame.fill(100)
    morphology.process(
        raw_luma_frame=buffers.raw_luma_frame,
        blurred_buffer=buffers.blurred_frame,
        gradient_buffer=buffers.morphological_gradient_frame,
        binary_mask_buffer=buffers.binary_obstacle_mask,
    )

    # Assert pointers did not change after processing
    assert buffers.blurred_frame.__array_interface__["data"][0] == blurred_ptr
    assert (
        buffers.morphological_gradient_frame.__array_interface__["data"][0]
        == gradient_ptr
    )
    assert buffers.binary_obstacle_mask.__array_interface__["data"][0] == binary_ptr


def test_morphological_gradient_highlights_3d_discontinuity(
    default_pipeline_configuration: PipelineConfiguration,
) -> None:
    """Verifies that a high-contrast step/edge generates a prominent gradient response."""
    width, height = 160, 120
    morphology = SpatialMorphology(
        configuration=default_pipeline_configuration, height=height, width=width
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Create a frame with a sharp step in the middle: row 60
    buffers.raw_luma_frame.fill(50)
    buffers.raw_luma_frame[60:, :] = 200

    morphology.process(
        raw_luma_frame=buffers.raw_luma_frame,
        blurred_buffer=buffers.blurred_frame,
        gradient_buffer=buffers.morphological_gradient_frame,
        binary_mask_buffer=buffers.binary_obstacle_mask,
    )

    # The step boundary (around row 60) should have high gradient
    boundary_gradient = buffers.morphological_gradient_frame[59:62, :]
    flat_ground_gradient = buffers.morphological_gradient_frame[80:90, :]

    assert np.mean(boundary_gradient) > np.mean(flat_ground_gradient)
    assert np.mean(boundary_gradient) > 30.0


def test_dynamic_photometric_confidence_calculation(
    default_pipeline_configuration: PipelineConfiguration,
) -> None:
    """Verifies that photometric_confidence acts as a photometric stability index penalizing crushed blacks and clipped highlights."""
    width, height = 160, 120
    morphology = SpatialMorphology(
        configuration=default_pipeline_configuration, height=height, width=width
    )
    buffers = StaticBufferPool(width=width, height=height)

    # 1. Clean nominal mid-range exposure (values ~128): photometric_confidence should be 255
    buffers.raw_luma_frame.fill(128)
    quality_nominal = morphology.calculate_photometric_confidence(buffers.raw_luma_frame)
    assert quality_nominal == 255

    # 2. Overexposed frame with clipped highlights in ROI: photometric_confidence should drop to 0
    buffers.raw_luma_frame.fill(128)
    buffers.raw_luma_frame[80:120, 20:140] = 255  # Clipped highlights in ROI
    quality_clipped = morphology.calculate_photometric_confidence(buffers.raw_luma_frame)
    assert quality_clipped == 0

    # 3. Underexposed frame with crushed blacks in ROI: photometric_confidence should drop to 0
    buffers.raw_luma_frame.fill(128)
    buffers.raw_luma_frame[80:120, 20:140] = 5  # Crushed blacks in ROI
    quality_crushed = morphology.calculate_photometric_confidence(buffers.raw_luma_frame)
    assert quality_crushed == 0

    # 4. Partial corruption (20% corrupted pixels in ROI)
    buffers.raw_luma_frame.fill(128)
    # Total ROI size: 40 * 120 = 4800 pixels. Corrupt 20% (8 rows out of 40)
    buffers.raw_luma_frame[80:88, 20:140] = 0
    quality_partial = morphology.calculate_photometric_confidence(buffers.raw_luma_frame)
    assert 0 < quality_partial < 255


def test_gamma_lut_expansion(default_pipeline_configuration: PipelineConfiguration) -> None:
    """Verifies that Gamma LUT expands midtones and suppresses black crush."""
    width, height = 160, 120
    morphology = SpatialMorphology(
        configuration=default_pipeline_configuration, height=height, width=width
    )

    # Check gamma property
    assert morphology.gamma == 0.65

    # For gamma=0.65:
    # Input 64: 255 * (64/255)^0.65 ≈ 103.5 -> 103
    expected_mid = int(((64.0 / 255.0) ** 0.65) * 255.0)
    assert morphology._gamma_lut[0] == 0
    assert morphology._gamma_lut[255] == 255
    assert morphology._gamma_lut[64] == expected_mid
    assert morphology._gamma_lut[64] > 64  # Expanded shadow/midtone

    # Dynamic update of gamma
    morphology.set_gamma(1.0)
    assert morphology.gamma == 1.0
    assert morphology._gamma_lut[64] == 64


def test_morphological_opening_noise_suppression(
    default_pipeline_configuration: PipelineConfiguration,
) -> None:
    """Verifies that morphological opening dissolves 1-2 pixel isotropic texture noise."""
    width, height = 160, 120
    morphology = SpatialMorphology(
        configuration=default_pipeline_configuration, height=height, width=width
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Mark as calibrated to bypass boot calibration
    morphology._calibration_profile = CalibrationProfile(
        is_calibrated=True,
        floor_mean_luminance=128.0,
        floor_variance=10.0,
        floor_standard_deviation=3.0,
        dynamic_threshold=20,
    )

    # Frame with uniform ground and isolated 1-pixel high-contrast texture noise
    buffers.raw_luma_frame.fill(128)
    buffers.raw_luma_frame[100, 80] = 250  # 1-pixel texture noise speck

    morphology.process(
        raw_luma_frame=buffers.raw_luma_frame,
        blurred_buffer=buffers.blurred_frame,
        gradient_buffer=buffers.morphological_gradient_frame,
        binary_mask_buffer=buffers.binary_obstacle_mask,
    )

    # The isolated 1-pixel speck should be eliminated by the opening filter
    assert buffers.binary_obstacle_mask[100, 80] == 0


