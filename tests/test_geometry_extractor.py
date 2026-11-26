"""Unit tests for GeometryExtractor (Motor 3) and topological analysis."""

import numpy as np
import pytest

from src.core.types import (
    CalibrationProfile,
    MacroState,
    PipelineConfiguration,
    StaticBufferPool,
)
from src.pipeline.geometry_extractor import GeometryExtractor


@pytest.fixture
def default_pipeline_configuration() -> PipelineConfiguration:
    return PipelineConfiguration(
        boot_calibration_frames=30,
        safe_crest_fraction=0.3333333333,
        box_blur_kernel_size=3,
        morphological_gradient_kernel_size=3,
        rdp_epsilon=2.0,
        max_polyline_vertices=4,
        sector_count=16,
        variance_threshold_multiplier=1.5,
        minimum_component_area_pixels=50,
    )


@pytest.fixture
def default_ipm_lut() -> list[float]:
    # Linear scale from 250 cm at row 0 down to 25 cm at row 119
    return list(np.linspace(250.0, 25.0, 120))


@pytest.fixture
def calibrated_profile() -> CalibrationProfile:
    return CalibrationProfile(
        is_calibrated=True,
        floor_mean_luminance=120.0,
        floor_variance=20.0,
        floor_standard_deviation=4.47,
        dynamic_threshold=35,
    )


def test_connected_component_filters_floating_islands(
    default_pipeline_configuration: PipelineConfiguration,
    default_ipm_lut: list[float],
    calibrated_profile: CalibrationProfile,
) -> None:
    """Verifies that unattached ground islands (not touching chassis) are discarded."""
    width, height = 160, 120
    extractor = GeometryExtractor(
        configuration=default_pipeline_configuration,
        ipm_lut_centimeters=default_ipm_lut,
        height=height,
        width=width,
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Obstacle mask: everywhere obstacle (255)
    buffers.binary_obstacle_mask.fill(255)

    # Create connected ground at the bottom (chassis support)
    buffers.binary_obstacle_mask[90:120, 60:100] = 0

    # Create a floating island in the upper middle (rows 20:40, cols 60:100)
    buffers.binary_obstacle_mask[20:40, 60:100] = 0

    frame = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )

    # The floating island should NOT be present in traversable_ground_mask
    assert buffers.traversable_ground_mask[30, 80] == 0
    # But the chassis-anchored ground should be present
    assert buffers.traversable_ground_mask[105, 80] == 255
    assert frame.macro_state != MacroState.TOTAL_BLOCKAGE


def test_corridor_center_and_width_calculation(
    default_pipeline_configuration: PipelineConfiguration,
    default_ipm_lut: list[float],
    calibrated_profile: CalibrationProfile,
) -> None:
    """Verifies that corridor gap center and width correctly reflect open passages."""
    width, height = 160, 120
    extractor = GeometryExtractor(
        configuration=default_pipeline_configuration,
        ipm_lut_centimeters=default_ipm_lut,
        height=height,
        width=width,
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Scenario: Corridor on the right side: cols 100 to 150
    buffers.binary_obstacle_mask.fill(255)
    buffers.binary_obstacle_mask[:, 100:150] = 0

    frame = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )

    # Since the corridor is on the right side (cols 100-150, center 125, width/2=80)
    # gap_center should be positive
    assert frame.gap_center > 0
    assert frame.gap_width > 0


def test_emergency_blockage_when_no_ground_anchored(
    default_pipeline_configuration: PipelineConfiguration,
    default_ipm_lut: list[float],
    calibrated_profile: CalibrationProfile,
) -> None:
    """Verifies that an immediate obstacle directly against the chassis triggers TOTAL_BLOCKAGE."""
    width, height = 160, 120
    extractor = GeometryExtractor(
        configuration=default_pipeline_configuration,
        ipm_lut_centimeters=default_ipm_lut,
        height=height,
        width=width,
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Obstacle mask completely full (solid wall / no ground at all)
    buffers.binary_obstacle_mask.fill(255)

    frame = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )

    assert frame.macro_state == MacroState.TOTAL_BLOCKAGE
    assert frame.min_clearance == 0
    assert frame.gap_width == 0
    assert frame.sector_mask == 0x0000


def test_canonical_quadrilateral_ordering_and_invariants(
    default_pipeline_configuration: PipelineConfiguration,
    default_ipm_lut: list[float],
    calibrated_profile: CalibrationProfile,
) -> None:
    """Verifies canonical ordering (V0:BL, V1:TL, V2:TR, V3:BR) and geometric invariants."""
    width, height = 160, 120
    extractor = GeometryExtractor(
        configuration=default_pipeline_configuration,
        ipm_lut_centimeters=default_ipm_lut,
        height=height,
        width=width,
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Trapezoidal corridor in center
    buffers.binary_obstacle_mask.fill(255)
    for row in range(40, 120):
        # Narrows from width 100 at bottom to width 40 at row 40
        half_width = int(20 + ((row - 40) / 80.0) * 30)
        buffers.binary_obstacle_mask[row, 80 - half_width : 80 + half_width] = 0

    frame = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )

    assert len(frame.polyline) == 4
    v0, v1, v2, v3 = frame.polyline

    # Invariant 1: Base vertices are anchored at the bottom row (Y = 119)
    assert v0.y == 119
    assert v3.y == 119
    assert v0.x <= v3.x

    # Invariant 2: Top vertices are at the forward horizon (Y = 40)
    assert v1.y == 40
    assert v2.y == 40

    # Invariant 3: Anti-Bowtie condition (X_V1 <= X_V2)
    assert v1.x <= v2.x


def test_canonical_quadrilateral_triangle_collapse(
    default_pipeline_configuration: PipelineConfiguration,
    default_ipm_lut: list[float],
    calibrated_profile: CalibrationProfile,
) -> None:
    """Verifies that a corridor tapering to a single point collapses V1 and V2 to the same apex."""
    width, height = 160, 120
    extractor = GeometryExtractor(
        configuration=default_pipeline_configuration,
        ipm_lut_centimeters=default_ipm_lut,
        height=height,
        width=width,
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Triangular corridor tapering to single pixel at (80, 50)
    buffers.binary_obstacle_mask.fill(255)
    for row in range(50, 120):
        half_width = int(((row - 50) / 70.0) * 40)
        buffers.binary_obstacle_mask[row, 80 - half_width : 80 + half_width + 1] = 0

    frame = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )

    v0, v1, v2, v3 = frame.polyline
    assert v0.y == 119
    assert v3.y == 119
    # Apex at row 50: V1 and V2 should be identical or within 1 pixel
    assert v1.y == 50
    assert v2.y == 50
    assert abs(v1.x - v2.x) <= 1


def test_canonical_quadrilateral_blockage_collapse(
    default_pipeline_configuration: PipelineConfiguration,
    default_ipm_lut: list[float],
    calibrated_profile: CalibrationProfile,
) -> None:
    """Verifies that in total blockage, all 4 vertices collapse to the baseline."""
    width, height = 160, 120
    extractor = GeometryExtractor(
        configuration=default_pipeline_configuration,
        ipm_lut_centimeters=default_ipm_lut,
        height=height,
        width=width,
    )
    buffers = StaticBufferPool(width=width, height=height)

    # Completely blocked
    buffers.binary_obstacle_mask.fill(255)

    frame = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )

    for vertex in frame.polyline:
        assert vertex.y == 119
        assert vertex.x == 80


def test_chassis_track_width_anchoring(
    default_pipeline_configuration: PipelineConfiguration,
    default_ipm_lut: list[float],
    calibrated_profile: CalibrationProfile,
) -> None:
    """Verifies that ground candidate must intersect the chassis track width footprint at row 119."""
    width, height = 160, 120
    extractor = GeometryExtractor(
        configuration=default_pipeline_configuration,
        ipm_lut_centimeters=default_ipm_lut,
        height=height,
        width=width,
    )
    buffers = StaticBufferPool(width=width, height=height)

    # 1. Scenario: Ground only at the extreme left (cols 0 to 20, row 100 to 120)
    # Outside chassis track width [32 to 128]
    buffers.binary_obstacle_mask.fill(255)
    buffers.binary_obstacle_mask[100:120, 0:20] = 0

    frame_outside = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )
    assert frame_outside.macro_state == MacroState.TOTAL_BLOCKAGE
    assert np.count_nonzero(buffers.traversable_ground_mask) == 0

    # 2. Scenario: Ground inside the chassis track width (cols 70 to 90, row 100 to 120)
    buffers.binary_obstacle_mask.fill(255)
    buffers.binary_obstacle_mask[100:120, 70:90] = 0

    frame_inside = extractor.extract(
        binary_obstacle_mask=buffers.binary_obstacle_mask,
        traversable_ground_mask=buffers.traversable_ground_mask,
        labels_buffer=buffers.labels_buffer,
        calibration_profile=calibrated_profile,
    )
    assert frame_inside.macro_state != MacroState.TOTAL_BLOCKAGE
    assert np.count_nonzero(buffers.traversable_ground_mask) > 0


