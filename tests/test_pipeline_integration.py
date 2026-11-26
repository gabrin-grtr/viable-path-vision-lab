"""End-to-end integration tests for the full classical vision pipeline."""

import time
from pathlib import Path

import pytest

from src.core.types import VisionConfiguration
from src.main import VisionSubsystemOrchestrator


@pytest.fixture
def static_config_path() -> Path:
    config_file = Path("config/config.json")
    if not config_file.exists():
        # Fallback if executing from a different subfolder
        config_file = Path(__file__).parent.parent / "config" / "config.json"
    return config_file


def test_full_pipeline_end_to_end(static_config_path: Path) -> None:
    """Verifies that the entire pipeline runs deterministically and produces valid payloads."""
    configuration = VisionConfiguration.from_json_file(static_config_path)

    orchestrator = VisionSubsystemOrchestrator(
        configuration=configuration,
        mode="dev",
        source="synthetic",
    )

    # Run 40 frames sequentially to pass boot calibration (30 frames)
    # and produce steady-state topological frames
    frame_durations = []
    for frame_idx in range(40):
        start_time = time.monotonic()

        # Step 1: Capture
        success = orchestrator._camera_stream.read_frame(orchestrator._buffers.raw_luma_frame)
        assert success

        # Step 2: Morphology
        orchestrator._morphology_engine.process(
            raw_luma_frame=orchestrator._buffers.raw_luma_frame,
            blurred_buffer=orchestrator._buffers.blurred_frame,
            gradient_buffer=orchestrator._buffers.morphological_gradient_frame,
            binary_mask_buffer=orchestrator._buffers.binary_obstacle_mask,
        )

        # Step 3: Geometry
        frame = orchestrator._geometry_engine.extract(
            binary_obstacle_mask=orchestrator._buffers.binary_obstacle_mask,
            traversable_ground_mask=orchestrator._buffers.traversable_ground_mask,
            labels_buffer=orchestrator._buffers.labels_buffer,
            calibration_profile=orchestrator._morphology_engine.calibration_profile,
        )

        # Step 4: Serialize
        payload = orchestrator._serializer_engine.serialize(
            frame=frame, frame_id=orchestrator._rolling_frame_id
        )

        # Step 5: Transmit
        sent = orchestrator._transceiver.send(payload)
        assert sent

        orchestrator._rolling_frame_id = (orchestrator._rolling_frame_id + 1) & 0xFF
        duration_ms = (time.monotonic() - start_time) * 1000.0
        frame_durations.append(duration_ms)

    orchestrator.cleanup()

    # Verify calibration finished
    assert orchestrator._morphology_engine.is_calibrated

    # Verify transmitted packets
    transmitted = getattr(orchestrator._transceiver, "transmitted_packets", [])
    assert len(transmitted) == 40
    for packet in transmitted:
        assert len(packet) == 22
        assert packet[0] == 0xAA

    # Verify performance: mean processing time must be well under 66.6 ms (15 FPS target)
    mean_duration = sum(frame_durations) / len(frame_durations)
    assert mean_duration < 66.6, f"Mean frame processing time ({mean_duration:.2f} ms) exceeds 66.6 ms budget"

