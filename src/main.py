"""Main orchestrator for the Biological-Inspired Classical Computer Vision Subsystem.

Manages startup lifecycle, static zero-copy buffer allocations, hardware acquisition,
sequential pipeline execution, deterministic 15 FPS timing regulation, and graceful OS shutdown.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path
from types import FrameType
from typing import Optional

# Ensure project root is available in sys.path when executed directly
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.interfaces import CameraStreamProtocol, TransceiverProtocol
from src.core.types import StaticBufferPool, VisionConfiguration
from src.drivers.camera_driver import CameraDriver
from src.drivers.mock_camera import MockCameraStream
from src.drivers.uart_transceiver import MockUartTransceiver, UartTransceiver
from src.pipeline.geometry_extractor import GeometryExtractor
from src.pipeline.protocol_serializer import ProtocolSerializer
from src.pipeline.spatial_morphology import SpatialMorphology

logger = logging.getLogger("cv_subsystem")


class VisionSubsystemOrchestrator:
    """Manages system lifecycle, deterministic pipeline execution, and hardware cleanup."""

    def __init__(
        self,
        configuration: VisionConfiguration,
        mode: str,
        source: str,
        serial_port: Optional[str] = None,
        baud_rate: Optional[int] = None,
    ) -> None:
        self._configuration = configuration
        self._mode = mode
        self._source = source
        self._is_running = False

        # Apply overrides to serial configuration if specified via CLI
        active_port = serial_port or configuration.serial.port
        active_baud = baud_rate or configuration.serial.baud_rate

        # Initialize static zero-copy memory buffers
        width = configuration.camera.width
        height = configuration.camera.height
        self._buffers = StaticBufferPool(width=width, height=height)

        # Initialize hardware or mock camera stream
        self._camera_stream: CameraStreamProtocol = self._create_camera_stream(
            mode=mode, source=source, width=width, height=height, fps=configuration.camera.target_fps
        )

        # Initialize pipeline engines
        self._morphology_engine = SpatialMorphology(
            configuration=configuration.pipeline, height=height, width=width
        )
        self._geometry_engine = GeometryExtractor(
            configuration=configuration.pipeline,
            ipm_lut_centimeters=configuration.ipm_lut_centimeters,
            height=height,
            width=width,
        )
        self._serializer_engine = ProtocolSerializer()

        # Initialize serial transceiver (hardware in prod, mock in dev)
        self._transceiver: TransceiverProtocol = self._create_transceiver(
            mode=mode, port=active_port, baud_rate=active_baud, timeout=configuration.serial.timeout_seconds
        )

        # Frame timing and sequential identifier
        self._frame_interval_seconds = 1.0 / float(configuration.camera.target_fps)
        self._rolling_frame_id: int = 0

    def _create_camera_stream(
        self, mode: str, source: str, width: int, height: int, fps: int
    ) -> CameraStreamProtocol:
        """Instantiates camera driver or mock source depending on mode and source type."""
        # Check if source is a physical camera device index (e.g. '0', '2') or V4L2 device node
        is_physical_camera = source.isdigit() or source.startswith("/dev/video")
        if is_physical_camera:
            import dataclasses

            device_index = (
                int(source.replace("/dev/video", ""))
                if not source.isdigit()
                else int(source)
            )
            camera_config = dataclasses.replace(
                self._configuration.camera, device_index=device_index
            )
            return CameraDriver(camera_config)

        # Development mode: supports synthetic pattern or recorded video file
        return MockCameraStream(
            source=source,
            width=width,
            height=height,
            target_fps=fps,
            loop_video=True,
            throttle_to_fps=(mode == "dev"),
        )

    def _create_transceiver(
        self, mode: str, port: str, baud_rate: int, timeout: float
    ) -> TransceiverProtocol:
        """Instantiates serial transceiver with graceful fallback to mock."""
        if mode == "prod":
            try:
                from src.core.types import SerialConfiguration

                active_serial_config = SerialConfiguration(
                    port=port, baud_rate=baud_rate, timeout_seconds=timeout
                )
                return UartTransceiver(active_serial_config)
            except Exception as error:
                logger.error(
                    "Failed to open hardware UART on %s (%s). Falling back to mock transceiver.",
                    port,
                    str(error),
                )
                return MockUartTransceiver()

        return MockUartTransceiver()

    def run(self) -> None:
        """Executes deterministic single-threaded perception loop."""
        self._is_running = True
        logger.info(
            "Starting Vision Subsystem loop in '%s' mode (Target: %d FPS)",
            self._mode,
            self._configuration.camera.target_fps,
        )

        while self._is_running:
            loop_start_time = time.monotonic()

            # Step 1: Capture luminance frame into pre-allocated buffer
            read_success = self._camera_stream.read_frame(self._buffers.raw_luma_frame)
            if not read_success:
                logger.warning("Frame acquisition dropped or source ended.")
                time.sleep(self._frame_interval_seconds)
                continue

            # Step 2: Spatial filtering and morphological gradient
            self._morphology_engine.process(
                raw_luma_frame=self._buffers.raw_luma_frame,
                blurred_buffer=self._buffers.blurred_frame,
                gradient_buffer=self._buffers.morphological_gradient_frame,
                binary_mask_buffer=self._buffers.binary_obstacle_mask,
            )

            # Calculate dynamic real-time photometric confidence metric
            photometric_confidence = self._morphology_engine.calculate_photometric_confidence(
                self._buffers.raw_luma_frame
            )

            # Step 3: Geometry and topological feature extraction
            topological_frame = self._geometry_engine.extract(
                binary_obstacle_mask=self._buffers.binary_obstacle_mask,
                traversable_ground_mask=self._buffers.traversable_ground_mask,
                labels_buffer=self._buffers.labels_buffer,
                calibration_profile=self._morphology_engine.calibration_profile,
                photometric_confidence=photometric_confidence,
            )

            # Step 4: Serialize into 22-byte C-struct with CRC16
            payload = self._serializer_engine.serialize(
                frame=topological_frame, frame_id=self._rolling_frame_id
            )

            # Step 5: Transmit over UART
            self._transceiver.send(payload)

            # Log frame telemetry in debug mode
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Frame #%03d | State=%s | GapCenter=%+4d | GapWidth=%3d | Clearances(L/M/R)=%3d/%3d/%3d | PhotoConf=%3d",
                    self._rolling_frame_id,
                    topological_frame.macro_state.name,
                    topological_frame.gap_center,
                    topological_frame.gap_width,
                    topological_frame.clearance_left,
                    topological_frame.clearance_mid,
                    topological_frame.clearance_rgt,
                    topological_frame.photometric_confidence,
                )

            # Increment rolling frame counter (0-255)
            self._rolling_frame_id = (self._rolling_frame_id + 1) & 0xFF

            # Step 6: Frame-rate regulation (deterministic 15 FPS)
            elapsed_time = time.monotonic() - loop_start_time
            sleep_time = self._frame_interval_seconds - elapsed_time
            if sleep_time > 0.0:
                time.sleep(sleep_time)
            elif elapsed_time > self._frame_interval_seconds:
                logger.debug(
                    "Frame deadline overrun: took %.2f ms (budget: %.2f ms)",
                    elapsed_time * 1000.0,
                    self._frame_interval_seconds * 1000.0,
                )

    def stop(self) -> None:
        """Signals the loop to terminate and releases resources cleanly."""
        logger.info("Stopping Vision Subsystem...")
        self._is_running = False

    def cleanup(self) -> None:
        """Releases camera and communication resources."""
        logger.info("Releasing hardware and communication resources...")
        try:
            self._camera_stream.release()
        except Exception as error:
            logger.warning("Error releasing camera stream: %s", str(error))

        try:
            self._transceiver.close()
        except Exception as error:
            logger.warning("Error closing serial transceiver: %s", str(error))

        logger.info("Clean shutdown completed.")


def configure_logging(debug: bool, log_file: Optional[str]) -> None:
    """Configures structured standard logging."""
    log_level = logging.DEBUG if debug else logging.INFO
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(file_path), encoding="utf-8"))

    logging.basicConfig(level=log_level, format=log_format, handlers=handlers, force=True)


def parse_command_line_arguments() -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(
        description="Biological-Inspired Classical Computer Vision Subsystem (Phase 1)"
    )
    parser.add_argument(
        "--mode",
        choices=["dev", "prod"],
        default="dev",
        help="Operating mode: 'dev' for simulation/workstation, 'prod' for embedded Raspberry Pi.",
    )
    parser.add_argument(
        "--source",
        default="synthetic",
        help="Video source: camera device index ('0'), file path ('video.mp4'), or 'synthetic'.",
    )
    parser.add_argument(
        "--config",
        default="config/config.json",
        help="Path to static JSON configuration file.",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="UART serial port path override (e.g. /dev/ttyS0).",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=None,
        help="UART baud rate override (e.g. 115200).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable detailed debug logging.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional destination file path for logging output.",
    )
    return parser.parse_args()


def main() -> None:
    """Entrypoint for the vision subsystem daemon."""
    arguments = parse_command_line_arguments()
    configure_logging(debug=arguments.debug, log_file=arguments.log_file)

    config_path = Path(arguments.config)
    if not config_path.exists():
        logger.error("Configuration file not found: %s", arguments.config)
        sys.exit(1)

    configuration = VisionConfiguration.from_json_file(config_path)

    orchestrator = VisionSubsystemOrchestrator(
        configuration=configuration,
        mode=arguments.mode,
        source=arguments.source,
        serial_port=arguments.port,
        baud_rate=arguments.baud,
    )

    def handle_shutdown_signal(signal_number: int, _frame: Optional[FrameType]) -> None:
        signal_name = signal.Signals(signal_number).name
        logger.info("Received OS signal %s. Initiating graceful shutdown...", signal_name)
        orchestrator.stop()

    signal.signal(signal.SIGINT, handle_shutdown_signal)
    signal.signal(signal.SIGTERM, handle_shutdown_signal)

    try:
        orchestrator.run()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt intercepted.")
    finally:
        orchestrator.cleanup()


if __name__ == "__main__":
    main()

