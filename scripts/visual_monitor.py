"""Visual Monitor and Testing Web Dashboard for the Vision Subsystem.

Provides real-time browser-based monitoring (at http://localhost:8080) for testing
and sensor calibration without requiring desktop GUI dependencies (works natively
with opencv-python-headless).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import FrameType
from typing import Optional

# Ensure project root is available in sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np

from src.core.interfaces import CameraStreamProtocol
from src.core.types import (
    MacroState,
    StaticBufferPool,
    TopologicalFrame,
    VisionConfiguration,
)
from src.drivers.camera_driver import CameraDriver
from src.drivers.mock_camera import MockCameraStream
from src.pipeline.geometry_extractor import GeometryExtractor
from src.pipeline.protocol_serializer import ProtocolSerializer
from src.pipeline.spatial_morphology import SpatialMorphology

logger = logging.getLogger("visual_monitor")

# Global thread-safe frame container for MJPEG streaming
_latest_jpeg_frame: Optional[bytes] = None
_frame_lock = threading.Lock()


HTML_PAGE_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Viable Path Vision Monitor</title>
    <style>
        body {
            margin: 0;
            padding: 20px;
            background-color: #0f141c;
            color: #e6edf3;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            text-align: center;
        }
        h1 {
            margin-bottom: 8px;
            font-size: 24px;
            color: #58a6ff;
        }
        p.subtitle {
            margin-top: 0;
            margin-bottom: 20px;
            color: #8b949e;
            font-size: 14px;
        }
        .stream-container {
            display: inline-block;
            border: 2px solid #30363d;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 8px 24px rgba(0,0,0,0.5);
            background-color: #000;
        }
        img.stream-view {
            display: block;
            max-width: 100%;
            height: auto;
            image-rendering: pixelated;
        }
        .info-panel {
            margin-top: 15px;
            font-size: 13px;
            color: #8b949e;
        }
        .badge {
            background-color: #238636;
            color: #fff;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 600;
        }
    </style>
</head>
<body>
    <h1>Viable Path Vision Monitor</h1>
    <p class="subtitle">Live Perception &amp; Topological Clearance Stream <span class="badge">15 FPS</span></p>
    <div class="stream-container">
        <img class="stream-view" src="/stream.mjpg" alt="Live Stream" width="640" height="480">
    </div>
    <div class="info-panel">
        Resolution: 160&times;120 Native (Upscaled 4x for visualization) | Target: ESP32-S3 FreeRTOS
    </div>
</body>
</html>
"""


class StreamingHttpServerHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the dashboard page and multi-part MJPEG stream."""

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(HTML_PAGE_CONTENT.encode("utf-8"))))
            self.end_headers()
            self.wfile.write(HTML_PAGE_CONTENT.encode("utf-8"))

        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.end_headers()

            try:
                while True:
                    with _frame_lock:
                        frame_bytes = _latest_jpeg_frame

                    if frame_bytes is not None:
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(frame_bytes)).encode("ascii") + b"\r\n\r\n"
                        )
                        self.wfile.write(header)
                        self.wfile.write(frame_bytes)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()

                    time.sleep(0.066)  # ~15 FPS transmission
            except (BrokenPipeError, ConnectionResetError):
                # Client closed browser tab
                pass
        else:
            self.send_error(404, "File Not Found")

    def log_message(self, format_string: str, *args: object) -> None:
        """Suppress noisy HTTP access logging to preserve clean terminal output."""
        return


class VisualMonitorOrchestrator:
    """Runs the vision pipeline and builds a rich 4-quadrant visual composite."""

    def __init__(
        self,
        configuration: VisionConfiguration,
        source: str,
        http_port: int,
    ) -> None:
        self._configuration = configuration
        self._source = source
        self._http_port = http_port
        self._is_running = False

        width = configuration.camera.width
        height = configuration.camera.height
        self._buffers = StaticBufferPool(width=width, height=height)

        # Initialize camera stream
        self._camera_stream = self._create_camera_stream(source=source, width=width, height=height)

        # Initialize pipeline engines
        self._morphology_engine = SpatialMorphology(
            configuration=configuration.pipeline, height=height, width=width
        )
        self._morphology_engine.load_calibration_overrides()
        self._geometry_engine = GeometryExtractor(
            configuration=configuration.pipeline,
            ipm_lut_centimeters=configuration.ipm_lut_centimeters,
            height=height,
            width=width,
        )
        self._serializer_engine = ProtocolSerializer()

        self._frame_interval = 1.0 / float(configuration.camera.target_fps)
        self._rolling_frame_id = 0

        # Pre-allocate composite canvas (640x480 RGB)
        self._canvas = np.zeros((480, 640, 3), dtype=np.uint8)

        # Start background HTTP server
        self._http_server = ThreadingHTTPServer(("0.0.0.0", http_port), StreamingHttpServerHandler)
        self._server_thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        self._server_thread.start()
        logger.info("Visual Monitor web server running at: http://localhost:%d", http_port)

    def _create_camera_stream(
        self, source: str, width: int, height: int
    ) -> CameraStreamProtocol:
        is_physical_camera = source.isdigit() or source.startswith("/dev/video")
        if is_physical_camera:
            device_index = (
                int(source.replace("/dev/video", ""))
                if not source.isdigit()
                else int(source)
            )
            camera_config = dataclasses.replace(
                self._configuration.camera, device_index=device_index
            )
            return CameraDriver(camera_config)

        return MockCameraStream(
            source=source,
            width=width,
            height=height,
            target_fps=self._configuration.camera.target_fps,
            loop_video=True,
            throttle_to_fps=True,
        )

    def run(self) -> None:
        """Runs the perception loop and updates the streaming canvas."""
        global _latest_jpeg_frame
        self._is_running = True
        logger.info("Starting Visual Perception loop with source: %s", self._source)

        while self._is_running:
            loop_start = time.monotonic()

            # 1. Capture
            success = self._camera_stream.read_frame(self._buffers.raw_luma_frame)
            if not success:
                time.sleep(self._frame_interval)
                continue

            # 2. Morphology
            self._morphology_engine.process(
                raw_luma_frame=self._buffers.raw_luma_frame,
                blurred_buffer=self._buffers.blurred_frame,
                gradient_buffer=self._buffers.morphological_gradient_frame,
                binary_mask_buffer=self._buffers.binary_obstacle_mask,
            )

            # 3. Geometry
            photometric_confidence = self._morphology_engine.calculate_photometric_confidence(self._buffers.raw_luma_frame)
            topological_frame = self._geometry_engine.extract(
                binary_obstacle_mask=self._buffers.binary_obstacle_mask,
                traversable_ground_mask=self._buffers.traversable_ground_mask,
                labels_buffer=self._buffers.labels_buffer,
                calibration_profile=self._morphology_engine.calibration_profile,
                photometric_confidence=photometric_confidence,
            )

            # 4. Render 4-quadrant composite
            self._render_composite_canvas(topological_frame)

            # 5. Compress to JPEG for HTTP stream
            _, jpeg_data = cv2.imencode(".jpg", self._canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with _frame_lock:
                _latest_jpeg_frame = jpeg_data.tobytes()

            self._rolling_frame_id = (self._rolling_frame_id + 1) & 0xFF

            elapsed = time.monotonic() - loop_start
            sleep_time = self._frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _render_composite_canvas(self, frame: TopologicalFrame) -> None:
        """Draws the 4-quadrant visualization canvas."""
        # 1. Top-Left: Raw Luminance with Safe Crest overlay and Strict ROI
        raw_bgr = cv2.cvtColor(self._buffers.raw_luma_frame, cv2.COLOR_GRAY2BGR)
        safe_crest_row = int(self._configuration.camera.height * (1.0 - self._configuration.pipeline.safe_crest_fraction))
        cv2.line(raw_bgr, (0, safe_crest_row), (160, safe_crest_row), (0, 255, 0), 1)
        cv2.rectangle(raw_bgr, (20, 80), (140, 119), (255, 255, 0), 1)

        quad_top_left = cv2.resize(raw_bgr, (320, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(quad_top_left, "1. Raw Luma + Strict ROI", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 2. Top-Right: Morphological Gradient (Discontinuities)
        grad_colored = cv2.applyColorMap(self._buffers.morphological_gradient_frame, cv2.COLORMAP_INFERNO)
        quad_top_right = cv2.resize(grad_colored, (320, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(quad_top_right, "2. Morphological Gradient", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 3. Bottom-Left: Traversable Ground & Canonical Quadrilateral
        ground_vis = np.zeros((120, 160, 3), dtype=np.uint8)
        ground_vis[self._buffers.traversable_ground_mask > 0] = (30, 180, 50)  # Green ground
        ground_vis[self._buffers.binary_obstacle_mask > 0] = (40, 40, 200)   # Red obstacles

        # Draw Canonical Quadrilateral: V0 -> V1 -> V2 -> V3 -> V0
        if len(frame.polyline) == 4:
            quad_pts = np.array(
                [[frame.polyline[0].x, frame.polyline[0].y],
                 [frame.polyline[1].x, frame.polyline[1].y],
                 [frame.polyline[2].x, frame.polyline[2].y],
                 [frame.polyline[3].x, frame.polyline[3].y]],
                dtype=np.int32,
            )
            cv2.polylines(ground_vis, [quad_pts], isClosed=True, color=(0, 255, 255), thickness=1)

            # Draw vertices: V0 (Blue), V1 (Green), V2 (Cyan), V3 (Red)
            vertex_colors = [(255, 100, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255)]
            for v_idx, (vertex, v_color) in enumerate(zip(frame.polyline, vertex_colors)):
                cv2.circle(ground_vis, (vertex.x, vertex.y), 2, v_color, -1)

        # Draw Gap Center Line
        gap_center_px = int(80 + (frame.gap_center / 127.0) * 80)
        cv2.line(ground_vis, (gap_center_px, 60), (gap_center_px, 119), (255, 255, 0), 1)

        quad_bottom_left = cv2.resize(ground_vis, (320, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(quad_bottom_left, "3. Traversable Ground & Canonical Quad", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # 4. Bottom-Right: HUD & Telemetry Dashboard
        quad_bottom_right = np.zeros((240, 320, 3), dtype=np.uint8)
        quad_bottom_right.fill(20)

        # Macro state badge
        state_color = (0, 200, 0)
        if frame.macro_state == MacroState.IRREGULAR_TERRAIN:
            state_color = (0, 200, 255)
        elif frame.macro_state == MacroState.PROXIMITY_ALERT:
            state_color = (0, 140, 255)
        elif frame.macro_state == MacroState.TOTAL_BLOCKAGE:
            state_color = (0, 0, 255)

        cv2.rectangle(quad_bottom_right, (10, 10), (310, 45), state_color, -1)
        cv2.putText(
            quad_bottom_right,
            f"STATE: {frame.macro_state.name}",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
        )

        # Metrics readouts
        cv2.putText(quad_bottom_right, f"Frame ID: #{self._rolling_frame_id:03d}", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(quad_bottom_right, f"Gap Center: {frame.gap_center:+4d} [-127, 127]", (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.putText(quad_bottom_right, f"Gap Width:  {frame.gap_width:3d} [0, 255]", (15, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.putText(quad_bottom_right, f"Clearance L/M/R: {frame.clearance_left}/{frame.clearance_mid}/{frame.clearance_rgt} cm", (15, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1)
        cv2.putText(quad_bottom_right, f"Photometric Conf: {frame.photometric_confidence:3d} [0, 255]", (15, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 100), 1)

        # Sector mask indicator (16 discrete boxes)
        cv2.putText(quad_bottom_right, "16-Sector Mask (L -> R):", (15, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        for sector_idx in range(16):
            is_clear = (frame.sector_mask & (1 << sector_idx)) != 0
            box_color = (0, 220, 0) if is_clear else (0, 0, 220)
            box_x = 15 + sector_idx * 18
            cv2.rectangle(quad_bottom_right, (box_x, 210), (box_x + 14, 225), box_color, -1)

        # Assemble into 640x480 canvas
        self._canvas[0:240, 0:320] = quad_top_left
        self._canvas[0:240, 320:640] = quad_top_right
        self._canvas[240:480, 0:320] = quad_bottom_left
        self._canvas[240:480, 320:640] = quad_bottom_right

        # Dividing grid lines
        cv2.line(self._canvas, (320, 0), (320, 480), (50, 50, 50), 1)
        cv2.line(self._canvas, (0, 240), (640, 240), (50, 50, 50), 1)

    def stop(self) -> None:
        """Stops the perception loop and releases resources."""
        self._is_running = False
        try:
            self._camera_stream.release()
        except Exception:
            pass
        try:
            self._http_server.shutdown()
        except Exception:
            pass
        logger.info("Visual monitor stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Viable Path Visual Monitor Web Dashboard")
    parser.add_argument("--source", default="0", help="Camera index ('0', '2'), file ('video.mp4'), or 'synthetic'")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port (default: 8080)")
    parser.add_argument("--config", default="config/config.json", help="Path to config.json")
    arguments = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    config_path = Path(arguments.config)
    configuration = VisionConfiguration.from_json_file(config_path)

    orchestrator = VisualMonitorOrchestrator(
        configuration=configuration,
        source=arguments.source,
        http_port=arguments.port,
    )

    def signal_handler(_signum: int, _frame: Optional[FrameType]) -> None:
        orchestrator.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        orchestrator.run()
    except KeyboardInterrupt:
        pass
    finally:
        orchestrator.stop()


if __name__ == "__main__":
    main()

