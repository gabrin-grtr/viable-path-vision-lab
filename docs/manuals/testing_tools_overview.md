# Testing & Operational Tools Overview

The Viable Path Vision Subsystem includes three distinct executables designed to support the full engineering lifecycle: from initial optical sensor calibration, through real-time desktop visualization and field trials, to headless embedded deployment on the robot chassis.

---

## Tool Comparison Matrix

| Tool | Executable Path | Interface Type | Default Port | Primary Purpose |
|:---|:---|:---:|:---:|:---|
| **Production Daemon** | [`src/main.py`](../../src/main.py) | Headless CLI | N/A | Production embedded deployment; transmits 22-byte binary telemetry over UART to the ESP32-S3. |
| **Visual Monitor Tool** | [`scripts/visual_monitor.py`](../../scripts/visual_monitor.py) | Web Dashboard (MJPEG) | `8080` | Real-time 4-quadrant visual inspection, HUD telemetry display, and pre-recorded video playback. |
| **Camera Calibration Tool** | [`scripts/calibrate_camera.py`](../../scripts/calibrate_camera.py) | Web / OpenCV GUI | `8081` | Optical parameter tuning (Exposure, Gain, Gamma LUT, Threshold) and configuration persistence. |

---

## Detailed Manuals

- [Visual Monitor Tool Manual (`docs/manuals/visual_monitor_manual.md`)](../../docs/manuals/visual_monitor_manual.md)
- [Camera Calibration Tool Manual (`docs/manuals/camera_calibration_manual.md`)](../../docs/manuals/camera_calibration_manual.md)
- [Production Daemon Manual (`docs/manuals/production_daemon_manual.md`)](../../docs/manuals/production_daemon_manual.md)

