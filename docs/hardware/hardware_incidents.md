# Hardware Incidents Log: Embedded Linux Video Capture Subsystem

This document records physical hardware topology findings, device node behaviors, and Linux kernel V4L2 diagnostics identified during development and testing on the host machine and Raspberry Pi target.

---

## Incident 1: Dual UVC Node Topology (External USB Webcam)

### Physical Device
- **Model**: External UVC-compliant USB Webcam.
- **Assigned Nodes**: `/dev/video2` and `/dev/video4`.

### Empirical Symptoms
- When attempting to access the camera by scanning sequential indices, attempting to read frames from `/dev/video4` produced kernel warnings or caused the OpenCV capture backend to block/timeout:
  ```text
  [ERROR] obsensor_uvc_stream_channel.cpp:158 getStreamChannelGroup Camera index out of range
  ```

### Technical Root Cause
- Modern UVC (USB Video Class) camera drivers in the Linux kernel register two distinct character device nodes:
  1. **Video Streaming Interface (`/dev/video2`)**: Implements `V4L2_CAP_VIDEO_CAPTURE` and supports uncompressed (YUYV) or compressed (MJPG) pixel payload frames.
  2. **Metadata Capture Interface (`/dev/video4`)**: Implements `V4L2_CAP_META_CAPTURE` (`V4L2_BUF_TYPE_META_CAPTURE`). This interface emits camera sensor metadata (timestamps, auto-exposure histograms, temperature), not image pixel data.
- Standard computer vision calls expecting pixel buffers fail or hang when attempting frame grabs from metadata nodes.

### Corrective Action & Mitigation
- **Node Filtering**: [`scripts/calibrate_camera.py`](../../scripts/calibrate_camera.py) and [`src/drivers/camera_driver.py`](../../src/drivers/camera_driver.py) verify that candidate nodes provide valid non-zero frame buffers and report whether each node is an active video stream or metadata.
- **Operational Binding**: Production and development testing for external camera streams strictly targets `/dev/video2`.

---

## Incident 2: Integrated Laptop Camera (Inert Frame Node)

### Physical Device
- **Model**: Integrated Laptop Webcam.
- **Assigned Node**: `/dev/video0`.

### Empirical Symptoms
- When opening `/dev/video0`, the physical hardware indicator LED activates, the device reports `640x480 @ 30 FPS`, but all captured frames contain a uniform, static neutral grey value that does not respond to physical illumination changes or lens obstruction.

### Technical Root Cause
- The integrated sensor connects through an internal MIPI/PCIe bridge or direct ISP (Image Signal Processor) bus rather than standard UVC.
- The kernel V4L2 driver exposes raw pixel profiles (e.g. `RAW8`, `Y10B`, or proprietary Bayer packing) that require user-space ISP software debayering (such as `libcamera` or `pipewire`).
- Standard OpenCV `cv2.VideoCapture(0, cv2.CAP_V4L2)` requests standard `V4L2_PIX_FMT_BGR24` or `V4L2_PIX_FMT_YUYV`, which the in-kernel bridge cannot synthesize without the software ISP pipeline running, resulting in neutral grey placeholder buffers.

### Corrective Action & Mitigation
- **Host Development Scope**: Documented as an environment-specific format limitation of the host laptop's internal ISP.
- **Operational Workflow**: Development and physical ground-truth testing proceed exclusively using the external USB webcam on `/dev/video2` and pre-recorded MP4 video files.

