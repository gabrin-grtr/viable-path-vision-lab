# User Manual: Viable Path Vision Monitor

## 1. Overview & Purpose

The **Viable Path Vision Monitor** ([`scripts/visual_monitor.py`](../../scripts/visual_monitor.py)) is an interactive graphical testing and monitoring dashboard. It enables engineers to inspect the live state of the perception pipeline in real time without requiring desktop display servers (X11/Wayland), making it fully compatible with headless Linux environments and `opencv-python-headless`.

The tool runs a lightweight HTTP server streaming a 4-quadrant composite MJPEG video to any standard web browser at `http://localhost:8080`.

<!-- IMAGE_PLACEHOLDER: Insert overall screenshot of the Viable Path Vision Monitor Web Dashboard here -->
<!-- Example: ![Viable Path Vision Monitor Web Dashboard](../assets/images/visual_monitor_dashboard.png) -->

---

## 2. The 4-Quadrant Visual Layout

The composite canvas ($640 \times 480$ pixels) divides the perception pipeline into four discrete stages:

<!-- IMAGE_PLACEHOLDER: Insert labeled diagram or screenshot of the 4-Quadrant Composite Canvas here -->
<!-- Example: ![4-Quadrant Composite Canvas](../assets/images/visual_monitor_quadrants.png) -->

```
+------------------------------------+------------------------------------+
|  1. Raw Luminance (160x120)        |  2. Binary Obstacle Mask (160x120) |
|     - Green: Safe Crest Row (40px) |     - Red: Detected 3D Relief      |
|     - Yellow: Strict Support ROI   |     - Black: Candidate Ground      |
+------------------------------------+------------------------------------+
|  3. Traversable Ground & Quad      |  4. Telemetry HUD & Metrics Readout|
|     - Green: Anchored Ground Mass  |     - Macro State Banner           |
|     - Yellow: Canonical Quad       |     - Metric Clearances & Gaps     |
|     - Cyan: Steer Gap Center Line  |     - 16-Sector Visualizer         |
+------------------------------------+------------------------------------+
```

### Quadrant 1: Raw Luminance (Top-Left)
- Displays the native $160 \times 120$ monochrome image captured by the camera.
- **Overlays**:
  - Horizontal green line at row $Y = 80$: Top boundary of the chassis safe crest region (lower 33% of the frame).
  - Yellow rectangle ($Y \in [80, 119]$, $X \in [20, 140]$): The strict support crest ROI used to compute `photometric_confidence`.

### Quadrant 2: Binary Obstacle Mask (Top-Right)
- Displays the adaptive morphological gradient output after $2 \times 2$ morphological opening.
- **Color Coding**:
  - Red pixels ($255$): 3D relief, physical obstacles, curbs, walls, or negative steps.
  - Black pixels ($0$): Flat candidate ground surface.

### Quadrant 3: Traversable Ground & Canonical Quadrilateral (Bottom-Left)
- Displays the result of connected components segmentation and track footprint anchoring.
- **Color Coding**:
  - Green mass: Contiguous traversable ground anchored to row $Y = 119$ within the chassis track footprint ($X \in [32, 128]$).
  - Yellow boundary: The 4-vertex Canonical Quadrilateral ($V_0 \rightarrow V_1 \rightarrow V_2 \rightarrow V_3 \rightarrow V_0$).
  - Labeled dots: $V_0$ (Blue, BL base), $V_1$ (Green, TL horizon), $V_2$ (Cyan, TR horizon), $V_3$ (Red, BR base).
  - Vertical cyan line: Detected navigable corridor gap center (`gap_center`), showing the steering target.

### Quadrant 4: Telemetry HUD & Metrics Readout (Bottom-Right)
- Renders numerical telemetry metrics synchronized with the 22-byte binary payload:
  - **Macro State Banner**: Color-coded banner displaying `FREE` (Green), `IRREGULAR_TERRAIN` (Yellow), `PROXIMITY_ALERT` (Orange), or `TOTAL_BLOCKAGE` (Red).
  - **Frame ID**: Rolling frame sequence counter (`#000`–`#255`).
  - **Gap Center**: Steering deviation in $[-127, +127]$.
  - **Gap Width**: Opening width in pixels.
  - **Clearance L/M/R**: Metric distance in centimeters along left ($X=26$), center ($X=80$), and right ($X=133$) columns.
  - **Photometric Conf**: Sensor health index in $[0, 255]$.
  - **16-Sector Mask Visualizer**: 16 rectangular boxes representing angular sectors (Green = clear, Red = blocked).

---

## 3. Command-Line Usage & Flags

### Running with a Live Camera
```bash
./venv/bin/python3 scripts/visual_monitor.py --device 2 --port 8080
```

### Running with a Pre-Recorded Test Video
```bash
./venv/bin/python3 scripts/visual_monitor.py --video data/test_run.mp4 --port 8080
```

### CLI Flag Reference

| Flag | Type | Default | Description |
|:---|:---:|:---:|:---|
| `--device` | `int` | `0` | Camera device index (e.g. `0`, `2`). |
| `--video` | `str` | `None` | Path to a pre-recorded `.mp4` or `.avi` video file. Overrides `--device`. |
| `--port` | `int` | `8080` | HTTP port for the web monitoring dashboard. |
| `--config` | `str` | `config/config.json` | Path to master configuration file. |

---

## 4. Verification Workflow

1. Start the tool:
   ```bash
   ./venv/bin/python3 scripts/visual_monitor.py --device 2 --port 8080
   ```
2. Open your browser and navigate to `http://localhost:8080`.
3. Confirm that the video stream displays smoothly at 15 FPS.
4. Verify that:
   - Placing an obstacle in front of the vehicle triggers a red patch in Quadrant 2 and narrows the green ground in Quadrant 3.
   - The Canonical Quadrilateral maintains its trapezoidal or triangular form without "bowtie" twisting.
   - The Telemetry HUD updates state and clearance numbers in real time.
5. Press `Ctrl+C` in the terminal to cleanly terminate the server.

