# User Manual: Camera Calibration Tool - Viable Path Vision Lab

## 1. Overview & Purpose

The **Camera Calibration Tool - Viable Path Vision Lab** ([`scripts/calibrate_camera.py`](../../scripts/calibrate_camera.py)) provides an interactive tuning environment for optical camera parameters, photometric expansion, and morphological thresholding.

### Key Capabilities
- **Device Scanning**: Automatically identifies active V4L2 video stream nodes versus metadata nodes.
- **Optical Lock Tuning**: Adjusts exposure, gain, brightness, and contrast while locking auto-focus and auto-white-balance.
- **Gamma LUT Calibration**: Interactively tunes the 1D Gamma correction parameter ($\gamma \in [0.30, 1.50]$) to eliminate "black crush" in low-reflectance terrain.
- **Dual-Panel Live Feedback**: Real-time comparison between raw luminance and the resulting binary mask with canonical quadrilateral overlay.
- **Configuration Persistence**: Saves calibrated parameters directly to [`config/camera_calibration.json`](../../config/camera_calibration.json), which is automatically loaded by [`CameraDriver`](../../src/drivers/camera_driver.py) at startup.

<!-- IMAGE_PLACEHOLDER: Insert screenshot of the Camera Calibration Tool Web Dashboard here -->
<!-- Example: ![Camera Calibration Tool Web Dashboard](../assets/images/camera_calibration_dashboard.png) -->

---

## 2. Interactive Controls & Parameter Tuning

<!-- IMAGE_PLACEHOLDER: Insert labeled screenshot of the Calibration Slider Controls Panel here -->
<!-- Example: ![Calibration Sliders Panel](../assets/images/camera_calibration_controls.png) -->

| Parameter | UI Control | Range | Default | Functional Description |
|:---|:---:|:---:|:---:|:---|
| **Device Index** | Slider | `0` – `4` | `0` | Active V4L2 device node index. Changes the input camera on the fly. |
| **Exposure (Absolute)** | Slider | `1` – `1000` | `150` | Manual shutter exposure time. Higher values brighten the frame but increase motion blur. |
| **Gain** | Slider | `0` – `255` | `32` | Electronic sensor gain / amplification. |
| **Brightness** | Slider | `0` – `255` | `128` | Baseline digital luminance level. |
| **Contrast** | Slider | `0` – `255` | `128` | Dynamic range contrast scaling. |
| **Threshold Offset** | Slider | `-50` – `+50` | `0` | Offset added to the dynamic gradient threshold. Positive values suppress false obstacles; negative values increase sensitivity. |
| **Gamma (Photometric LUT)** | Slider | `0.30` – `1.50` | `0.65` | Exponent for 1D Gamma LUT: $I_{\text{out}} = 255 \cdot (I_{\text{in}}/255)^\gamma$. $\gamma < 1.0$ lifts shadow midtones while keeping highlights stable. |

---

## 3. Command-Line Usage & Execution Modes

The tool automatically launches in **Web Dashboard mode** when running in headless environments, and can also run in native **OpenCV GUI mode** if an X11/Wayland display server is detected.

### Starting the Web Dashboard (Recommended)
```bash
./venv/bin/python3 scripts/calibrate_camera.py --device 2 --web --port 8081
```

### Starting the Native OpenCV GUI
```bash
./venv/bin/python3 scripts/calibrate_camera.py --device 2
```

### CLI Flag Reference

| Flag | Type | Default | Description |
|:---|:---:|:---:|:---|
| `--device` | `int` | `0` | Initial V4L2 device index to scan and open. |
| `--config` | `str` | `config/config.json` | Master configuration file path. |
| `--web` | `flag` | `False` | Force web dashboard mode (auto-selected if headless). |
| `--port` | `int` | `8081` | HTTP port for the calibration web dashboard. |

---

## 4. Step-by-Step Calibration Methodology

1. **Launch the Calibration Tool**:
   ```bash
   ./venv/bin/python3 scripts/calibrate_camera.py --device 2 --web --port 8081
   ```
2. **Open the Web Dashboard**: Navigate to `http://localhost:8081` in your browser.
3. **Tune Exposure & Gain**:
   - Adjust `Exposure` and `Gain` until the ground surface in Panel 1 (left) is clearly visible without blooming.
   - Verify that the yellow ROI rectangle in Panel 1 does not display saturated white pixels ($I > 250$) or crushed black pixels ($I < 10$).
4. **Tune Gamma**:
   - Set `Gamma` to approximately `0.65`. Observe how shadow textures brighten in Panel 1 without blowing out highlights.
5. **Tune Threshold Offset**:
   - Place a test obstacle (e.g. a brick or step) on the ground.
   - Adjust `Threshold Offset` until the flat ground in Panel 2 (right) appears solid green (traversable) and the test obstacle appears solid red (blocked).
6. **Save Calibration**:
   - Click **"Save Calibration (config/camera_calibration.json)"** in the web interface, or press `S` if using the native OpenCV window.
   - The tool serializes the parameters to `config/camera_calibration.json`:
     ```json
     {
       "device_index": 2,
       "exposure_absolute": 150,
       "auto_exposure": false,
       "gain": 32,
       "brightness": 128,
       "contrast": 128,
       "threshold_offset": 0,
       "gamma": 0.65,
       "calibrated_timestamp": "2026-09-21T02:15:00.000000"
     }
     ```
7. **Verify in Production**: Launch `src/main.py` or `scripts/visual_monitor.py`. Both tools automatically load this file at boot.

