# Viable Path Vision Lab

Python and OpenCV visual perception module for detecting traversable ground ahead of an embedded camera in real time. Provides a lightweight, interpretable, and low-latency alternative to heavier vision pipelines.

**Tags:** `computer-vision`, `opencv`, `viable-path`, `robotics`, `embedded-linux`, `adaptive-exposure`, `morphology`, `python`

## How It Works

1. **Video capture (`src/drivers/camera_driver.py`):** Detects V4L2 USB cameras, filters out internal decoder nodes, and configures `MJPG` with minimal buffering.
2. **Dynamic adjustment (`DynamicExposurePreProcessor`):** Regulates exposure, gain, and local contrast (CLAHE) to adapt to indoor and outdoor lighting changes.
3. **Spatial segmentation (`src/pipeline/spatial_morphology.py`):** Isolates free ground regions via morphological operations and computes the center and clearance of the viable corridor.
4. **Calibration and inspection (`scripts/`):** Includes interactive utilities to tune thresholds and inspect live processing.

## Specifications

* Version: `0.1.0`
* Language: Python 3.10 or higher
* Core dependencies: `numpy`, `opencv-python-headless`, `pyserial`, `pytest`

## Directory Structure

* `src/drivers/`: camera capture and dynamic exposure preprocessing.
* `src/pipeline/`: morphological segmentation and calibration loading.
* `config/`: JSON calibration profiles.
* `scripts/`: interactive calibration and visual monitoring tools.
* `tests/`: unit test suite with `pytest`.
* `docs/`: technical reference manuals.

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q
```

Interactive calibration with a connected camera:

```bash
python3 scripts/calibrate_camera.py --device 0
```

## License and Contact

Distributed under the Apache-2.0 license (see `LICENSE`).

* Author: Gabriel Rincon (Gartur)
* Email: `gabrin.grtr@gmail.com`
* GitHub: https://github.com/gabrin-grtr
