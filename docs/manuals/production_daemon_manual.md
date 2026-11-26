# User Manual: Headless Production Daemon (`src/main.py`)

## 1. Overview & Purpose

The **Headless Production Daemon** ([`src/main.py`](../../src/main.py)) is the primary production entry point for the embedded Vision Subsystem. It executes continuously in the background on the Raspberry Pi 4/5, capturing video at 15 FPS, processing the full classical perception pipeline, and streaming 22-byte binary telemetry packets over hardware UART to the ESP32-S3 microcontroller.

---

## 2. Command-Line Usage & Flags

```bash
./venv/bin/python3 src/main.py [OPTIONS]
```

### CLI Flag Reference

| Flag | Type | Default | Description |
|:---|:---:|:---:|:---|
| `--mode` | `str` | `live` | Operation mode: `live` (V4L2 camera), `video` (pre-recorded video file), or `mock` (synthetic test frames). |
| `--source` | `str` | `0` | Camera device index (e.g. `0`, `2`) or filesystem path to an `.mp4`/`.avi` file in `video` mode. |
| `--config` | `str` | `config/config.json` | Path to the master JSON configuration file. |
| `--calibration` | `str` | `config/camera_calibration.json` | Path to calibrated optical parameters file. |
| `--log-level` | `str` | `INFO` | Console logging verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

### Execution Examples

```bash
# 1. Standard Production Mode (External USB Camera /dev/video2)
./venv/bin/python3 src/main.py --mode live --source 2

# 2. Field Diagnostic Mode (Verbose DEBUG logging)
./venv/bin/python3 src/main.py --mode live --source 2 --log-level DEBUG

# 3. Offline Verification on Pre-Recorded Video
./venv/bin/python3 src/main.py --mode video --source data/test_run.mp4 --log-level INFO

# 4. Simulation Mode (Synthetic Mock Camera)
./venv/bin/python3 src/main.py --mode mock
```

---

## 3. Sample Execution Logs

### A. Boot & Calibration Phase (`--log-level INFO`)
```text
2026-09-21 02:05:10,102 [INFO] src.core.types: Loading configuration from: config/config.json
2026-09-21 02:05:10,105 [INFO] src.pipeline.spatial_morphology: SpatialMorphology initialized: Safe crest rows [80 to 119], Gamma=0.65, Opening=2x2
2026-09-21 02:05:10,106 [INFO] src.pipeline.geometry_extractor: GeometryExtractor initialized: 160x120, 16 sectors (10 px/sector)
2026-09-21 02:05:10,110 [INFO] src.drivers.camera_driver: Opening V4L2 device index 2 (160x120 @ 15 FPS)
2026-09-21 02:05:10,112 [INFO] src.drivers.camera_driver: Loaded optical calibration: Exposure=150, Gain=32, Gamma=0.65
2026-09-21 02:05:10,115 [INFO] src.drivers.uart_transceiver: Opened serial interface /dev/ttyAMA0 @ 115200 baud
2026-09-21 02:05:10,116 [INFO] src.main: Starting deterministic perception loop at 15 FPS...
2026-09-21 02:05:12,120 [INFO] src.pipeline.spatial_morphology: Boot calibration complete: Dynamic threshold=32, Floor Luma Mean=126.4, Baseline Std=4.12
```

### B. Steady-State Telemetry Phase (`--log-level DEBUG`)
```text
2026-09-21 02:05:12,186 [DEBUG] src.main: Frame #000 | State=FREE | GapCenter=+002 | GapWidth=112 | Clearances(L/M/R)=145/150/148 | PhotoConf=255
2026-09-21 02:05:12,252 [DEBUG] src.main: Frame #001 | State=FREE | GapCenter=+001 | GapWidth=110 | Clearances(L/M/R)=144/150/147 | PhotoConf=255
2026-09-21 02:05:12,318 [DEBUG] src.main: Frame #002 | State=PROXIMITY_ALERT | GapCenter=-024 | GapWidth=065 | Clearances(L/M/R)=052/058/110 | PhotoConf=252
2026-09-21 02:05:12,384 [DEBUG] src.main: Frame #003 | State=PROXIMITY_ALERT | GapCenter=-026 | GapWidth=060 | Clearances(L/M/R)=048/055/108 | PhotoConf=250
```

---

## 4. Automatic Systemd Service Deployment

To configure the daemon to start automatically upon Raspberry Pi boot:

1. Create the systemd service unit file `/etc/systemd/system/viable-path-vision.service`:
   ```ini
   [Unit]
   Description=Viable Path Vision Subsystem Production Daemon
   After=multi-user.target

   [Service]
   Type=simple
   User=gartur
   WorkingDirectory=<PATH_TO_AV_MODULE>
   ExecStart=<PATH_TO_AV_MODULE>/venv/bin/python3 src/main.py --mode live --source 2
   Restart=always
   RestartSec=2
   KillSignal=SIGTERM
   TimeoutStopSec=5

   [Install]
   WantedBy=multi-user.target
   ```

2. Enable and start the service:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable viable-path-vision.service
   sudo systemctl start viable-path-vision.service
   ```

3. Monitor service logs:
   ```bash
   journalctl -u viable-path-vision.service -f
   ```

