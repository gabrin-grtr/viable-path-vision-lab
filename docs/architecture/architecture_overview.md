# Architecture Overview: Biologically-Inspired Classical Vision Subsystem

## 1. High-Level Conceptual Model

### The Philosophy of Biological Sufficiency
Biological organisms do not construct dense, millimeter-accurate 3D point clouds or maintain compute-heavy volumetric occupancy grids to navigate their environments. Insects and terrestrial animals perceive navigable passages (*corridors*) by exploiting:
- **Photometric continuity** of the ground plane.
- **Morphological contrast** between the flat support surface and protruding physical relief.
- **Directional optical flow** and boundary horizons.

Guided by this biomimetic principle, the **Viable Path Vision Subsystem** categorically rejects:
- **Active LiDAR / ToF sensors**: Eliminating multi-watt power draw, mechanical fragility, sensor blind spots under direct sunlight, and costly compute requirements.
- **Stereo depth cameras**: Avoiding dense block-matching disparities that fail on untextured surfaces and require high memory bandwidth.
- **Deep Learning / Neural Networks (PyTorch, TensorFlow, TensorRT)**: Eliminating non-deterministic inference latency, GPU/NPU dependencies, thermal throttling on embedded SoCs, and "black box" failure modes.

Instead, the subsystem operates as a **deterministic optical transducer**: converting a raw monochrome photon stream into a compact, low-dimensional topological state vector using classical Digital Image Processing (DIP) and analytical geometry.

```mermaid
flowchart TB
    subgraph Optical Sensing
        CAM[Monochrome Sensor<br/>160x120 @ 15 FPS] --> RAW[Raw Luminance Buffer]
    end

    subgraph Perception Engine
        RAW --> LUT[1D Gamma LUT<br/>&gamma; = 0.65]
        LUT --> BLUR[3x3 Box Blur]
        BLUR --> GRAD[Morphological Gradient<br/>Dilation - Erosion]
        GRAD --> THRESH[Dynamic Adaptive<br/>Thresholding]
        THRESH --> OPEN[2x2 Morphological Opening]
        OPEN --> MASK[Admissible Ground Mask]
        MASK --> CC[Connected Components<br/>Track-Anchored Filter]
        CC --> TOPO[Geometry & Corridor Extraction]
    end

    subgraph Deterministic Link
        TOPO --> SER[Protocol Serializer<br/>22-byte C-Struct]
        SER --> UART[UART Transceiver<br/>115200 baud]
    end

    UART --> ESP[ESP32-S3 Governor<br/>Kinematic Kalman Filter]
```

---

## 2. Component Pipeline Architecture

The perception pipeline executes sequentially across five decoupled, strictly typed engines:

```mermaid
sequenceDiagram
    autonumber
    participant CameraDriver
    participant StaticBufferPool
    participant SpatialMorphology
    participant GeometryExtractor
    participant ProtocolSerializer
    participant UartTransceiver

    CameraDriver->>StaticBufferPool: read_frame(raw_luma_frame)
    SpatialMorphology->>StaticBufferPool: process(raw_luma, blurred, gradient, binary_mask)
    SpatialMorphology->>SpatialMorphology: calculate_photometric_confidence()
    GeometryExtractor->>StaticBufferPool: extract(binary_mask, traversable_ground, labels)
    GeometryExtractor-->>ProtocolSerializer: TopologicalFrame
    ProtocolSerializer->>ProtocolSerializer: serialize(frame, frame_id) -> 22 bytes
    ProtocolSerializer->>UartTransceiver: send(payload)
```

### 1. CameraDriver (`src/drivers/camera_driver.py`)
- Interfaces with the Linux Video4Linux2 (`V4L2`) subsystem via `cv2.VideoCapture`.
- Locks optical settings to disable autonomous camera drift:
  - `AUTOFOCUS = 0` (Manual focus locked to ground hyperfocal distance).
  - `AUTO_WHITE_BALANCE = 0`.
  - `AUTO_EXPOSURE = 1` (Manual shutter speed).
- Ingests raw frames at $160 \times 120$ resolution directly into a pre-allocated single-channel grayscale buffer.

### 2. SpatialMorphology (`src/pipeline/spatial_morphology.py`)
Extracts 3D relief discontinuities while rejecting flat surface texture:
1. **1D Gamma Correction LUT**: Precomputed 256-element lookup table ($\gamma \approx 0.65$) expands underexposed shadow midtones without clipping highlights.
2. **Spatial Box Blur ($3 \times 3$)**: Suppresses high-frequency sensor thermal noise.
3. **Morphological Gradient**: Computes dilation minus erosion ($I \oplus K - I \ominus K$) with a $3 \times 3$ structuring element to isolate relief edges independently of surface albedo.
4. **Boot-Time Dynamic Calibration**: Accumulates mean and variance across the immediate chassis support region (lower $33\%$ of the frame) over the first 15–30 frames to establish an adaptive threshold:
   $$\text{Threshold} = \mu_{\text{grad}} + k \cdot \sigma_{\text{grad}}$$
5. **Isotropic Noise Suppression (Morphological Opening $2 \times 2$)**: Dissolves porous asphalt micro-textures and tile joint lines from the candidate traversable mask.
6. **Photometric Stability Index (`photometric_confidence`)**: Analyzes histogram dynamic range health on the support crest ($Y \in [80, 120]$, $X \in [20, 140]$), penalizing highlight saturation ($> 250$) and shadow crush ($< 10$).

### 3. GeometryExtractor (`src/pipeline/geometry_extractor.py`)
Performs topological segmentation and dimensional reduction:
1. **Inversion & Connected Components**: Generates candidate ground mass and analyzes 8-way connectivity with `cv2.connectedComponentsWithStats`.
2. **Chassis Track Footprint Anchoring**: Strictly enforces that any valid traversable ground must connect to row $Y = 119$ within the central $60\%$ track width ($X \in [32, 128]$). Floating islands (skies, walls, isolated plateaus) are discarded.
3. **Inverse Perspective Mapping (IPM) Clearances**: Converts pixel boundaries along left, middle, and right columns into physical metric distances ($\text{cm}$) using a precomputed optical lookup table.
4. **Navigable Corridor Gap**: Locates the widest continuous traversable horizontal opening, extracting `gap_center` (horizontal steering error $\in [-127, 127]$) and `gap_width` (opening span).
5. **16-Sector Radial Mask**: Discretizes the forward field-of-view into 16 angular bins encoded as a 16-bit bitmask (`1` = clear, `0` = blocked).
6. **Canonical Quadrilateral (`polyline[4]`)**: Fits a geometrically stable, non-self-intersecting 4-vertex polygon ($V_0 \rightarrow V_1 \rightarrow V_2 \rightarrow V_3$) anchored to the chassis base ($Y = 119$) with anti-bowtie constraints ($X_{V1} \le X_{V2}$).

### 4. ProtocolSerializer (`src/pipeline/protocol_serializer.py`)
- Flattens the topological metrics into a deterministic 22-byte little-endian C-compatible binary structure.
- Computes CRC-16-CCITT (polynomial `0x1021`, initial `0xFFFF`) across the 20 header bytes.

### 5. UartTransceiver (`src/drivers/uart_transceiver.py`)
- Emits the 22-byte binary frames over high-speed hardware UART (`/dev/ttyAMA0` or USB-UART, 115200 baud) directly to the ESP32-S3 microcontroller.

---

## 3. Design Patterns & System Lifecycle

### Zero-Copy Memory Paradigm
To guarantee deterministic execution on constrained embedded hardware (Raspberry Pi 4 / Raspberry Pi 5 / Zero 2W) without garbage collection pauses:
- **`StaticBufferPool`**: All intermediate image arrays (`raw_luma_frame`, `blurred_frame`, `morphological_gradient_frame`, `binary_obstacle_mask`, `traversable_ground_mask`, `labels_buffer`) are allocated **once** at boot time.
- All OpenCV processing functions use `dst=` in-place operations.
- **Zero dynamic memory allocations** occur inside the active 15 FPS processing loop.

### Single-Threaded CPU Confinement
- The core vision pipeline runs synchronously on a dedicated single CPU core.
- Bounded execution time:
  - Acquisition: $\sim 2\text{ ms}$
  - Morphology: $\sim 6\text{ ms}$
  - Connected Components & Geometry: $\sim 5\text{ ms}$
  - Serialization & UART: $< 1\text{ ms}$
  - **Total Frame Budget**: $\sim 14\text{ ms}$ out of the $66.6\text{ ms}$ budget at 15 FPS ($< 25\%$ core utilization).

### Deterministic Lifecycle & Graceful Shutdown
- Signal handlers for `SIGINT` (Ctrl+C) and `SIGTERM` trap termination requests cleanly.
- The pipeline exits the processing loop, flushes UART buffers, releases the V4L2 device node, and closes open threads without leaving camera locks or orphaned file descriptors.

