# Module Interfaces & Code Specifications

This document defines the public APIs, protocols, data types, and operational pre/post-conditions for the core engines in `src/`.

---

## 1. Core Data Structures (`src.core.types`)

### `TopologicalFrame`
An immutable dataclass encapsulating the extracted topological perception of a single video frame:

```python
@dataclass(frozen=True)
class TopologicalFrame:
    macro_state: MacroState
    gap_center: int
    gap_width: int
    min_clearance: int
    clearance_left: int
    clearance_mid: int
    clearance_rgt: int
    photometric_confidence: int
    sector_mask: int
    polyline: Tuple[PolylineVertex, ...]
```

### `PolylineVertex`
A discrete 2D coordinate in frame pixel space ($X \in [0, 159]$, $Y \in [0, 119]$):

```python
@dataclass(frozen=True)
class PolylineVertex:
    x: int
    y: int
```

### `CalibrationProfile`
Sensor baseline statistics gathered during the boot calibration window:

```python
@dataclass(frozen=True)
class CalibrationProfile:
    is_calibrated: bool
    floor_mean_luminance: float
    floor_variance: float
    floor_standard_deviation: float
    dynamic_threshold: int
```

### `StaticBufferPool`
Zero-copy pre-allocated array memory pool for high-throughput frame processing:

```python
class StaticBufferPool:
    def __init__(self, width: int, height: int) -> None: ...
```
- **Members**:
  - `raw_luma_frame`: `np.ndarray` shape `(height, width)`, `uint8`.
  - `blurred_frame`: `np.ndarray` shape `(height, width)`, `uint8`.
  - `morphological_gradient_frame`: `np.ndarray` shape `(height, width)`, `uint8`.
  - `binary_obstacle_mask`: `np.ndarray` shape `(height, width)`, `uint8`.
  - `traversable_ground_mask`: `np.ndarray` shape `(height, width)`, `uint8`.
  - `labels_buffer`: `np.ndarray` shape `(height, width)`, `int32`.

---

## 2. Component Protocols & Concrete Implementations

### A. Camera Stream (`src.core.interfaces.CameraStreamProtocol`)

```python
@runtime_checkable
class CameraStreamProtocol(Protocol):
    def read_frame(self, target_buffer: np.ndarray) -> bool: ...
    def release(self) -> None: ...
```

#### Concrete Class: `CameraDriver` (`src.drivers.camera_driver`)
```python
class CameraDriver(CameraStreamProtocol):
    def __init__(
        self,
        camera_config: CameraConfiguration,
        calibration_path: Optional[Path] = None,
    ) -> None: ...
    def read_frame(self, target_buffer: np.ndarray) -> bool: ...
    def release(self) -> None: ...
```
- **Constructor Parameters**:
  - `camera_config`: Immutable configuration with device index, resolution ($160 \times 120$), and target FPS ($15$).
  - `calibration_path`: Optional path to `config/camera_calibration.json` containing calibrated exposure, gain, and gamma parameters.
- **`read_frame(target_buffer)`**:
  - **Pre-conditions**: `target_buffer` is a pre-allocated `uint8` 2D array of shape `(120, 160)`.
  - **Post-conditions**: Fills `target_buffer` in-place with monochrome luminance pixels. Returns `True` on success; returns `False` if the camera disconnects or drops a frame.
- **`release()`**:
  - **Post-conditions**: Closes the V4L2 device handle and frees kernel video buffers.

---

### B. Spatial Morphology (`src.core.interfaces.MorphologyProcessorProtocol`)

```python
@runtime_checkable
class MorphologyProcessorProtocol(Protocol):
    def process(
        self,
        raw_luma_frame: np.ndarray,
        blurred_buffer: np.ndarray,
        gradient_buffer: np.ndarray,
        binary_mask_buffer: np.ndarray,
    ) -> None: ...
    def calculate_photometric_confidence(self, raw_luma_frame: np.ndarray) -> int: ...
```

#### Concrete Class: `SpatialMorphology` (`src.pipeline.spatial_morphology`)
```python
class SpatialMorphology(MorphologyProcessorProtocol):
    def __init__(
        self,
        configuration: PipelineConfiguration,
        height: int,
        width: int,
    ) -> None: ...
    def process(
        self,
        raw_luma_frame: np.ndarray,
        blurred_buffer: np.ndarray,
        gradient_buffer: np.ndarray,
        binary_mask_buffer: np.ndarray,
    ) -> None: ...
    def calculate_photometric_confidence(self, raw_luma_frame: np.ndarray) -> int: ...
    def set_gamma(self, gamma: float) -> None: ...
    @property
    def is_calibrated(self) -> bool: ...
    @property
    def calibration_profile(self) -> CalibrationProfile: ...
    @property
    def gamma(self) -> float: ...
```
- **Constructor Parameters**:
  - `configuration`: Immutable pipeline configuration parameters.
  - `height`, `width`: Native frame dimensions ($120, 160$).
- **`process()`**:
  - **Pre-conditions**: All four buffers are pre-allocated `uint8` arrays of shape `(120, 160)`.
  - **Post-conditions**:
    - `raw_luma_frame` is mapped through the 1D Gamma LUT into `blurred_buffer`.
    - `blurred_buffer` is filtered via $3 \times 3$ Box Blur.
    - `gradient_buffer` receives morphological gradient ($I \oplus K - I \ominus K$).
    - `binary_mask_buffer` is binarized and cleaned via $2 \times 2$ morphological opening ($0$ = candidate ground, $255$ = 3D obstacle).
- **`calculate_photometric_confidence(raw_luma_frame)`**:
  - **Pre-conditions**: `raw_luma_frame` contains 8-bit luminance data.
  - **Post-conditions**: Returns an integer $\in [0, 255]$ measuring dynamic range health in the support crest ($Y \in [80, 120]$, $X \in [20, 140]$).
- **`set_gamma(gamma)`**:
  - **Pre-conditions**: `gamma` is a positive float (typically $0.30$ to $1.50$).
  - **Post-conditions**: Recomputes the 256-element Gamma LUT in-place.

---

### C. Geometry Extractor (`src.core.interfaces.GeometryExtractorProtocol`)

```python
@runtime_checkable
class GeometryExtractorProtocol(Protocol):
    def extract(
        self,
        binary_obstacle_mask: np.ndarray,
        traversable_ground_mask: np.ndarray,
        labels_buffer: np.ndarray,
        calibration_profile: CalibrationProfile,
        photometric_confidence: Optional[int] = None,
    ) -> TopologicalFrame: ...
```

#### Concrete Class: `GeometryExtractor` (`src.pipeline.geometry_extractor`)
```python
class GeometryExtractor(GeometryExtractorProtocol):
    def __init__(
        self,
        configuration: PipelineConfiguration,
        ipm_lut_centimeters: Sequence[float],
        height: int,
        width: int,
    ) -> None: ...
    def extract(
        self,
        binary_obstacle_mask: np.ndarray,
        traversable_ground_mask: np.ndarray,
        labels_buffer: np.ndarray,
        calibration_profile: CalibrationProfile,
        photometric_confidence: Optional[int] = None,
    ) -> TopologicalFrame: ...
```
- **Constructor Parameters**:
  - `configuration`: Pipeline configuration with sector count (16), safe crest fraction, track width fraction (0.6).
  - `ipm_lut_centimeters`: Sequence of 120 metric distance values mapping each row $Y \in [0, 119]$ to ground distance in cm.
- **`extract()`**:
  - **Pre-conditions**: `binary_obstacle_mask` is binarized; `traversable_ground_mask` is pre-allocated `uint8`; `labels_buffer` is pre-allocated `int32`.
  - **Post-conditions**:
    - Isolates the connected component intersecting row $Y = 119$ within the central 60% track footprint ($X \in [32, 128]$).
    - Writes the anchored ground mask to `traversable_ground_mask`.
    - Returns a fully populated `TopologicalFrame`. If no ground is anchored to the chassis, returns an emergency frame with `macro_state = TOTAL_BLOCKAGE`.

---

### D. Protocol Serializer (`src.core.interfaces.SerializerProtocol`)

```python
@runtime_checkable
class SerializerProtocol(Protocol):
    def serialize(self, frame: TopologicalFrame, frame_id: int) -> bytes: ...
```

#### Concrete Class: `ProtocolSerializer` (`src.pipeline.protocol_serializer`)
```python
class ProtocolSerializer(SerializerProtocol):
    def __init__(self) -> None: ...
    def serialize(self, frame: TopologicalFrame, frame_id: int) -> bytes: ...
```
- **`serialize()`**:
  - **Pre-conditions**: `frame` is a valid `TopologicalFrame`; `frame_id` is an integer $\in [0, 255]$.
  - **Post-conditions**: Returns exactly 22 bytes containing the serialized packet and a valid CRC-16-CCITT across bytes 0–19.

---

### E. UART Transceiver (`src.core.interfaces.TransceiverProtocol`)

```python
@runtime_checkable
class TransceiverProtocol(Protocol):
    def send(self, payload: bytes) -> None: ...
    def close(self) -> None: ...
```

#### Concrete Class: `UartTransceiver` (`src.drivers.uart_transceiver`)
```python
class UartTransceiver(TransceiverProtocol):
    def __init__(self, serial_config: SerialConfiguration) -> None: ...
    def send(self, payload: bytes) -> None: ...
    def close(self) -> None: ...
```
- **Constructor Parameters**:
  - `serial_config`: Serial configuration specifying port (e.g. `/dev/ttyAMA0`), baud rate (115200), and timeout.
- **`send()`**:
  - **Pre-conditions**: `payload` is a 22-byte sequence.
  - **Post-conditions**: Emits the payload over the serial port. Catches and logs serial exceptions without raising or interrupting the vision loop.

