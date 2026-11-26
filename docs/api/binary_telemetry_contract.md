# Binary Telemetry Contract (22-Byte Deterministic Payload)

The Vision Subsystem transmits a deterministic, fixed-size 22-byte binary packet over hardware UART to the ESP32-S3 microcontroller at 15 FPS.

> [!IMPORTANT]
> **Referential Implementation Notice**:
> The proposed ESP32-S3 integration architecture, kinematic Kalman filter formulations, suggested threshold values, and cross-veto logic described in this document are **strictly referential and non-binding**. They serve as an architectural design guide and proof-of-concept for downstream firmware developers.
>
> The **22-byte binary telemetry contract (offsets `0x00` through `0x15`) is the ONLY fixed, immutable specification**. Developers wishing to explore the deeper algorithmic mechanisms, data types, and internal pipeline states are encouraged to inspect the internal codebase and module interfaces.

---

## 1. Packet Memory Layout

The binary packet is serialized using the little-endian C-compatible struct format string `<BBBbBBBBBBH8BH`:

| Offset (Hex) | Offset (Dec) | Field Name | C Data Type | Struct Code | Valid Range | Physical / Geometric Meaning |
|:---:|:---:|:---|:---|:---:|:---|:---|
| `0x00` | 0 | `sync_byte` | `uint8_t` | `B` | `0xAA` (170) | Frame delimiter and packet synchronization byte. |
| `0x01` | 1 | `frame_id` | `uint8_t` | `B` | `0` to `255` | Rolling frame counter for packet drop and latency detection. |
| `0x02` | 2 | `macro_state` | `uint8_t` | `B` | `0` to `3` | Discrete topological safety state enum. |
| `0x03` | 3 | `gap_center` | `int8_t` | `b` | `-127` to `+127` | Horizontal corridor heading error from optical center. |
| `0x04` | 4 | `gap_width` | `uint8_t` | `B` | `0` to `255` px | Navigable corridor opening width in image pixels. |
| `0x05` | 5 | `min_clearance` | `uint8_t` | `B` | `0` to `255` cm | Minimum forward obstacle distance across all columns. |
| `0x06` | 6 | `clearance_left` | `uint8_t` | `B` | `0` to `255` cm | Metric obstacle distance along left sample column ($X \approx 26$). |
| `0x07` | 7 | `clearance_mid` | `uint8_t` | `B` | `0` to `255` cm | Metric obstacle distance along central column ($X = 80$). |
| `0x08` | 8 | `clearance_rgt` | `uint8_t` | `B` | `0` to `255` cm | Metric obstacle distance along right sample column ($X \approx 133$). |
| `0x09` | 9 | `photometric_confidence` | `uint8_t` | `B` | `0` to `255` | Sensor dynamic range health index in support crest ($Y \in [80, 120]$). |
| `0x0A` | 10–11 | `sector_mask` | `uint16_t` | `H` | `0x0000` to `0xFFFF` | 16-Sector radial obstacle bitmask (`1`=clear, `0`=blocked). |
| `0x0C` | 12 | `v0_x` | `uint8_t` | `B` | `0` to `159` | Canonical Quad Vertex 0 (Bottom-Left Base X). |
| `0x0D` | 13 | `v0_y` | `uint8_t` | `B` | `119` | Canonical Quad Vertex 0 (Bottom-Left Base Y = 119). |
| `0x0E` | 14 | `v1_x` | `uint8_t` | `B` | `0` to `159` | Canonical Quad Vertex 1 (Top-Left Horizon X). |
| `0x0F` | 15 | `v1_y` | `uint8_t` | `B` | `0` to `119` | Canonical Quad Vertex 1 (Top-Left Horizon Y). |
| `0x10` | 16 | `v2_x` | `uint8_t` | `B` | `0` to `159` | Canonical Quad Vertex 2 (Top-Right Horizon X). |
| `0x11` | 17 | `v2_y` | `uint8_t` | `B` | `0` to `119` | Canonical Quad Vertex 2 (Top-Right Horizon Y). |
| `0x12` | 18 | `v3_x` | `uint8_t` | `B` | `0` to `159` | Canonical Quad Vertex 3 (Bottom-Right Base X). |
| `0x13` | 19 | `v3_y` | `uint8_t` | `B` | `119` | Canonical Quad Vertex 3 (Bottom-Right Base Y = 119). |
| `0x14` | 20–21 | `crc16` | `uint16_t` | `H` | `0x0000` to `0xFFFF` | CRC-16-CCITT across bytes 0–19 (poly `0x1021`, init `0xFFFF`). |

**Total Payload Size**: Strictly 22 bytes (`EXPECTED_PAYLOAD_SIZE_BYTES = 22`).

---

## 2. Macro State Enumeration (`macro_state`)

```c
typedef enum {
    MACRO_STATE_FREE              = 0,  // Clear corridor; nominal forward navigation
    MACRO_STATE_IRREGULAR_TERRAIN = 1,  // Low photometric confidence (< 80) or rough relief
    MACRO_STATE_PROXIMITY_ALERT   = 2,  // Obstacle ahead within 60 cm or corridor < 40 px
    MACRO_STATE_TOTAL_BLOCKAGE    = 3   // No ground anchored to chassis or clearance < 25 cm
} MacroState_t;
```

---

## 3. ESP32-S3 Integration Architecture (Referential Guide)

The following block diagram and control formulations illustrate a recommended, non-binding integration pattern on the ESP32-S3 microcontroller:

```mermaid
flowchart TD
    UART[UART RX Buffer<br/>22 bytes] --> CRC{Validate<br/>CRC-16-CCITT}
    CRC -- Invalid --> DROP[Drop Frame<br/>Increment Loss Counter]
    CRC -- Valid --> PARSE[Extract Metrics]

    PARSE --> KALMAN[Referential Kinematic Kalman Filter<br/>Noise Covariance R modulated by PhotoConf]
    PARSE --> VETO{Ultrasonic Cross-Veto<br/>US_dist < 30 cm OR<br/>PhotoConf < 80}

    VETO -- Triggered --> STOP[Emergency Brake /<br/>Speed Reduction Override]
    VETO -- Clear --> GOV[Navigation Governor]

    KALMAN --> GOV
    GOV --> STEER[Steering PID<br/>Error = gap_center]
    GOV --> THROTTLE[Throttle Controller<br/>Speed = f min_clearance, gap_width]
```

### A. Heading Control via `gap_center` (Referential)
- `gap_center` represents the horizontal deviation from the camera's optical centerline in the range $[-127, +127]$.
- Negative values indicate a corridor opening to the vehicle's left; positive values indicate an opening to the right.
- A typical PID steering formulation:
  $$\Delta \theta = K_p \cdot \text{gap\_center} + K_d \cdot \frac{d(\text{gap\_center})}{dt}$$

### B. Speed Regulation via `gap_width` & `min_clearance` (Referential)
- When `min_clearance > 120\text{ cm}` and `gap_width > 80\text{ px}`, nominal cruising speed is maintained.
- As `min_clearance` decreases from $120\text{ cm}$ down to $30\text{ cm}$, speed scales down linearly.
- If `min_clearance < 25\text{ cm}` or `macro_state == TOTAL_BLOCKAGE`, the governor triggers an immediate emergency brake.

### C. Kalman Filter Noise Modulation via `photometric_confidence` (Referential)
- `photometric_confidence` does not measure terrain geometry; it measures the **numerical dependability of the sensor's photons**.
- A referential dynamic adjustment for the measurement noise covariance $R_k$:
  $$R_k = R_{\text{nominal}} \cdot \left(1.0 + \alpha \cdot \frac{255 - \text{photometric\_confidence}}{255}\right)$$
- When `photometric_confidence == 255`, the filter gives full weight to visual steering measurements.
- When `photometric_confidence < 80` (e.g. direct sun glare or dark entrance), $R_k$ increases, causing the state estimator to rely more on wheel odometry and IMU dead reckoning.

### D. Ultrasonic Cross-Veto Mechanism (Referential)
- Optical vision cannot reliably detect transparent glass, specular surfaces, or thin black wires.
- If an ultrasonic ranger detects an obstacle $< 30\text{ cm}$ while vision reports `FREE`, the ultrasonic sensor **cross-vetoes** the vision subsystem and triggers `PROXIMITY_ALERT` or `TOTAL_BLOCKAGE`.
- Conversely, if `photometric_confidence < 80`, ultrasonic rangers assume primary precedence for obstacle avoidance.

