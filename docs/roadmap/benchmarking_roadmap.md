# Benchmarking Roadmap: Vision Subsystem Evaluation Suite

## 1. Overview & Objectives

As the Phase 1 classical perception pipeline consolidates, future development requires an automated, reproducible **Benchmarking & Validation Suite**. The goal is to evaluate pipeline performance objectively against diverse real-world operating conditions without requiring manual physical driving tests for every code revision.

The benchmarking suite will validate the two core architectural promises of the subsystem:
1. **Biological Sufficiency**: Navigating real-world unstructured terrain reliably using lightweight classical DIP without deep learning or LiDAR.
2. **Deterministic Hard Real-Time Execution**: Maintaining strict latency and memory invariance ($\le 20\text{ ms}$ processing time, zero runtime heap allocations).

---

## 2. Contextual Evaluation Environments (Video Dataset Bank)

The evaluation suite will execute against standardized, pre-recorded video sequences categorized into five distinct operating contexts:

```mermaid
flowchart TD
    DATASET[Benchmarking Video Bank] --> C1[Context 1: Smooth Asphalt & Concrete<br/>Direct Sunlight & High Contrast]
    DATASET --> C2[Context 2: Porous Pavement & Gravel<br/>High-Frequency Texture Noise]
    DATASET --> C3[Context 3: Tiled Flooring & Harsh Shadows<br/>Tile Joints & Geometric Artifacts]
    DATASET --> C4[Context 4: Dynamic Lighting Transitions<br/>Tunnel Entry, Doorways, Glare]
    DATASET --> C5[Context 5: Dynamic Obstacle Incursions<br/>Pedestrians, Moving Objects, Drop-offs]
```

### Context 1: Smooth Asphalt & Concrete (Direct Daylight)
- **Challenges**: Strong shadows cast by curbs and poles; potential direct solar glare.
- **Verification Focus**: Verifies that flat asphalt produces zero false obstacle detections and `photometric_confidence` remains nominal ($> 200$).

### Context 2: Porous Pavement & Coarse Gravel
- **Challenges**: Micro-texture contrast resembling 3D physical edges; high-frequency gravel noise.
- **Verification Focus**: Verifies that the $2 \times 2$ morphological opening filter completely dissolves isotropic texture noise on the admissible ground mask.

### Context 3: Tiled Flooring with Harsh Shadow Intersections
- **Challenges**: Regular geometric tile joints and abrupt light/shadow boundaries mimicking obstacle contours.
- **Verification Focus**: Verifies that morphological gradient filtering distinguishes flat illumination steps from true 3D surface relief.

### Context 4: Rapid Lighting & Exposure Transitions
- **Challenges**: Moving between bright outdoor sunlight and dim interior rooms; sudden underexposure (black crush) or overexposure (white clipping).
- **Verification Focus**: Verifies that `photometric_confidence` degrades predictably and recovers smoothly without triggering false emergency halts.

### Context 5: Dynamic Obstacle Incursions
- **Challenges**: Pedestrians crossing the vehicle path; suddenly appearing obstacles; negative obstacles (drop-offs/descending steps).
- **Verification Focus**: Evaluates response time, clearance step detection, and transition latency into `PROXIMITY_ALERT` and `TOTAL_BLOCKAGE`.

---

## 3. Quantitative Key Performance Indicators (KPIs)

The automated testbench will evaluate each test video against the following quantitative metrics:

| Metric Category | KPI Name | Target Threshold | Physical Significance |
|:---|:---|:---:|:---|
| **Steering Stability** | `gap_center` Temporal Variance ($\sigma^2_{\Delta}$) | $\le 4.0\text{ px}^2$ | Measures frame-to-frame heading jitter; low variance prevents erratic steering oscillations. |
| **Corridor Stability** | `gap_width` Stability Ratio | $\ge 90\%$ | Quantifies continuity of the detected navigable opening across consecutive frames. |
| **Execution Latency** | Mean Frame Processing Time ($T_{\text{avg}}$) | $\le 15.0\text{ ms}$ | Average DIP execution time per frame. |
| **Execution Latency** | 99th Percentile Latency ($T_{99}$) | $\le 30.0\text{ ms}$ | Worst-case latency bound (well below the $66.6\text{ ms}$ 15 FPS deadline). |
| **Memory Invariance** | Peak Heap Allocation Delta ($\Delta M$) | $0\text{ bytes}$ | Confirms zero dynamic memory allocations in the processing loop. |
| **System Footprint** | Sustained CPU Utilization | $\le 35\%$ | Single-core CPU load on Raspberry Pi 4 / 5. |
| **Detection Quality** | False Positive Rate (FPR) for `TOTAL_BLOCKAGE` | $\le 1.0\%$ | Prevents phantom braking on traversable surfaces. |
| **Safety Reliability** | False Negative Rate (FNR) for `TOTAL_BLOCKAGE` | $0.0\%$ | Zero tolerance for missed physical obstructions within $25\text{ cm}$. |
| **Metric Accuracy** | IPM Clearance Root-Mean-Square Error (RMSE) | $\le 10\text{ cm}$ | Accuracy of metric distance estimation in the $[25, 150]\text{ cm}$ range. |

---

## 4. Planned Testbench Architecture (`scripts/run_benchmarks.py`)

```mermaid
sequenceDiagram
    autonumber
    participant Benchmarker as Benchmark Runner
    participant Dataset as Video Dataset + Ground Truth
    participant Pipeline as Vision Pipeline
    participant Reporter as Metrics Aggregator

    Benchmarker->>Dataset: Load Video Sequence + Annotations
    loop Each Frame
        Benchmarker->>Pipeline: Inject Frame
        Pipeline-->>Benchmarker: TopologicalFrame (22-byte payload)
        Benchmarker->>Reporter: Record Latency, gap_center, macro_state
    end
    Reporter->>Reporter: Compute KPIs (Variance, FPR, FNR, T99)
    Reporter-->>Benchmarker: Export reports/benchmark_summary.json & .md
```

### Proposed Deliverables:
1. **`scripts/run_benchmarks.py`**: CLI script accepting `--dataset-dir`, `--config`, and `--output-dir`.
2. **`data/benchmarks/ground_truth/`**: Structured JSON annotations containing frame-accurate obstacle timestamps and physical distance measurements.
3. **Automated Reporting**: Generates a markdown summary table and distribution histograms for CI/CD integration.

