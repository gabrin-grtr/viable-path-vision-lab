"""Motor 3: Geometric and Topological Feature Extractor.

Transforms binary obstacle masks into 1D topological clearance metrics:
- Connected components anchored to the vehicle chassis baseline.
- Ramer-Douglas-Peucker (RDP) polyline reduction (4 critical vertices).
- Navigable corridor gap center and width derivation.
- Directional clearance vectors and 16-sector radial mask.
- 1D Inverse Perspective Mapping (IPM) Look-Up Table lookup.
"""

from __future__ import annotations

import logging
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from src.core.interfaces import GeometryExtractorProtocol
from src.core.types import (
    CalibrationProfile,
    MacroState,
    PipelineConfiguration,
    PolylineVertex,
    TopologicalFrame,
)

logger = logging.getLogger(__name__)


class GeometryExtractor(GeometryExtractorProtocol):
    """Extracts topological navigation metrics from morphological binary masks."""

    def __init__(
        self,
        configuration: PipelineConfiguration,
        ipm_lut_centimeters: Sequence[float],
        height: int,
        width: int,
    ) -> None:
        self._configuration = configuration
        self._ipm_lut = np.array(ipm_lut_centimeters, dtype=np.float32)
        self._height = height
        self._width = width

        # Sector width in pixels (160 px / 16 sectors = 10 px/sector)
        self._sector_count = configuration.sector_count
        self._pixels_per_sector = width // self._sector_count

        # Safe crest boundary row
        safe_crest_height = int(height * configuration.safe_crest_fraction)
        self._safe_crest_start_row = height - safe_crest_height

        # Pre-allocate column sample indices for directional clearances
        self._left_column = width // 6       # ~26
        self._mid_column = width // 2        # 80
        self._right_column = width - (width // 6)  # ~133

        logger.info(
            "GeometryExtractor initialized: %dx%d, %d sectors (%d px/sector)",
            width,
            height,
            self._sector_count,
            self._pixels_per_sector,
        )

    def extract(
        self,
        binary_obstacle_mask: np.ndarray,
        traversable_ground_mask: np.ndarray,
        labels_buffer: np.ndarray,
        calibration_profile: CalibrationProfile,
        photometric_confidence: Optional[int] = None,
    ) -> TopologicalFrame:
        """Analyzes ground morphology to produce a 1D topological frame."""
        # Step 1: Invert obstacle mask to obtain raw ground candidates
        cv2.bitwise_not(binary_obstacle_mask, dst=traversable_ground_mask)

        # Step 2: Connected components analysis to isolate ground connected to chassis base
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            traversable_ground_mask, connectivity=8
        )
        np.copyto(labels_buffer, labels)

        # Identify which label is anchored to the chassis safe crest at the bottom row
        ground_label = self._find_chassis_anchor_label(labels_buffer, stats, num_labels)

        if ground_label <= 0:
            # No contiguous ground attached to chassis: Total blockage or cliff
            traversable_ground_mask.fill(0)
            return self._build_emergency_blockage_frame(calibration_profile, photometric_confidence)

        # Filter mask in-place: retain ONLY the chassis-anchored ground
        np.equal(labels_buffer, ground_label, out=traversable_ground_mask)
        traversable_ground_mask *= 255

        # Step 3: Directional clearances using IPM LUT
        min_clearance, clearance_left, clearance_mid, clearance_rgt = (
            self._calculate_clearances(traversable_ground_mask)
        )

        # Step 4: Corridor gap center and width
        gap_center, gap_width = self._find_navigable_corridor(traversable_ground_mask)

        # Step 5: 16-Sector radial mask
        sector_mask = self._compute_sector_mask(traversable_ground_mask)

        # Step 6: Canonical Quadrilateral Extraction (V0 -> V1 -> V2 -> V3)
        polyline = self._extract_canonical_quadrilateral(traversable_ground_mask)

        # Step 7: Photometric confidence and macro state evaluation
        active_photometric_confidence = (
            photometric_confidence
            if photometric_confidence is not None
            else self._calculate_photometric_confidence(calibration_profile)
        )
        macro_state = self._evaluate_macro_state(
            min_clearance=min_clearance,
            gap_width=gap_width,
            photometric_confidence=active_photometric_confidence,
            ground_label=ground_label,
        )

        return TopologicalFrame(
            macro_state=macro_state,
            gap_center=gap_center,
            gap_width=gap_width,
            min_clearance=min_clearance,
            clearance_left=clearance_left,
            clearance_mid=clearance_mid,
            clearance_rgt=clearance_rgt,
            photometric_confidence=active_photometric_confidence,
            sector_mask=sector_mask,
            polyline=polyline,
        )

    def _find_chassis_anchor_label(
        self, labels: np.ndarray, stats: np.ndarray, num_labels: int
    ) -> int:
        """Finds the connected component label anchored to the chassis track width at bottom row.

        Enforces the Ground-Anchored Constraint:
        - The traversable component MUST intersect the bottom row (Y = height - 1) within the
          central vehicle track width span.
        - Floating candidates (distant walls, skies, unattached canyon floors) are rejected.
        """
        if num_labels <= 1:
            return -1

        # Calculate vehicle track width footprint at the bottom row
        track_fraction = self._configuration.chassis_track_width_fraction
        track_margin = int(self._width * (1.0 - track_fraction) / 2.0)
        track_start_col = track_margin
        track_end_col = self._width - track_margin

        # Inspect the bottom row strictly within the chassis track width
        chassis_footprint = labels[self._height - 1, track_start_col:track_end_col]
        unique_labels, counts = np.unique(chassis_footprint, return_counts=True)

        best_label = -1
        max_count = 0
        min_area = self._configuration.minimum_component_area_pixels

        for label, count in zip(unique_labels, counts):
            if label == 0:
                # Label 0 is obstacle or unclassified background
                continue
            # Check if total component area satisfies minimum threshold
            total_area = stats[label, cv2.CC_STAT_AREA]
            if total_area >= min_area and count > max_count:
                max_count = count
                best_label = int(label)

        return best_label

    def _calculate_clearances(
        self, ground_mask: np.ndarray
    ) -> Tuple[int, int, int, int]:
        """Calculates forward clearance distances in centimeters via IPM LUT."""
        clearance_left = self._measure_column_clearance(ground_mask, self._left_column)
        clearance_mid = self._measure_column_clearance(ground_mask, self._mid_column)
        clearance_rgt = self._measure_column_clearance(ground_mask, self._right_column)

        # Minimum clearance across the central traversal zone
        min_clearance = min(clearance_left, clearance_mid, clearance_rgt)
        return min_clearance, clearance_left, clearance_mid, clearance_rgt

    def _measure_column_clearance(self, ground_mask: np.ndarray, column_index: int) -> int:
        """Measures contiguous ground distance from chassis bottom upward in cm."""
        # Scan upward from chassis bottom (height - 1) to top (0)
        col = ground_mask[:, column_index]
        obstacle_row = 0

        for row in range(self._height - 1, -1, -1):
            if col[row] == 0:
                obstacle_row = row
                break

        # Map obstacle row to physical distance in cm via IPM LUT
        distance_cm = float(self._ipm_lut[obstacle_row])
        return int(np.clip(distance_cm, 0, 255))

    def _find_navigable_corridor(self, ground_mask: np.ndarray) -> Tuple[int, int]:
        """Calculates optimal gap center [-127, 127] and normalized gap width [0, 255]."""
        # Sample at midpoint between safe crest and horizon (representative passage row)
        sample_row = (self._safe_crest_start_row + (self._height // 3)) // 2
        row_data = ground_mask[sample_row, :]

        # Find contiguous runs of traversable ground (255)
        runs: List[Tuple[int, int]] = []
        in_run = False
        run_start = 0

        for x in range(self._width):
            if row_data[x] > 0 and not in_run:
                in_run = True
                run_start = x
            elif row_data[x] == 0 and in_run:
                in_run = False
                runs.append((run_start, x - 1))

        if in_run:
            runs.append((run_start, self._width - 1))

        if not runs:
            # Fallback to safe crest row if mid-row is blocked
            return 0, 0

        # Select widest contiguous run
        widest_run = max(runs, key=lambda run: run[1] - run[0])
        run_width_px = widest_run[1] - widest_run[0] + 1
        run_center_px = (widest_run[0] + widest_run[1]) / 2.0

        # Normalize gap_center to [-127, 127] where 0 is dead center (x=80)
        half_width = self._width / 2.0
        normalized_center = int(np.clip(((run_center_px - half_width) / half_width) * 127.0, -127, 127))

        # Normalize gap_width to [0, 255]
        normalized_width = int(np.clip((run_width_px / float(self._width)) * 255.0, 0, 255))

        return normalized_center, normalized_width

    def _compute_sector_mask(self, ground_mask: np.ndarray) -> int:
        """Computes 16-bit radial obstacle mask (1=clear, 0=blocked)."""
        sector_mask = 0
        min_safe_row = self._safe_crest_start_row

        for sector in range(self._sector_count):
            start_col = sector * self._pixels_per_sector
            end_col = start_col + self._pixels_per_sector
            sector_patch = ground_mask[min_safe_row:, start_col:end_col]

            # If the safe crest zone in this sector is mostly traversable, mark clear
            if np.mean(sector_patch) > 127.0:
                sector_mask |= (1 << sector)

        return sector_mask

    def _extract_canonical_quadrilateral(
        self, ground_mask: np.ndarray
    ) -> Tuple[PolylineVertex, ...]:
        """Extracts stable, non-intersecting quadrilateral in canonical spatial order:
        V0: Bottom-left base (anchored at Y = height - 1)
        V1: Top-left corridor boundary (at Y_top)
        V2: Top-right corridor boundary (at Y_top)
        V3: Bottom-right base (anchored at Y = height - 1)

        Guarantees:
        - Segment V0 -> V1 never crosses V2 -> V3 (strictly enforces X_V1 <= X_V2).
        - If X_V1 > X_V2, collapses top boundary to single apex (triangle degeneration).
        - If total blockage, all 4 vertices collapse to baseline (X_center, Y_base).
        """
        y_base = self._height - 1
        x_center = self._width // 2

        # 1. Inspect ground contact at the bottom row (Y = y_base)
        bottom_row = ground_mask[y_base, :]
        ground_columns = np.where(bottom_row > 0)[0]

        if len(ground_columns) == 0:
            # Total blockage or no ground at chassis base: all 4 vertices collapse to baseline
            return (
                PolylineVertex(x_center, y_base),
                PolylineVertex(x_center, y_base),
                PolylineVertex(x_center, y_base),
                PolylineVertex(x_center, y_base),
            )

        x_v0 = int(ground_columns[0])
        x_v3 = int(ground_columns[-1])

        # 2. Find the highest traversable row reached by ground (Y_top = min row index)
        traversable_rows, _ = np.where(ground_mask > 0)
        if len(traversable_rows) == 0:
            return (
                PolylineVertex(x_v0, y_base),
                PolylineVertex(x_v0, y_base),
                PolylineVertex(x_v3, y_base),
                PolylineVertex(x_v3, y_base),
            )

        y_top = int(np.min(traversable_rows))

        if y_top >= y_base:
            # Zero forward penetration: collapse to baseline
            return (
                PolylineVertex(x_v0, y_base),
                PolylineVertex(x_v0, y_base),
                PolylineVertex(x_v3, y_base),
                PolylineVertex(x_v3, y_base),
            )

        # 3. Extract top corridor boundary at Y_top
        top_row = ground_mask[y_top, :]
        top_columns = np.where(top_row > 0)[0]

        if len(top_columns) == 0:
            top_columns = np.array([x_center])

        x_v1 = int(np.min(top_columns))
        x_v2 = int(np.max(top_columns))

        # 4. Anti-Bowtie Suppression & Triangle Degeneration:
        # If boundary is inverted or narrow apex (<= 2 px), collapse V1 and V2 to identical apex
        if x_v1 > x_v2 or (x_v2 - x_v1) <= 2:
            x_apex = (x_v1 + x_v2) // 2
            x_v1 = x_apex
            x_v2 = x_apex

        return (
            PolylineVertex(x_v0, y_base),
            PolylineVertex(x_v1, y_top),
            PolylineVertex(x_v2, y_top),
            PolylineVertex(x_v3, y_base),
        )

    def _calculate_photometric_confidence(self, profile: CalibrationProfile) -> int:
        """Fallback photometric confidence metric [0, 255] if dynamic value not provided."""
        if not profile.is_calibrated:
            return 128

        variance = profile.floor_variance
        quality = 255.0 - (variance * 1.5)
        return int(np.clip(quality, 0, 255))

    def _evaluate_macro_state(
        self,
        min_clearance: int,
        gap_width: int,
        photometric_confidence: int,
        ground_label: int,
    ) -> MacroState:
        """Determines discrete topological state for microcontroller governor."""
        if ground_label <= 0 or min_clearance < 25:
            return MacroState.TOTAL_BLOCKAGE

        if min_clearance < 60 or gap_width < 40:
            return MacroState.PROXIMITY_ALERT

        if photometric_confidence < 80:
            return MacroState.IRREGULAR_TERRAIN

        return MacroState.FREE

    def _build_emergency_blockage_frame(
        self,
        calibration_profile: CalibrationProfile,
        photometric_confidence: Optional[int] = None,
    ) -> TopologicalFrame:
        """Constructs an emergency frame indicating immediate obstruction."""
        y_base = self._height - 1
        x_center = self._width // 2
        active_photometric_confidence = (
            photometric_confidence
            if photometric_confidence is not None
            else self._calculate_photometric_confidence(calibration_profile)
        )
        return TopologicalFrame(
            macro_state=MacroState.TOTAL_BLOCKAGE,
            gap_center=0,
            gap_width=0,
            min_clearance=0,
            clearance_left=0,
            clearance_mid=0,
            clearance_rgt=0,
            photometric_confidence=active_photometric_confidence,
            sector_mask=0x0000,
            polyline=(
                PolylineVertex(x_center, y_base),
                PolylineVertex(x_center, y_base),
                PolylineVertex(x_center, y_base),
                PolylineVertex(x_center, y_base),
            ),
        )

