"""Abstract Base Classes and Protocols defining subsystem component boundaries.

Structural subtyping guarantees strict decoupling between hardware drivers,
image processing algorithms, and communication serialization layers.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from src.core.types import CalibrationProfile, TopologicalFrame


@runtime_checkable
class CameraStreamProtocol(Protocol):
    """Protocol for frame acquisition devices (hardware V4L2 or mock sources)."""

    def read_frame(self, out_buffer: np.ndarray) -> bool:
        """Reads a single luminance frame directly into the pre-allocated buffer."""
        ...

    def release(self) -> None:
        """Releases underlying hardware devices or file descriptors."""
        ...


@runtime_checkable
class MorphologyProcessorProtocol(Protocol):
    """Protocol for spatial morphology and dynamic relief discrimination."""

    @property
    def is_calibrated(self) -> bool:
        """Indicates whether baseline ground calibration has finished."""
        ...

    @property
    def calibration_profile(self) -> CalibrationProfile:
        """Returns the current calibration statistics."""
        ...

    def process(
        self,
        raw_luma_frame: np.ndarray,
        blurred_buffer: np.ndarray,
        gradient_buffer: np.ndarray,
        binary_mask_buffer: np.ndarray,
    ) -> None:
        """Executes noise suppression, morphological gradient, and adaptive thresholding."""
        ...

    def calculate_photometric_confidence(self, raw_luma_frame: np.ndarray) -> int:
        """Calculates real-time sensor photometric stability index [0, 255] in the support crest."""
        ...


@runtime_checkable
class GeometryExtractorProtocol(Protocol):
    """Protocol for topological analysis, corridor finding, and dimensional reduction."""

    def extract(
        self,
        binary_obstacle_mask: np.ndarray,
        traversable_ground_mask: np.ndarray,
        labels_buffer: np.ndarray,
        calibration_profile: CalibrationProfile,
        photometric_confidence: Optional[int] = None,
    ) -> TopologicalFrame:
        """Transforms a binary obstacle mask into a low-dimensional topological frame."""
        ...


@runtime_checkable
class SerializerProtocol(Protocol):
    """Protocol for binary payload packing and checksum generation."""

    def serialize(self, frame: TopologicalFrame, frame_id: int) -> bytes:
        """Packs topological metrics into a 22-byte deterministic C-struct."""
        ...


@runtime_checkable
class TransceiverProtocol(Protocol):
    """Protocol for hardware data link transmission."""

    def send(self, payload: bytes) -> bool:
        """Transmits the binary payload over the communication bus in a non-blocking fashion."""
        ...

    def close(self) -> None:
        """Closes the underlying hardware serial port or link descriptor."""
        ...

