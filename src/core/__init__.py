"""Core definitions, types, and interfaces for the computer vision subsystem."""

from src.core.interfaces import (
    CameraStreamProtocol,
    GeometryExtractorProtocol,
    MorphologyProcessorProtocol,
    SerializerProtocol,
    TransceiverProtocol,
)
from src.core.types import (
    CalibrationProfile,
    CameraConfiguration,
    MacroState,
    PipelineConfiguration,
    PolylineVertex,
    SerialConfiguration,
    StaticBufferPool,
    TopologicalFrame,
    VisionConfiguration,
)

__all__ = [
    "CameraStreamProtocol",
    "GeometryExtractorProtocol",
    "MorphologyProcessorProtocol",
    "SerializerProtocol",
    "TransceiverProtocol",
    "CalibrationProfile",
    "CameraConfiguration",
    "MacroState",
    "PipelineConfiguration",
    "PolylineVertex",
    "SerialConfiguration",
    "StaticBufferPool",
    "TopologicalFrame",
    "VisionConfiguration",
]

