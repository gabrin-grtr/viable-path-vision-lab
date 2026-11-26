"""Motor 4: Protocol Serializer and CRC16 Checksum Generator.

Encodes topological metrics into a 22-byte deterministic C-struct (Little-Endian)
and calculates CRC-16-CCITT for physical link integrity verification on ESP32-S3.
"""

from __future__ import annotations

import logging
import struct
from typing import Sequence

from src.core.interfaces import SerializerProtocol
from src.core.types import PolylineVertex, TopologicalFrame

logger = logging.getLogger(__name__)

# Protocol synchronization constant header
PROTOCOL_SYNC_BYTE = 0xAA

# Format string: Little-Endian, standard size, no alignment padding
# B: uint8  (sync_byte)
# B: uint8  (frame_id)
# B: uint8  (estado_macro)
# b: int8   (gap_center)
# B: uint8  (gap_width)
# B: uint8  (min_clearance)
# B: uint8  (clearance_left)
# B: uint8  (clearance_mid)
# B: uint8  (clearance_rgt)
# B: uint8  (photometric_confidence)
# H: uint16 (sector_mask)
# 8B: 8 x uint8 (polilinea 4 x [x, y])
# H: uint16 (crc16)
PAYLOAD_FORMAT_STRING = "<BBBbBBBBBBH8BH"
HEADER_PAYLOAD_FORMAT_STRING = "<BBBbBBBBBBH8B"

EXPECTED_PAYLOAD_SIZE_BYTES = 22
EXPECTED_HEADER_SIZE_BYTES = 20


def calculate_crc16_ccitt(data: bytes) -> int:
    """Computes standard CRC-16-CCITT (polynomial 0x1021, initial value 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= (byte << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


class ProtocolSerializer(SerializerProtocol):
    """Packs topological frames into fixed 22-byte binary structures."""

    def __init__(self) -> None:
        self._payload_struct = struct.Struct(PAYLOAD_FORMAT_STRING)
        self._header_struct = struct.Struct(HEADER_PAYLOAD_FORMAT_STRING)

        if self._payload_struct.size != EXPECTED_PAYLOAD_SIZE_BYTES:
            error_message = (
                f"Binary struct size mismatch: expected {EXPECTED_PAYLOAD_SIZE_BYTES} bytes, "
                f"got {self._payload_struct.size} bytes."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    def serialize(self, frame: TopologicalFrame, frame_id: int) -> bytes:
        """Serializes topological frame and frame_id into a 22-byte binary buffer."""
        # Unpack polyline vertices into 8 flat integers
        polyline_flat = self._flatten_polyline(frame.polyline)

        # Step 1: Pack the first 20 bytes of payload (without CRC)
        header_bytes = self._header_struct.pack(
            PROTOCOL_SYNC_BYTE,
            frame_id & 0xFF,
            int(frame.macro_state) & 0xFF,
            max(-127, min(127, frame.gap_center)),
            frame.gap_width & 0xFF,
            frame.min_clearance & 0xFF,
            frame.clearance_left & 0xFF,
            frame.clearance_mid & 0xFF,
            frame.clearance_rgt & 0xFF,
            frame.photometric_confidence & 0xFF,
            frame.sector_mask & 0xFFFF,
            *polyline_flat,
        )

        # Step 2: Calculate CRC-16-CCITT across the 20 bytes
        crc16 = calculate_crc16_ccitt(header_bytes)

        # Step 3: Pack full 22-byte frame including CRC16
        full_payload = self._payload_struct.pack(
            PROTOCOL_SYNC_BYTE,
            frame_id & 0xFF,
            int(frame.macro_state) & 0xFF,
            max(-127, min(127, frame.gap_center)),
            frame.gap_width & 0xFF,
            frame.min_clearance & 0xFF,
            frame.clearance_left & 0xFF,
            frame.clearance_mid & 0xFF,
            frame.clearance_rgt & 0xFF,
            frame.photometric_confidence & 0xFF,
            frame.sector_mask & 0xFFFF,
            *polyline_flat,
            crc16 & 0xFFFF,
        )

        return full_payload

    @staticmethod
    def _flatten_polyline(polyline: Sequence[PolylineVertex]) -> Sequence[int]:
        """Flattens 4 PolylineVertex objects into an 8-integer sequence."""
        flat = []
        for index in range(4):
            if index < len(polyline):
                vertex = polyline[index]
                flat.append(max(0, min(255, vertex.x)))
                flat.append(max(0, min(255, vertex.y)))
            else:
                flat.extend([0, 0])
        return tuple(flat)

