"""Unit tests for ProtocolSerializer (Motor 4) and CRC16 calculation."""

import struct
import pytest

from src.core.types import MacroState, PolylineVertex, TopologicalFrame
from src.pipeline.protocol_serializer import (
    EXPECTED_PAYLOAD_SIZE_BYTES,
    PROTOCOL_SYNC_BYTE,
    ProtocolSerializer,
    calculate_crc16_ccitt,
)


def test_crc16_known_vector() -> None:
    """Verifies CRC16-CCITT implementation against standard ASCII test vector."""
    # Test vector "123456789" produces 0x29B1 with CRC-16-CCITT (poly 0x1021, init 0xFFFF)
    test_data = b"123456789"
    calculated_crc = calculate_crc16_ccitt(test_data)
    assert calculated_crc == 0x29B1


def test_payload_exact_size() -> None:
    """Verifies that the serialized payload is strictly 22 bytes in length."""
    serializer = ProtocolSerializer()
    frame = TopologicalFrame(
        macro_state=MacroState.FREE,
        gap_center=0,
        gap_width=120,
        min_clearance=150,
        clearance_left=140,
        clearance_mid=150,
        clearance_rgt=160,
        photometric_confidence=240,
        sector_mask=0xFFFF,
        polyline=(
            PolylineVertex(20, 119),
            PolylineVertex(40, 60),
            PolylineVertex(120, 60),
            PolylineVertex(140, 119),
        ),
    )

    payload = serializer.serialize(frame=frame, frame_id=42)
    assert len(payload) == EXPECTED_PAYLOAD_SIZE_BYTES
    assert len(payload) == 22


def test_payload_field_unification_and_unpacking() -> None:
    """Verifies that all binary fields are unpacked correctly in Little-Endian format."""
    serializer = ProtocolSerializer()
    frame = TopologicalFrame(
        macro_state=MacroState.PROXIMITY_ALERT,
        gap_center=-45,
        gap_width=80,
        min_clearance=50,
        clearance_left=30,
        clearance_mid=50,
        clearance_rgt=70,
        photometric_confidence=200,
        sector_mask=0x0FF0,
        polyline=(
            PolylineVertex(10, 110),
            PolylineVertex(50, 40),
            PolylineVertex(110, 40),
            PolylineVertex(150, 110),
        ),
    )

    frame_id = 127
    payload = serializer.serialize(frame=frame, frame_id=frame_id)

    # Unpack using exact specification format string
    unpacked = struct.unpack("<BBBbBBBBBBH8BH", payload)

    sync_byte = unpacked[0]
    unpacked_frame_id = unpacked[1]
    unpacked_macro_state = unpacked[2]
    unpacked_gap_center = unpacked[3]
    unpacked_gap_width = unpacked[4]
    unpacked_min_clearance = unpacked[5]
    unpacked_clearance_left = unpacked[6]
    unpacked_clearance_mid = unpacked[7]
    unpacked_clearance_rgt = unpacked[8]
    unpacked_photometric_confidence = unpacked[9]
    unpacked_sector_mask = unpacked[10]
    unpacked_polyline = unpacked[11:19]
    unpacked_crc16 = unpacked[19]

    assert sync_byte == PROTOCOL_SYNC_BYTE
    assert unpacked_frame_id == frame_id
    assert unpacked_macro_state == int(MacroState.PROXIMITY_ALERT)
    assert unpacked_gap_center == -45
    assert unpacked_gap_width == 80
    assert unpacked_min_clearance == 50
    assert unpacked_clearance_left == 30
    assert unpacked_clearance_mid == 50
    assert unpacked_clearance_rgt == 70
    assert unpacked_photometric_confidence == 200
    assert unpacked_sector_mask == 0x0FF0
    assert unpacked_polyline == (10, 110, 50, 40, 110, 40, 150, 110)

    # Validate that the CRC in payload matches recalculation over the first 20 bytes
    expected_crc = calculate_crc16_ccitt(payload[:20])
    assert unpacked_crc16 == expected_crc


def test_gap_center_clamping() -> None:
    """Verifies that out-of-bounds gap_center values are clamped to [-127, 127]."""
    serializer = ProtocolSerializer()

    # Test extreme positive value
    frame_pos = TopologicalFrame(
        macro_state=MacroState.FREE,
        gap_center=200,  # Exceeds 127
        gap_width=50,
        min_clearance=100,
        clearance_left=100,
        clearance_mid=100,
        clearance_rgt=100,
        photometric_confidence=255,
        sector_mask=0x0001,
        polyline=(),
    )
    payload_pos = serializer.serialize(frame=frame_pos, frame_id=1)
    unpacked_pos = struct.unpack("<BBBbBBBBBBH8BH", payload_pos)
    assert unpacked_pos[3] == 127

    # Test extreme negative value
    frame_neg = TopologicalFrame(
        macro_state=MacroState.FREE,
        gap_center=-250,  # Below -127
        gap_width=50,
        min_clearance=100,
        clearance_left=100,
        clearance_mid=100,
        clearance_rgt=100,
        photometric_confidence=255,
        sector_mask=0x0001,
        polyline=(),
    )
    payload_neg = serializer.serialize(frame=frame_neg, frame_id=2)
    unpacked_neg = struct.unpack("<BBBbBBBBBBH8BH", payload_neg)
    assert unpacked_neg[3] == -127

