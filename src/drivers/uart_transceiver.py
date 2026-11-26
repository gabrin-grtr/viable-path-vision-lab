"""Non-blocking UART transceiver for hardware link communication with ESP32-S3.

This module handles transmitting binary payload frames over the hardware serial
bus (/dev/ttyS0) using non-blocking I/O. A mock transceiver is provided for
workstation development and testing.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import serial

from src.core.interfaces import TransceiverProtocol
from src.core.types import SerialConfiguration

logger = logging.getLogger(__name__)


class UartTransceiver(TransceiverProtocol):
    """Hardware serial transceiver managing transmission across UART bus."""

    def __init__(self, configuration: SerialConfiguration) -> None:
        self._configuration = configuration
        self._serial_connection: Optional[serial.Serial] = None
        self._initialize_serial_port()

    def _initialize_serial_port(self) -> None:
        """Configures and opens the hardware serial interface."""
        port = self._configuration.port
        baud_rate = self._configuration.baud_rate
        timeout = self._configuration.timeout_seconds

        logger.info("Opening UART interface on %s at %d baud", port, baud_rate)
        try:
            self._serial_connection = serial.Serial(
                port=port,
                baudrate=baud_rate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=timeout,
                write_timeout=timeout,
            )
            logger.info("UART port %s opened successfully.", port)
        except (serial.SerialException, OSError) as error:
            logger.error("Failed to open serial port %s: %s", port, str(error))
            raise

    def send(self, payload: bytes) -> bool:
        """Sends binary payload over UART without blocking."""
        if self._serial_connection is None or not self._serial_connection.is_open:
            logger.error("Attempted transmission on closed or uninitialized serial port.")
            return False

        try:
            bytes_written = self._serial_connection.write(payload)
            # Flush output buffer immediately to minimize transmission latency
            self._serial_connection.flush()
            return bytes_written == len(payload)
        except serial.SerialTimeoutException:
            logger.warning("UART write timeout: output buffer congested.")
            return False
        except serial.SerialException as error:
            logger.error("UART transmission error: %s", str(error))
            return False

    def close(self) -> None:
        """Flushes and closes the serial port cleanly."""
        if self._serial_connection is not None and self._serial_connection.is_open:
            logger.info("Closing UART port %s.", self._configuration.port)
            try:
                self._serial_connection.flush()
                self._serial_connection.close()
            except Exception as error:
                logger.warning("Error while closing serial port: %s", str(error))
            finally:
                self._serial_connection = None


class MockUartTransceiver(TransceiverProtocol):
    """Mock serial transceiver for testing and offline simulation."""

    def __init__(self) -> None:
        self.transmitted_packets: List[bytes] = []
        self.is_closed: bool = False
        logger.info("Mock UART transceiver initialized.")

    def send(self, payload: bytes) -> bool:
        """Records the transmitted payload in memory."""
        if self.is_closed:
            logger.warning("Attempted to send payload through closed mock transceiver.")
            return False
        self.transmitted_packets.append(payload)
        return True

    def close(self) -> None:
        """Marks the mock transceiver as closed."""
        self.is_closed = True
        logger.info(
            "Mock UART transceiver closed. Total packets transmitted: %d",
            len(self.transmitted_packets),
        )

