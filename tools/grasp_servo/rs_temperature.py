"""Passive joint3 temperature check for optional RS validation runs."""

import os
import socket
import struct
import time


def joint3_temperature(channel="can0"):
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as reader:
        # Extended RobStride type-2 feedback from motor 0x03. Ignore
        # status/fault bits in the filter so fault feedback remains visible.
        reader.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                          struct.pack("=II", 0x82000300, 0x9F00FF00))
        reader.settimeout(0.5)
        reader.bind((channel,))
        ident, size, payload = struct.unpack("=IB3x8s", reader.recv(16))
    if size != 8:
        raise RuntimeError("Invalid joint3 CAN feedback")
    return int.from_bytes(payload[6:8], "big") / 10.0, bool(ident & (1 << 18))


_last_sample = None


def check_joint3_temperature():
    configured = os.environ.get("RS_JOINT3_VERIFY_MAX_C")
    if not configured:
        return
    global _last_sample
    if _last_sample is None or time.monotonic() - _last_sample[0] >= 0.25:
        try:
            _last_sample = (time.monotonic(), *joint3_temperature())
        except OSError as exc:
            raise RuntimeError(f"Joint3 temperature feedback unavailable: {exc}") from exc
    _, temperature, overheat = _last_sample
    limit = float(configured)
    if overheat or temperature >= limit:
        raise RuntimeError(f"Joint3 temperature {temperature:.1f} °C reached the verification limit {limit:.1f} °C")
