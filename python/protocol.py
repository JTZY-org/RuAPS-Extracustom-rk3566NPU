# /etc/rknn/protocol.py
"""
Communication command protocol definitions and struct formats.
Uses Python standard library `struct` for lightweight binary packing/unpacking.
"""
import struct
from enum import IntEnum

# ==============================================================================
# Command ID Enum
# ==============================================================================
class CmdID(IntEnum):
    ARM = 0xCB
    ARM_ALT = 0xCC
    LAND = 0xB0
    LAND_ALT = 0xB1
    POS_REL_HORIZ = 0xD1  # len>=5: relative horizontal position (X, Y). len==2: person-track switch, handled in user_app.py
    POS_VERT = 0xD2       # Vertical position control (Altitude)
    # len==2: flight pan follow. 01 start, 00 stop. Mutually exclusive with 2-byte D1 yaw track.
    FLIGHT_FOLLOW = 0xD3
    # len==2: range-hold / retreat mode. 01 on, 00 off. Shared by yaw and pan track; drives body X from box size.
    RANGE_HOLD = 0xD4
    GIMBAL_CONTROL = 0xFB  # Ground-station servo/laser CONTROLDATA (Flutter)
    FIXED_BOX = 0xE0       # len==2 kept for old packets. Flight follow ignores it; mode stays off.

# ==============================================================================
# Struct Formats (Standard little-endian '<')
# ==============================================================================
# ARM: uint8 cmd, uint8 action (1: arm, 0: disarm)
FMT_ARM = "<BB"

# LAND: uint8 cmd, uint8 action (1: start, 0: stop)
FMT_LAND = "<BB"

# POS_REL_HORIZ: uint8 cmd, int16 x (cm), int16 y (cm)
FMT_POS_REL_HORIZ = "<Bhh"

# POS_VERT: uint8 cmd, int16 alt (cm)
FMT_POS_VERT = "<Bh"

# Flutter / COM CONTROLDATA_t: reverse(u8) + Mark(0xFB) + servo(u16) + laser(u16)
FMT_GIMBAL_CONTROL = "<BBHH"

# ==============================================================================
# Telemetry Feedback Protocol (0xFD family, aircraft -> GCS via MSP CMD 31)
# ==============================================================================
TELEMETRY_MAGIC = 0xFD
TELEMETRY_SUBTYPE_MOTOR_STATUS = 0x04
MOTOR_FLAG_ARMED = 0x01
MOTOR_FLAG_DATA_VALID = 0x02
MOTOR_MAX_CHANNELS = 16


def pack_motor_status(armed: bool, data_valid: bool, motor_pwms) -> bytes:
    """
    Pack 0xFD 0x04 real-time motor status frame (cmd31-motor-telemetry v1, LE).
    Layout: uint8 magic(0xFD), uint8 subtype(0x04), uint8 flags, uint8 motor_count(N),
    followed by N * uint16 LE motor PWM values in microseconds.
    """
    pwms = list(motor_pwms)[:MOTOR_MAX_CHANNELS]
    flags = (MOTOR_FLAG_ARMED if armed else 0) | (MOTOR_FLAG_DATA_VALID if data_valid else 0)
    clamped = []
    for val in pwms:
        if val is None:
            clamped.append(0)
        else:
            iv = int(val)
            if iv < 0:
                iv = 0
            elif iv > 0xFFFF:
                iv = 0xFFFF
            clamped.append(iv)
    return struct.pack(
        f"<BBBB{len(clamped)}H",
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_MOTOR_STATUS,
        flags & 0xFF,
        len(clamped),
        *clamped,
    )
