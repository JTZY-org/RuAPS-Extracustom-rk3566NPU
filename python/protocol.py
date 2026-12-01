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
    # Box mode (teaching PID rig):
    #   E0 01 [idle_u16_le]: enable box mode (optional idle throttle us, capped <=1280)
    #   E0 00:               disable box mode & restore baseline PID
    #   E0 02 <roll_i16> <pitch_i16>: manual XY target in 0.01 deg (centidegrees)
    #   E0 03:               clear manual XY & resume visual XY following
    FIXED_BOX = 0xE0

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

# Box mode uplink extensions (0xE0)
FMT_BOX_ENABLE_IDLE = "<BBH"   # cmd(0xE0), subcmd(0x01), idle_throttle_us(u16)
FMT_BOX_MANUAL_XY = "<BBhh"    # cmd(0xE0), subcmd(0x02), roll_cdeg(i16), pitch_cdeg(i16)

# ==============================================================================
# Telemetry Feedback Protocol (0xFD family, aircraft -> GCS via MSP CMD 31)
# ==============================================================================
TELEMETRY_MAGIC = 0xFD
TELEMETRY_SUBTYPE_MOTOR_STATUS = 0x04
TELEMETRY_SUBTYPE_BOX_STATUS = 0x05
MOTOR_FLAG_ARMED = 0x01
MOTOR_FLAG_DATA_VALID = 0x02
MOTOR_MAX_CHANNELS = 16

BOX_FLAG_ON = 0x01
BOX_FLAG_ARMED = 0x02
BOX_FLAG_HAS_VISUAL_TARGET = 0x04
BOX_FLAG_MANUAL_XY = 0x08
BOX_FLAG_PID_APPLIED = 0x10
FMT_BOX_STATUS = "<BBBBhhhhHhh"  # 18 bytes LE: magic, subtype, flags, reserved, tgt_r, tgt_p, act_r, act_p, thr, err_x, err_y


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


def pack_box_status(
    flags: int,
    target_roll_cdeg: int,
    target_pitch_cdeg: int,
    actual_roll_cdeg: int,
    actual_pitch_cdeg: int,
    idle_throttle_us: int,
    err_x_px: int,
    err_y_px: int,
) -> bytes:
    """
    Pack 0xFD 0x05 teaching Box Mode status frame (18 bytes LE).
    Layout: uint8 magic(0xFD), uint8 subtype(0x05), uint8 flags, uint8 reserved(0),
            int16 target_roll_cdeg, int16 target_pitch_cdeg,
            int16 actual_roll_cdeg, int16 actual_pitch_cdeg,
            uint16 idle_throttle_us, int16 err_x_px, int16 err_y_px.
    """
    def _i16(v: int) -> int:
        iv = int(v)
        if iv < -32768:
            return -32768
        if iv > 32767:
            return 32767
        return iv

    def _u16(v: int) -> int:
        iv = int(v)
        if iv < 0:
            return 0
        if iv > 65535:
            return 65535
        return iv

    return struct.pack(
        FMT_BOX_STATUS,
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_BOX_STATUS,
        int(flags) & 0xFF,
        0,
        _i16(target_roll_cdeg),
        _i16(target_pitch_cdeg),
        _i16(actual_roll_cdeg),
        _i16(actual_pitch_cdeg),
        _u16(idle_throttle_us),
        _i16(err_x_px),
        _i16(err_y_px),
    )
