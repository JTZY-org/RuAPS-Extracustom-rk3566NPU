# /etc/rknn/protocol.py
"""
Unified binary protocol definitions, struct formats, and packet packers.

Protocol Architecture Map (MSP CMD 31 custom payload):
  - Uplink (GCS -> Aircraft, parsed in Python `user_app.py`):
      0xCB / 0xCC : Arm / Disarm
      0xB0 / 0xB1 : Standalone 50 cm/s speed landing start / cancel
      0xD1 (2B)   : Person yaw track ON/OFF (`D1 01` / `D1 00`)
      0xD1 (5B)   : Relative horizontal position target (`<Bhh`, X/Y cm)
      0xD2 (3B)   : Vertical altitude target (`<Bh`, Z cm)
      0xD3 (2B)   : Flight pan follow ON/OFF (`D3 01` / `D3 00`)
      0xD4 (2B)   : Range-hold / retreat ON/OFF (`D4 01` / `D4 00`)
      0xD5        : Legacy VCM focus command (ignored)
      0xD6 (4B)   : Target `track_id` lock/unlock (`D6 01 <u16 id>` lock, `D6 00 00 00` unlock)
      0xE0        : Teaching PID Box Mode (`01` enable, `00` disable, `02` manual XY, `03` clear XY)
      0x00 0xFB   : Gimbal servo / laser CONTROLDATA (`<BBHH`)

  - Downlink (Aircraft -> GCS):
      0xFE        : Real-time YOLO detection & SORT track boxes (packed in C++ `ProtocolSerializer.hpp`)
      0xFD 0x01   : Person yaw track feedback (11B LE, `pack_track_feedback`)
      0xFD 0x02   : Flight pan follow feedback (17B LE, `pack_flight_feedback`)
      0xFD 0x03   : Range-hold / retreat feedback (11B LE, `pack_range_feedback`)
      0xFD 0x04   : Real-time quadrotor motor PWM telemetry (12B LE for 4 motors, `pack_motor_status`)
      0xFD 0x05   : Teaching PID Box Mode status (18B LE, `pack_box_status`)
      0xFD 0x06   : Target `track_id` lock status (8B LE, `pack_target_lock_status`)
"""
from __future__ import annotations

import struct
from enum import IntEnum
from typing import Iterable


# ==============================================================================
# Uplink Command IDs & Struct Formats (GCS -> Aircraft, little-endian '<')
# ==============================================================================
class CmdID(IntEnum):
    ARM = 0xCB
    ARM_ALT = 0xCC
    LAND = 0xB0
    LAND_ALT = 0xB1
    POS_REL_HORIZ = 0xD1   # len>=5: relative horizontal position (X, Y); len==2: person yaw track switch
    POS_VERT = 0xD2        # Vertical position control (Altitude cm)
    FLIGHT_FOLLOW = 0xD3   # len==2: flight pan follow (01 start, 00 stop), exclusive with yaw track
    RANGE_HOLD = 0xD4      # len==2: range-hold / retreat (01 on, 00 off), shared fore/aft X control
    VCM_LEGACY = 0xD5      # Legacy VCM command (safely ignored)
    SELECT_TARGET = 0xD6   # Target SORT track_id lock/unlock (01 <u16 track_id>, 00 <0x0000>)
    FIXED_BOX = 0xE0       # Teaching PID Box Mode: Pure Yaw Track (01 enable, 00 disable, 02 manual yaw, 03 clear manual)
    GIMBAL_CONTROL = 0xFB  # Ground-station servo/laser CONTROLDATA (0x00 0xFB <servo_u16> <laser_u16>)


FMT_ARM = "<BB"               # uint8 cmd, uint8 action (1: arm, 0: disarm)
FMT_LAND = "<BB"              # uint8 cmd, uint8 action (1: start, 0: stop)
FMT_POS_REL_HORIZ = "<Bhh"    # uint8 cmd(0xD1), int16 x_cm, int16 y_cm
FMT_POS_VERT = "<Bh"          # uint8 cmd(0xD2), int16 alt_cm
FMT_SELECT_TARGET = "<BBH"    # uint8 cmd(0xD6), uint8 action(1:lock, 0:unlock), uint16 track_id
FMT_SELECT_TARGET_3B = "<BH"  # uint8 cmd(0xD6), uint16 track_id (fallback 3-byte variant)
FMT_GIMBAL_CONTROL = "<BBHH"  # uint8 reverse(0x00), uint8 mark(0xFB), uint16 servo_pwm, uint16 laser_pwm
FMT_BOX_ENABLE_IDLE = "<BBH"  # uint8 cmd(0xE0), uint8 subcmd(0x01), uint16 idle_throttle_us
FMT_BOX_MANUAL_YAW = "<BBh"   # uint8 cmd(0xE0), uint8 subcmd(0x02), int16 yaw_offset_cdeg (4B v2)
FMT_BOX_MANUAL_XY = "<BBhh"   # Legacy 6B compat: cmd(0xE0), subcmd(0x02), int16 yaw_offset_cdeg, int16 unused


# ==============================================================================
# Downlink Telemetry Protocol (0xFD family, Aircraft -> GCS, little-endian '<')
# ==============================================================================
TELEMETRY_MAGIC = 0xFD

TELEMETRY_SUBTYPE_YAW_TRACK = 0x01
TELEMETRY_SUBTYPE_FLIGHT_FOLLOW = 0x02
TELEMETRY_SUBTYPE_RANGE_HOLD = 0x03
TELEMETRY_SUBTYPE_MOTOR_STATUS = 0x04
TELEMETRY_SUBTYPE_BOX_STATUS = 0x05
TELEMETRY_SUBTYPE_TARGET_LOCK = 0x06

# Visual tracking common flags (0xFD 0x01 / 0x02 / 0x03)
TRACK_FLAG_ON = 0x01          # bit0: tracking mode enabled
TRACK_FLAG_HAS_PERSON = 0x02  # bit1: selected target bounding box locked in current frame
TRACK_FLAG_COMMANDED = 0x04   # bit2: apm.set_speed() invoked in current frame
RANGE_FLAG_HAS_REF = 0x08     # bit3 (0xFD 0x03): reference box side length locked
TRACK_AXIS_YAW = 2            # 0xFD 0x01 axis code: speed field represents yaw rate (deg/s)

# Motor status flags (0xFD 0x04)
MOTOR_FLAG_ARMED = 0x01
MOTOR_FLAG_DATA_VALID = 0x02
MOTOR_MAX_CHANNELS = 16

# Box mode status flags (0xFD 0x05 — box-yaw-track-v2)
BOX_FLAG_ON = 0x01
BOX_FLAG_ARMED = 0x02
BOX_FLAG_HAS_VISUAL_TARGET = 0x04
BOX_FLAG_MANUAL_YAW = 0x08
BOX_FLAG_MANUAL_XY = 0x08  # Legacy alias
BOX_FLAG_PID_APPLIED = 0x10
BOX_FLAG_YAW_ONLY = 0x20
BOX_STATUS_VERSION_YAW = 2

# Target lock status flags & active mode enum (0xFD 0x06)
LOCK_FLAG_SELECTED = 0x01     # bit0: aircraft has a non-zero selected_track_id
LOCK_FLAG_VISIBLE = 0x02      # bit1: selected_track_id is visible in current frame
LOCK_FLAG_HOLDING = 0x04      # bit2: selected_track_id temporarily occluded/lost, holding & waiting
LOCK_FLAG_ACTIVE_CTRL = 0x08  # bit3: a tracking/box controller is actively consuming this target

ACTIVE_MODE_NONE = 0
ACTIVE_MODE_YAW_TRACK = 1
ACTIVE_MODE_PAN_FOLLOW = 2
ACTIVE_MODE_RANGE_ONLY = 3
ACTIVE_MODE_BOX = 4

# Downlink struct formats
FMT_TRACK_FEEDBACK = "<BBBbhbhH"     # 11B: magic, sub(0x01), flags, turn, speed, axis, error_px, width
FMT_FLIGHT_FEEDBACK = "<BBBbbhhhhHH" # 17B: magic, sub(0x02), flags, pan, vert, y_cms, z_cms, err_x, err_y, w, h
FMT_RANGE_FEEDBACK = "<BBBhhHH"      # 11B: magic, sub(0x03), flags, x_cms, size_err, ref_px, cur_px
FMT_BOX_STATUS = "<BBBBhhhhHhh"      # 18B: magic, sub(0x05), flags, rsv, tgt_r, tgt_p, act_r, act_p, thr, ex, ey
FMT_TARGET_LOCK_STATUS = "<BBBBHH"   # 8B:  magic, sub(0x06), flags, active_mode, selected_track_id, lost_ms


# ==============================================================================
# Clamping Helpers
# ==============================================================================
def _clamp_i8(value: int) -> int:
    iv = int(value)
    if iv < -128:
        return -128
    if iv > 127:
        return 127
    return iv


def _clamp_i16(value: int) -> int:
    iv = int(value)
    if iv < -32768:
        return -32768
    if iv > 32767:
        return 32767
    return iv


def _clamp_u16(value: int) -> int:
    iv = int(value)
    if iv < 0:
        return 0
    if iv > 65535:
        return 65535
    return iv


# ==============================================================================
# Downlink Packet Packers (0xFD 0x01 .. 0x05)
# ==============================================================================
def pack_track_feedback(
    flags: int,
    turn: int,
    speed: int,
    axis: int,
    error_px: int,
    width: int,
) -> bytes:
    """
    Pack 0xFD 0x01 person yaw-track feedback frame (11 bytes LE, no length prefix).
    Layout: magic(u8), subtype(0x01), flags(u8), turn(i8), speed(i16), axis(i8), error_px(i16), width(u16).
    """
    return struct.pack(
        FMT_TRACK_FEEDBACK,
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_YAW_TRACK,
        int(flags) & 0xFF,
        _clamp_i8(turn),
        _clamp_i16(speed),
        _clamp_i8(axis),
        _clamp_i16(error_px),
        _clamp_u16(width),
    )


def pack_flight_feedback(
    flags: int,
    pan: int,
    vert: int,
    y_cm_s: int,
    z_cm_s: int,
    err_x: int,
    err_y: int,
    width: int,
    height: int,
) -> bytes:
    """
    Pack 0xFD 0x02 flight pan-follow feedback frame (17 bytes LE).
    Layout: magic(u8), subtype(0x02), flags(u8), pan(i8), vert(i8),
            y_cm_s(i16), z_cm_s(i16), err_x(i16), err_y(i16), width(u16), height(u16).
    """
    return struct.pack(
        FMT_FLIGHT_FEEDBACK,
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_FLIGHT_FOLLOW,
        int(flags) & 0xFF,
        _clamp_i8(pan),
        _clamp_i8(vert),
        _clamp_i16(y_cm_s),
        _clamp_i16(z_cm_s),
        _clamp_i16(err_x),
        _clamp_i16(err_y),
        _clamp_u16(width),
        _clamp_u16(height),
    )


def pack_range_feedback(
    flags: int,
    x_cm_s: int,
    size_err: int,
    ref_px: int,
    cur_px: int,
) -> bytes:
    """
    Pack 0xFD 0x03 range-hold / retreat feedback frame (11 bytes LE).
    Layout: magic(u8), subtype(0x03), flags(u8), x_cm_s(i16), size_err(i16), ref_px(u16), cur_px(u16).
    """
    return struct.pack(
        FMT_RANGE_FEEDBACK,
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_RANGE_HOLD,
        int(flags) & 0xFF,
        _clamp_i16(x_cm_s),
        _clamp_i16(size_err),
        _clamp_u16(ref_px),
        _clamp_u16(cur_px),
    )


def pack_motor_status(armed: bool, data_valid: bool, motor_pwms: Iterable[object]) -> bytes:
    """
    Pack 0xFD 0x04 real-time motor status frame (cmd31-motor-telemetry v1, LE).
    Layout: uint8 magic(0xFD), uint8 subtype(0x04), uint8 flags, uint8 motor_count(N),
            followed by N * uint16 LE motor PWM values in microseconds.
    """
    pwms = list(motor_pwms)[:MOTOR_MAX_CHANNELS]
    flags = (MOTOR_FLAG_ARMED if armed else 0) | (MOTOR_FLAG_DATA_VALID if data_valid else 0)
    clamped = [0 if val is None else _clamp_u16(val) for val in pwms]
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
    target_yaw_cdeg: int,
    actual_yaw_cdeg: int,
    yaw_rate_cmd_cdps: int,
    actual_yaw_rate_cdps: int,
    idle_throttle_us: int,
    err_x_px: int,
    yaw_err_cdeg: int,
    version: int = BOX_STATUS_VERSION_YAW,
) -> bytes:
    """
    Pack 0xFD 0x05 teaching Box Mode Pure-Yaw status frame (18 bytes LE, box-yaw-track-v2).
    Layout: uint8 magic(0xFD), uint8 subtype(0x05), uint8 flags, uint8 version(2),
            int16 target_yaw_cdeg, int16 actual_yaw_cdeg,
            int16 yaw_rate_cmd_cdps, int16 actual_yaw_rate_cdps,
            uint16 idle_throttle_us, int16 err_x_px, int16 yaw_err_cdeg.
    """
    return struct.pack(
        FMT_BOX_STATUS,
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_BOX_STATUS,
        int(flags) & 0xFF,
        int(version) & 0xFF,
        _clamp_i16(target_yaw_cdeg),
        _clamp_i16(actual_yaw_cdeg),
        _clamp_i16(yaw_rate_cmd_cdps),
        _clamp_i16(actual_yaw_rate_cdps),
        _clamp_u16(idle_throttle_us),
        _clamp_i16(err_x_px),
        _clamp_i16(yaw_err_cdeg),
    )


def pack_target_lock_status(
    flags: int,
    active_mode: int,
    selected_track_id: int,
    lost_ms: int,
) -> bytes:
    """
    Pack 0xFD 0x06 target lock status frame (8 bytes LE, target-select-lock-v1).
    Layout: uint8 magic(0xFD), uint8 subtype(0x06), uint8 flags, uint8 active_mode,
            uint16 selected_track_id, uint16 lost_ms.
    """
    return struct.pack(
        FMT_TARGET_LOCK_STATUS,
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_TARGET_LOCK,
        int(flags) & 0xFF,
        int(active_mode) & 0xFF,
        _clamp_u16(selected_track_id),
        _clamp_u16(lost_ms),
    )
