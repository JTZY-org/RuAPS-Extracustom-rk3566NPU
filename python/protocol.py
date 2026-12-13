# /etc/rknn/protocol.py
"""
Unified binary protocol definitions, struct formats, and packet packers.

Protocol Architecture Map (MSP CMD 31 custom payload):
  - Uplink (GCS / Embodied ER2 Agent -> Aircraft, parsed in Python `user_app.py`):
      0xCB / 0xCC : Arm / Disarm
      0xB0 / 0xB1 : Standalone 50 cm/s speed landing start / cancel
      0xCF (2B)   : Universal E-Stop / Hover brake (`CF 01` stop all motion & hover, `CF 02` also unlock 0xD6)
      0xD1 (2B)   : Person yaw track ON/OFF (`D1 01` / `D1 00`)
      0xD1 (5B)   : Relative horizontal position target (`<Bhh`, X/Y cm)
      0xD2 (3B)   : Vertical altitude target (`<Bh`, Z cm)
      0xD3 (2B)   : Flight pan follow ON/OFF (`D3 01` / `D3 00`)
      0xD4 (2B/4B): Range-hold ON/OFF (`D4 01`/`00`) or target distance adjust (`D4 02 <ref_px>`, `D4 03 <pct>`)
      0xD5        : Legacy VCM focus command (ignored)
      0xD6 (4B)   : Target `track_id` lock/unlock (`D6 01 <u16 id>` lock, `D6 00 00 00` unlock)
      0xD7 (4B/6B): Closed-loop Yaw Turn (`D7 01 <i16 delta_ddeg>` rel ±360°, `D7 02 <i16 heading_ddeg>` abs, `D7 00` stop)
      0xD8 (11B)  : Watchdog-protected 4D Timed Velocity (`<BhhhhH>`, vx/vy/vz cm/s, yaw_ddps, duration_ms)
      0xD9 (9B)   : Coordinated 4D Relative Pose Move (`<Bhhhh>`, dx_cm, dy_cm, dz_cm, dyaw_ddeg)
      0xDA (8B)   : ER2 Spatial Pointing `[0..1000]` Grounding (`<BBhhH>`, mode, x_norm, y_norm, param)
      0xDB (6B)   : Semantic Gimbal Action (`<BBhh>`, recenter / abs_ddeg / rel_ddeg / raw_pwm, laser_pwm)
      0xE0        : Teaching PID Box Mode (`01` enable, `00` disable, `02` manual yaw, `03` clear manual)
      0x00 0xFB   : Gimbal servo / laser CONTROLDATA (`<BBHH`)

  - Downlink (Aircraft -> GCS):
      0xFE        : Real-time YOLO detection & SORT track boxes (packed in C++ `ProtocolSerializer.hpp`)
      0xFD 0x01   : Person yaw track feedback (11B LE, `pack_track_feedback`)
      0xFD 0x02   : Flight pan follow feedback (17B LE, `pack_flight_feedback`)
      0xFD 0x03   : Range-hold / retreat feedback (11B LE, `pack_range_feedback`)
      0xFD 0x04   : Real-time quadrotor motor PWM telemetry (12B LE for 4 motors, `pack_motor_status`)
      0xFD 0x05   : Teaching PID Box Mode status (18B LE, `pack_box_status`)
      0xFD 0x06   : Target `track_id` lock status (8B LE, `pack_target_lock_status`)
      0xFD 0x07   : Embodied navigation & skill execution status (20B LE v2 Rev2, `pack_nav_status`, compat with 12B v1)
"""
from __future__ import annotations

import math
import struct
from enum import IntEnum
from typing import Iterable


# ==============================================================================
# Uplink Command IDs & Struct Formats (GCS -> Aircraft, little-endian '<')
# ==============================================================================
class CmdID(IntEnum):
    ARM = 0xCB
    ARM_ALT = 0xCC
    HOVER_STOP = 0xCF      # Universal E-Stop / Hover brake (01: stop all & hover, 02: hover + unlock 0xD6)
    LAND = 0xB0
    LAND_ALT = 0xB1
    POS_REL_HORIZ = 0xD1   # len>=5: relative horizontal position (X, Y); len==2: person yaw track switch
    POS_VERT = 0xD2        # Vertical position control (Altitude cm)
    FLIGHT_FOLLOW = 0xD3   # len==2: flight pan follow (01 start, 00 stop), exclusive with yaw track
    RANGE_HOLD = 0xD4      # len==2: range-hold (01 on, 00 off); len>=4: set/adjust ref scale (02/03)
    VCM_LEGACY = 0xD5      # Legacy VCM command (safely ignored)
    SELECT_TARGET = 0xD6   # Target SORT track_id lock/unlock (01 <u16 track_id>, 00 <0x0000>)
    YAW_TURN = 0xD7        # Closed-loop heading turn (01 rel ddeg, 02 abs heading ddeg, 00 stop)
    TIMED_VELOCITY = 0xD8  # Watchdog-protected 4D velocity vector (<BhhhhH>, auto-hover on duration_ms expiry)
    POSE_REL_4D = 0xD9     # Coordinated 4D relative move (<Bhhhh>: dx_cm, dy_cm, dz_cm, dyaw_ddeg)
    LOOK_AT_POINT = 0xDA   # ER2 spatial pointing [0..1000] grounding (<BBhhH>: mode, x_norm, y_norm, param)
    GIMBAL_ACTION = 0xDB   # Semantic gimbal pitch/recenter/step (<BBhh>: mode, pitch_param, laser_pwm)
    FIXED_BOX = 0xE0       # Teaching PID Box Mode: Pure Yaw Track (01 enable, 00 disable, 02 manual yaw, 03 clear manual)
    GIMBAL_CONTROL = 0xFB  # Ground-station servo/laser CONTROLDATA (0x00 0xFB <servo_u16> <laser_u16>)


FMT_ARM = "<BB"               # uint8 cmd, uint8 action (1: arm, 0: disarm)
FMT_HOVER_STOP = "<BB"        # uint8 cmd(0xCF), uint8 action (1: hover, 2: hover + unlock target)
FMT_LAND = "<BB"              # uint8 cmd, uint8 action (1: start, 0: stop)
FMT_POS_REL_HORIZ = "<Bhh"    # uint8 cmd(0xD1), int16 x_cm, int16 y_cm
FMT_POS_VERT = "<Bh"          # uint8 cmd(0xD2), int16 alt_cm
FMT_RANGE_ADJUST = "<BBh"     # uint8 cmd(0xD4), uint8 subcmd(2:set_px, 3:delta_pct), int16 value
FMT_SELECT_TARGET = "<BBH"    # uint8 cmd(0xD6), uint8 action(1:lock, 0:unlock), uint16 track_id
FMT_SELECT_TARGET_3B = "<BH"  # uint8 cmd(0xD6), uint16 track_id (fallback 3-byte variant)
FMT_YAW_TURN = "<BBh"         # uint8 cmd(0xD7), uint8 mode(0:stop,1:rel,2:abs), int16 angle_ddeg (0.1 deg, +CW)
FMT_YAW_TURN_RATE = "<BBhH"   # uint8 cmd(0xD7), uint8 mode, int16 angle_ddeg, uint16 max_rate_dps
FMT_TIMED_VELOCITY = "<BhhhhH"# uint8 cmd(0xD8), int16 vx, int16 vy, int16 vz (cm/s), int16 yaw_ddps, uint16 duration_ms
FMT_POSE_REL_4D = "<Bhhhh"    # uint8 cmd(0xD9), int16 dx_cm, int16 dy_cm, int16 dz_cm, int16 dyaw_ddeg
FMT_LOOK_AT_POINT = "<BBhhH"  # uint8 cmd(0xDA), uint8 mode, int16 x_norm(0..1000), int16 y_norm(0..1000), uint16 param
FMT_GIMBAL_ACTION = "<BBhh"   # uint8 cmd(0xDB), uint8 mode, int16 pitch_param, int16 laser_pwm
FMT_GIMBAL_CONTROL = "<BBHH"  # uint8 reverse(0x00), uint8 mark(0xFB), uint16 servo_pwm, uint16 laser_pwm
FMT_BOX_ENABLE_IDLE = "<BBH"  # uint8 cmd(0xE0), uint8 subcmd(0x01), uint16 idle_throttle_us
FMT_BOX_MANUAL_YAW = "<BBh"   # uint8 cmd(0xE0), uint8 subcmd(0x02), int16 yaw_offset_cdeg (4B v2)
FMT_BOX_MANUAL_XY = "<BBhh"   # Legacy 6B compat: cmd(0xE0), subcmd(0x02), int16 yaw_offset_cdeg, int16 unused

# Sub-mode enums for embodied control primitives (0xD4 / 0xD7 / 0xDA / 0xDB)
RANGE_SUBCMD_OFF = 0x00
RANGE_SUBCMD_ON = 0x01
RANGE_SUBCMD_SET_REF_PX = 0x02
RANGE_SUBCMD_ADJUST_PCT = 0x03

YAW_MODE_STOP = 0x00
YAW_MODE_RELATIVE = 0x01      # angle_ddeg: signed 0.1 deg (+CW right, -CCW left, up to +-360.0 deg)
YAW_MODE_ABSOLUTE = 0x02      # angle_ddeg: target compass heading in 0.1 deg (CW+, shortest path)

LOOK_MODE_ALIGN_STEP = 0x01       # Bearing turn to center (x_norm, y_norm); param = optional forward_cm
LOOK_MODE_TRACK_OR_ALIGN = 0x02   # Match on-board 0xFE box -> lock 0xD6 & track (param bitmask); fallback align
LOOK_MODE_ALIGN_GIMBAL = 0x03     # Center horizontally via Yaw turn AND vertically via Gimbal pitch step

LOOK_TRACK_YAW = 0x01             # param bit0 for LOOK_MODE_TRACK_OR_ALIGN: enable 0xD1 Yaw Track
LOOK_TRACK_PAN = 0x02             # param bit1 for LOOK_MODE_TRACK_OR_ALIGN: enable 0xD3 Pan Follow
LOOK_TRACK_RANGE = 0x04           # param bit2 for LOOK_MODE_TRACK_OR_ALIGN: enable 0xD4 Range-Hold

GIMBAL_MODE_RECENTER = 0x00       # Smoothly return servo to 1500 us neutral center
GIMBAL_MODE_ABS_ANGLE = 0x01      # pitch_param in 0.1 deg (-450..+450)
GIMBAL_MODE_REL_ANGLE = 0x02      # pitch_param relative delta in 0.1 deg
GIMBAL_MODE_RAW_PWM = 0x03        # pitch_param raw PWM in us (1000..2000)
GIMBAL_MODE_REL_PWM = 0x04        # pitch_param relative PWM delta in us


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
TELEMETRY_SUBTYPE_NAV_STATUS = 0x07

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
ACTIVE_MODE_NAV_POS = 5
ACTIVE_MODE_YAW_TURN = 6
ACTIVE_MODE_TIMED_VEL = 7
ACTIVE_MODE_LANDING = 8

# Embodied navigation & skill execution status (0xFD 0x07, er2-embodied-cmd31-v2 Rev 2)
NAV_STATE_IDLE = 0
NAV_STATE_RUNNING = 1
NAV_STATE_ARRIVED = 2
NAV_STATE_STOPPED = 3
NAV_STATE_REJECTED = 4
NAV_STATE_SETTLED_RESIDUAL = 5
NAV_STATE_STALLED_BLOCKED = 6
NAV_STATE_SENSOR_DEGRADED = 7
NAV_STATE_DIVERGING = 8
NAV_STATE_TIMED_OUT = 9

NAV_FLAG_ARMED = 0x10           # bit4: aircraft armed (sys_disarm_flag is False)
NAV_FLAG_LOW_AGL = 0x20         # bit5: < 25 cm sonar AGL ground-proximity guard active
NAV_FLAG_DWELL_VERIFIED = 0x40  # bit6: passed Gate 1-5 continuous >=350ms dwell check
NAV_FLAG_EXT_V2_PRESENT = 0x80  # bit7: 20B er2-embodied-cmd31-v2 Rev 2 extension bytes [12..19] present

# Byte 13 fault_flags (0x00 = healthy, bit=1 = fault active; bit0 reserved=0, no optical-flow hard binding)
NAV_FAULT_FAILSAFE_OR_DISARM = 0x02 # bit1: sys_disarm_flag is True or (sys_failsafe_flag & 0x001F) != 0
NAV_FAULT_ACCEL_CLIPPED = 0x04      # bit2: accel_clipped_times incremented during action
NAV_FAULT_VEL_HIGH = 0x08           # bit3: Gate 3 velocity / yaw-rate not settled
NAV_FAULT_ATT_TILTED = 0x10         # bit4: Gate 4 roll/pitch tilt or rate not settled
NAV_FAULT_POS_STALLED = 0x20        # bit5: blocked / tilted when dynamic deadline expired
NAV_FAULT_POS_DIVERGING = 0x40      # bit6: residual error growing continuously (>=600ms)
NAV_FAULT_SONAR_LOW_AGL = 0x80      # bit7: 0 < rangefinder_agl_alt_cm < 25 cm

# Downlink struct formats
FMT_TRACK_FEEDBACK = "<BBBbhbhH"     # 11B: magic, sub(0x01), flags, turn, speed, axis, error_px, width
FMT_FLIGHT_FEEDBACK = "<BBBbbhhhhHH" # 17B: magic, sub(0x02), flags, pan, vert, y_cms, z_cms, err_x, err_y, w, h
FMT_RANGE_FEEDBACK = "<BBBhhHH"      # 11B: magic, sub(0x03), flags, x_cms, size_err, ref_px, cur_px
FMT_BOX_STATUS = "<BBBBhhhhHhh"      # 18B: magic, sub(0x05), flags, rsv, tgt_r, tgt_p, act_r, act_p, thr, ex, ey
FMT_TARGET_LOCK_STATUS = "<BBBBHH"   # 8B:  magic, sub(0x06), flags, active_mode, selected_track_id, lost_ms
FMT_NAV_STATUS = "<BBBBhhhh"         # 12B v1 prefix: magic, sub(0x07), skill_id, state_flags, rem_x, rem_y, rem_z, rem_yaw_ddeg
FMT_NAV_STATUS_V2 = "<BBBBhhhhBBhhh" # 20B v2 Rev2: v1 prefix + action_seq(u8), fault_flags(u8), vx/vy/vz_body_cms(3*i16)


# ==============================================================================
# Clamping Helpers
# ==============================================================================
def _safe_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0
    return int(round(value))


def _clamp_i8(value: int) -> int:
    iv = _safe_int(value)
    if iv < -128:
        return -128
    if iv > 127:
        return 127
    return iv


def _clamp_i16(value: int) -> int:
    iv = _safe_int(value)
    if iv < -32768:
        return -32768
    if iv > 32767:
        return 32767
    return iv


def _clamp_u8(value: int) -> int:
    iv = _safe_int(value)
    if iv < 0:
        return 0
    if iv > 255:
        return 255
    return iv


def _clamp_u16(value: int) -> int:
    iv = _safe_int(value)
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


def pack_nav_status(
    skill_id: int,
    state_flags: int,
    rem_x: int,
    rem_y: int,
    rem_z: int,
    rem_yaw_ddeg: int,
    action_seq: int = 0,
    fault_flags: int = 0,
    vx_body_cms: int = 0,
    vy_body_cms: int = 0,
    vz_body_cms: int = 0,
    v2: bool = True,
) -> bytes:
    """
    Pack 0xFD 0x07 embodied navigation & skill execution status frame.
    - v2 Rev 2 (default, 20B LE, er2-embodied-cmd31-v2):
        [0..11]  magic(0xFD), sub(0x07), skill_id(u8), state_flags(u8 | 0x80),
                 rem_x(i16), rem_y(i16), rem_z(i16), rem_yaw_ddeg(i16)
        [12..13] action_seq(u8), fault_flags(u8, bit0 reserved=0)
        [14..19] vx_body_cms(i16 +fwd), vy_body_cms(i16 +left), vz_body_cms(i16 +up)
    - v1 (12B LE): legacy prefix only when v2=False.
    """
    if not v2:
        return struct.pack(
            FMT_NAV_STATUS,
            TELEMETRY_MAGIC,
            TELEMETRY_SUBTYPE_NAV_STATUS,
            int(skill_id) & 0xFF,
            int(state_flags) & 0x7F,
            _clamp_i16(rem_x),
            _clamp_i16(rem_y),
            _clamp_i16(rem_z),
            _clamp_i16(rem_yaw_ddeg),
        )
    return struct.pack(
        FMT_NAV_STATUS_V2,
        TELEMETRY_MAGIC,
        TELEMETRY_SUBTYPE_NAV_STATUS,
        int(skill_id) & 0xFF,
        (int(state_flags) | NAV_FLAG_EXT_V2_PRESENT) & 0xFF,
        _clamp_i16(rem_x),
        _clamp_i16(rem_y),
        _clamp_i16(rem_z),
        _clamp_i16(rem_yaw_ddeg),
        _clamp_u8(action_seq),
        int(fault_flags) & 0xFE,  # bit0 reserved = 0 (no optical-flow hard binding)
        _clamp_i16(vx_body_cms),
        _clamp_i16(vy_body_cms),
        _clamp_i16(vz_body_cms),
    )
